// The getattr ops: the steps of PyObject_GenericGetAttr on a user object VT. o
// is the VT that vt_realize gives.

#include <torch/csrc/dynamo/ir/common.h>

namespace torch::dynamo::ir {
namespace {

PyObject* str_cls_source = nullptr;
PyObject* str_dict = nullptr;
PyObject* str_get_python_backed_value = nullptr;
PyObject* str_id_to_variable = nullptr;
PyObject* str_is_modified = nullptr;
PyObject* str_kinds = nullptr;
PyObject* str_load_attr = nullptr;
PyObject* str_method_function = nullptr;
PyObject* str_mro_source_cache = nullptr;
PyObject* str_realize = nullptr;
PyObject* str_set_stack_source = nullptr;
PyObject* str_stack_source = nullptr;
PyObject* str_store_attr_mutations = nullptr;
PyObject* str_unsafe_raw = nullptr;
PyObject* str_walk_mro = nullptr;
PyObject* str_wrap_source = nullptr;

py::object steal(PyObject* r) {
  if (r == nullptr) {
    throw py::error_already_set();
  }
  return py::reinterpret_steal<py::object>(r);
}

py::object getattr(py::handle o, PyObject* name) {
  return steal(PyObject_GetAttr(o.ptr(), name));
}

py::object call_method(py::handle o, PyObject* name) {
  return steal(PyObject_CallMethodNoArgs(o.ptr(), name));
}

// tx.output.<name>
py::object output_attr(PyObject* tx, PyObject* name) {
  return getattr(getattr(tx, str_output), name);
}

// d[key], or a null object.
py::object dict_get(py::handle d, PyObject* key) {
  PyObject* value = PyDict_GetItemWithError(d.ptr(), key);
  if (value == nullptr && PyErr_Occurred()) {
    throw py::error_already_set();
  }
  return py::reinterpret_borrow<py::object>(value);
}

// The pending attribute writes of the trace on o, or a null object.
py::object pending_attrs(py::handle side_effects, PyObject* o) {
  return dict_get(getattr(side_effects, str_store_attr_mutations), o);
}

// The attribute name of a Dynamo module. Loaded on the first use: the modules
// import this one.
PyObject* load(PyObject*& cache, const char* module, const char* name) {
  if (cache == nullptr) {
    cache = py::object(py::module_::import(module).attr(name)).release().ptr();
  }
  return cache;
}

// A pending delete.
bool is_deleted(py::handle vt) {
  static PyObject* cls = nullptr;
  load(cls, "torch._dynamo.variables.misc", "DeletedVariable");
  return (PyObject*)Py_TYPE(vt.ptr()) == cls;
}

py::object live_object(PyObject* o) {
  return call_method(
      call_method(o, str_get_python_backed_value), str_unsafe_raw);
}

PyObject* fail(const char* what) {
  PyErr_SetString(guard_failure, what);
  return nullptr;
}

// Runs an op written with py::object, which throws on a Python error.
template <typename F>
PyObject* guarded(F f) {
  try {
    return f();
  } catch (py::error_already_set& e) {
    e.restore();
    return nullptr;
  }
}

// vt_realize(o): the VT of o, if o is lazy.
PyObject* vt_realize(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return PyObject_CallMethodNoArgs(args[0], str_realize);
}

// guard_no_pending_attr(o, name): the trace has not written to o.name or
// o.__dict__.
PyObject* guard_no_pending_attr(
    PyObject* tx,
    PyObject* const* args,
    size_t /*nargs*/) {
  return guarded([&] {
    auto attrs = pending_attrs(output_attr(tx, str_side_effects), args[0]);
    return attrs && (dict_get(attrs, args[1]) || dict_get(attrs, str_dict))
        ? fail("a pending write")
        : Py_NewRef(Py_None);
  });
}

// pending_attr(o, name, kind): the value of the pending write to o.name. kind:
// its AttrMutationKind, or None for any.
PyObject* pending_attr(PyObject* tx, PyObject* const* args, size_t /*nargs*/) {
  return guarded([&]() -> PyObject* {
    auto side_effects = output_attr(tx, str_side_effects);
    auto attrs = pending_attrs(side_effects, args[0]);
    auto value = attrs ? dict_get(attrs, args[1]) : py::object();
    if (!value || is_deleted(value)) {
      return fail("no pending write");
    }
    if (args[2] != Py_None) {
      auto kinds = dict_get(getattr(side_effects, str_kinds), args[0]);
      if (!kinds || dict_get(kinds, args[1]).ptr() != args[2]) {
        return fail("another kind of write");
      }
    }
    if (getattr(args[0], str_source).is_none()) {
      return value.release().ptr();
    }
    // It also records the read of the source.
    PyObject* argv[] = {side_effects.ptr(), args[0], args[1], Py_True};
    return PyObject_VectorcallMethod(str_load_attr, argv, 4, nullptr);
  });
}

// guard_not_in_instance_dict(o, name): name is not in o.__dict__, with the
// pending writes of the trace.
PyObject* guard_not_in_instance_dict(
    PyObject* tx,
    PyObject* const* args,
    size_t /*nargs*/) {
  return guarded([&]() -> PyObject* {
    auto attrs = pending_attrs(output_attr(tx, str_side_effects), args[0]);
    if (attrs) {
      if (auto value = dict_get(attrs, args[1])) {
        return is_deleted(value) ? Py_NewRef(Py_None) : fail("a pending write");
      }
      if (dict_get(attrs, str_dict)) {
        return fail("a pending __dict__");
      }
    }
    PyObject* d = PyObject_GenericGetAttr(live_object(args[0]).ptr(), str_dict);
    if (d == nullptr) {
      if (!PyErr_ExceptionMatches(PyExc_AttributeError)) {
        return nullptr;
      }
      PyErr_Clear();
      Py_RETURN_NONE;
    }
    return dict_get(steal(d), args[1]) ? fail("in the instance __dict__")
                                       : Py_NewRef(Py_None);
  });
}

// instance_dict(o): the __dict__ of the live object. Like
// object.__getattribute__, it runs no user __getattribute__.
PyObject* instance_dict(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return guarded([&] {
    return PyObject_GenericGetAttr(live_object(args[0]).ptr(), str_dict);
  });
}

// pydict_getitem(d, k): d[k] on a plain dict.
PyObject* pydict_getitem(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  PyObject* value = PyDict_GetItemWithError(args[0], args[1]);
  if (value == nullptr) {
    return PyErr_Occurred() ? nullptr : fail("not in the dict");
  }
  return Py_NewRef(value);
}

// pydict_contains(d, k): k in d on a plain dict.
PyObject* pydict_contains(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  int r = PyDict_Contains(args[0], args[1]);
  return r < 0 ? nullptr : PyBool_FromLong(r);
}

// guard_not_in_pydict(d, k): k is not in a plain dict.
PyObject* guard_not_in_pydict(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  int r = PyDict_Contains(args[0], args[1]);
  if (r < 0) {
    return nullptr;
  }
  return r ? fail("in the dict") : Py_NewRef(Py_None);
}

// guard_dict_unmodified(d): the trace has not written to d, a live dict.
PyObject* guard_dict_unmodified(
    PyObject* tx,
    PyObject* const* args,
    size_t /*nargs*/) {
  return guarded([&]() -> PyObject* {
    auto side_effects = output_attr(tx, str_side_effects);
    auto id = steal(PyLong_FromVoidPtr(args[0]));
    auto vt = dict_get(getattr(side_effects, str_id_to_variable), id.ptr());
    if (!vt) {
      Py_RETURN_NONE;
    }
    auto modified = steal(PyObject_CallMethodOneArg(
        side_effects.ptr(), str_is_modified, vt.ptr()));
    return modified.ptr() == Py_False ? Py_NewRef(Py_None)
                                      : fail("a write to the dict");
  });
}

// pytype_lookup(cls, name): _PyType_Lookup, the raw attribute on the MRO.
PyObject* pytype_lookup(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  PyObject* value = _PyType_Lookup((PyTypeObject*)args[0], args[1]);
  return value == nullptr ? fail("not on the MRO") : Py_NewRef(value);
}

// member_get(o, descr): the live value of a __slots__ member. An unset member
// raises AttributeError.
PyObject* member_get(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return guarded([&] {
    auto live = live_object(args[0]);
    return Py_TYPE(args[1])->tp_descr_get(
        args[1], live.ptr(), (PyObject*)Py_TYPE(live.ptr()));
  });
}

// attr_source(o, name): AttrSource(o.source, name).
PyObject* attr_source(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  static PyObject* cls = nullptr;
  return guarded([&]() -> PyObject* {
    load(cls, "torch._dynamo.source", "AttrSource");
    auto source = getattr(args[0], str_source);
    if (source.is_none()) {
      return fail("no source");
    }
    PyObject* argv[] = {source.ptr(), args[1]};
    return PyObject_Vectorcall(cls, argv, 2, nullptr);
  });
}

// dict_item_source(source, key): DictGetItemSource(source, key).
PyObject* dict_item_source(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  static PyObject* cls = nullptr;
  return guarded([&] {
    load(cls, "torch._dynamo.source", "DictGetItemSource");
    return PyObject_Vectorcall(cls, args, 2, nullptr);
  });
}

// module_stack_source(vt, o, name): the realized vt, the VT of the submodule
// o.name, with its nn_module_stack source.
PyObject* module_stack_source(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  static PyObject* cls = nullptr;
  return guarded([&] {
    load(cls, "torch._dynamo.source", "AttrSource");
    auto vt = call_method(args[0], str_realize);
    auto base = call_method(args[1], str_stack_source);
    PyObject* argv[] = {base.ptr(), args[2]};
    auto source = steal(PyObject_Vectorcall(cls, argv, 2, nullptr));
    steal(PyObject_CallMethodOneArg(
        vt.ptr(), str_set_stack_source, source.ptr()));
    return vt.release().ptr();
  });
}

// nn_module_source(o, name, source): the source of an attribute in the
// __dict__ of an nn.Module.
PyObject* nn_module_source(
    PyObject* tx,
    PyObject* const* args,
    size_t /*nargs*/) {
  PyObject* argv[] = {args[0], tx, args[1], args[2]};
  return PyObject_VectorcallMethod(str_wrap_source, argv, 4, nullptr);
}

// mro_source(o, owner, name): the source of owner.__dict__[name], for owner on
// the MRO of o. Python makes it on the first read in a frame.
PyObject* mro_source(PyObject* tx, PyObject* const* args, size_t /*nargs*/) {
  return guarded([&]() -> PyObject* {
    if (getattr(args[0], str_cls_source).is_none()) {
      return fail("no class source");
    }
    auto key =
        py::make_tuple(steal(PyLong_FromVoidPtr(args[1])), py::handle(args[2]));
    auto source = dict_get(output_attr(tx, str_mro_source_cache), key.ptr());
    if (source) {
      return source.release().ptr();
    }
    PyObject* argv[] = {args[0], tx, args[2]};
    return PyObject_VectorcallMethod(str_walk_mro, argv, 3, nullptr);
  });
}

PyObject* build(PyObject* tx, PyObject* value, PyObject* source) {
  static PyObject* fn = nullptr;
  if (fn == nullptr) {
    auto cls =
        py::module_::import("torch._dynamo.variables").attr("VariableTracker");
    fn = py::object(cls.attr("build")).release().ptr();
  }
  PyObject* argv[] = {tx, value, source};
  return PyObject_Vectorcall(fn, argv, 3, nullptr);
}

// vt_build(value, source): VariableTracker.build(tx, value, source).
PyObject* vt_build(PyObject* tx, PyObject* const* args, size_t /*nargs*/) {
  return guarded([&] { return build(tx, args[0], args[1]); });
}

// lazy_constant(value, source, type): VariableTracker.build for a value of the
// type int, float, bool or str.
PyObject* lazy_constant(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  static PyObject* cls = nullptr;
  static PyObject* cache_cls = nullptr;
  static PyObject* kwnames = PyTuple_Pack(1, str_source);
  return guarded([&]() -> PyObject* {
    if ((PyObject*)Py_TYPE(args[0]) != args[2]) {
      return fail("another type");
    }
    load(cls, "torch._dynamo.variables.lazy", "LazyConstantVariable");
    load(cache_cls, "torch._dynamo.variables.lazy", "LazyCache");
    auto cache = steal(PyObject_Vectorcall(cache_cls, args, 2, nullptr));
    PyObject* argv[] = {cache.ptr(), args[1]};
    return PyObject_Vectorcall(cls, argv, 1, kwnames);
  });
}

// method_function(o, name, func, source): the VT of func, a function on the
// MRO of o. Python makes and tracks it on the first read in a frame.
PyObject* method_function(
    PyObject* tx,
    PyObject* const* args,
    size_t /*nargs*/) {
  return guarded([&]() -> PyObject* {
    if (args[3] != Py_None) {
      auto tracked =
          getattr(output_attr(tx, str_side_effects), str_id_to_variable);
      auto id = steal(PyLong_FromVoidPtr(args[2]));
      if (dict_get(tracked, id.ptr())) {
        auto vt = steal(build(tx, args[2], args[3]));
        call_method(vt, str_realize);
        return vt.release().ptr();
      }
    }
    PyObject* argv[] = {args[0], tx, args[1], args[2]};
    return PyObject_VectorcallMethod(str_method_function, argv, 4, nullptr);
  });
}

// method_new(func, o, source): PyMethod_New(func, o).
PyObject* method_new(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  static PyObject* cls = nullptr;
  static PyObject* kwnames = PyTuple_Pack(1, str_source);
  return guarded([&] {
    load(cls, "torch._dynamo.variables", "UserMethodVariable");
    return PyObject_Vectorcall(cls, args, 2, kwnames);
  });
}

} // namespace

void init_getattr_ops(py::module& m) {
  str_cls_source = PyUnicode_InternFromString("cls_source");
  str_dict = PyUnicode_InternFromString("__dict__");
  str_get_python_backed_value =
      PyUnicode_InternFromString("get_python_backed_value");
  str_id_to_variable = PyUnicode_InternFromString("id_to_variable");
  str_is_modified = PyUnicode_InternFromString("is_modified");
  str_kinds = PyUnicode_InternFromString("attr_mutation_kinds");
  str_load_attr = PyUnicode_InternFromString("load_attr");
  str_method_function = PyUnicode_InternFromString("_method_function");
  str_mro_source_cache = PyUnicode_InternFromString("mro_source_cache");
  str_realize = PyUnicode_InternFromString("realize");
  str_set_stack_source =
      PyUnicode_InternFromString("set_nn_module_stack_source");
  str_stack_source = PyUnicode_InternFromString("get_nn_module_stack_source");
  str_store_attr_mutations = PyUnicode_InternFromString("store_attr_mutations");
  str_unsafe_raw = PyUnicode_InternFromString("unsafe_raw");
  str_walk_mro = PyUnicode_InternFromString("get_source_by_walking_mro");
  str_wrap_source =
      PyUnicode_InternFromString("maybe_wrap_nn_module_source_for_instance");
  def_cop(m, "vt_realize", vt_realize, 1);
  def_cop(m, "guard_no_pending_attr", guard_no_pending_attr, 2);
  def_cop(m, "pending_attr", pending_attr, 3);
  def_cop(m, "guard_not_in_instance_dict", guard_not_in_instance_dict, 2);
  def_cop(m, "instance_dict", instance_dict, 1);
  def_cop(m, "pydict_getitem", pydict_getitem, 2);
  def_cop(m, "pydict_contains", pydict_contains, 2);
  def_cop(m, "guard_not_in_pydict", guard_not_in_pydict, 2);
  def_cop(m, "guard_dict_unmodified", guard_dict_unmodified, 1);
  def_cop(m, "pytype_lookup", pytype_lookup, 2);
  def_cop(m, "member_get", member_get, 2);
  def_cop(m, "attr_source", attr_source, 2);
  def_cop(m, "dict_item_source", dict_item_source, 2);
  def_cop(m, "module_stack_source", module_stack_source, 3);
  def_cop(m, "nn_module_source", nn_module_source, 3);
  def_cop(m, "mro_source", mro_source, 3);
  def_cop(m, "vt_build", vt_build, 2);
  def_cop(m, "lazy_constant", lazy_constant, 3);
  def_cop(m, "method_function", method_function, 4);
  def_cop(m, "method_new", method_new, 3);
}

} // namespace torch::dynamo::ir
