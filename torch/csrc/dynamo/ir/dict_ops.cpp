// The dict ops. A dict's storage is a Python dict from HashableTracker keys to
// value VTs. An entry is a (tracker, value) tuple. Each op is a C function,
// registered as a COp: record time (its __call__) and replay (a CallOp node)
// run the same function.

#include <torch/csrc/dynamo/ir/common.h>

#include <array>

namespace torch::dynamo::ir {
namespace {

PyObject* str_check_allowed_side_effect = nullptr;
PyObject* str_dv_dict = nullptr;
PyObject* str_hash = nullptr;
PyObject* str_hash_is_identity = nullptr;
PyObject* str_ignore_mutation = nullptr;
PyObject* str_realize = nullptr;
PyObject* str_should_reconstruct_all = nullptr;
PyObject* str_value = nullptr;
PyObject* str_vt = nullptr;

// The Python objects the ops use. Loaded on the first use, because
// torch._dynamo imports this module.
struct PyObjects {
  PyTypeObject* tracker;
  PyObject* lazy_vt;
  PyObject* deleted_vt;
  PyObject* constant_vts;

  static const PyObjects& get() {
    static const PyObjects objects = load();
    return objects;
  }

 private:
  static PyObjects load() {
    auto attr = [](const char* module, const char* name) {
      return py::object(py::module_::import(module).attr(name)).release().ptr();
    };
    return {
        (PyTypeObject*)attr(
            "torch._dynamo.variables.hashable", "HashableTracker"),
        attr("torch._dynamo.variables.lazy", "LazyVariableTracker"),
        attr("torch._dynamo.variables.misc", "DeletedVariable"),
        attr("torch._dynamo.variables.constant", "_CONSTANT_VT_CLASSES")};
  }
};

PyObject* fail(const char* what) {
  PyErr_SetString(guard_failure, what);
  return nullptr;
}

py::object steal(PyObject* r) {
  if (r == nullptr) {
    throw py::error_already_set();
  }
  return py::reinterpret_steal<py::object>(r);
}

template <typename F>
PyObject* guarded(F f) {
  try {
    return f();
  } catch (py::error_already_set& e) {
    e.restore();
    return nullptr;
  }
}

// Whether v has a type whose hash and compare run no Python code.
bool is_primitive(PyObject* v) {
  PyTypeObject* t = Py_TYPE(v);
  return t == &PyUnicode_Type || t == &PyLong_Type || t == &PyBool_Type ||
      t == &PyFloat_Type || v == Py_None || t == &PyBytes_Type ||
      t == &PyComplex_Type || v == Py_Ellipsis;
}

PyObject* hash_result(Py_hash_t h) {
  return h == -1 ? nullptr : PyLong_FromSsize_t(h);
}

// The probe of dict_find: a key that is equal to each key with the same hash.
// A subclass of HashableTracker, so Python calls its __eq__ first.
thread_local Py_hash_t probe_hash = 0;
thread_local PyObject* probe_found = nullptr; // borrowed

Py_hash_t probe_tp_hash(PyObject* /*self*/) {
  return probe_hash;
}

PyObject* probe_tp_richcompare(
    PyObject* /*self*/,
    PyObject* stored,
    int /*op*/) {
  probe_found = stored;
  Py_RETURN_TRUE;
}

PyObject* make_probe() {
  static std::array<PyType_Slot, 3> slots{
      {{Py_tp_hash, (void*)probe_tp_hash},
       {Py_tp_richcompare, (void*)probe_tp_richcompare},
       {0, nullptr}}};
  static PyType_Spec spec = {
      "torch._C._dynamo.ir.DictProbe", 0, 0, Py_TPFLAGS_DEFAULT, slots.data()};
  auto bases = steal(PyTuple_Pack(1, (PyObject*)PyObjects::get().tracker));
  auto type = steal(PyType_FromSpecWithBases(&spec, bases.ptr()));
  auto* t = (PyTypeObject*)type.release().ptr();
  return steal(t->tp_alloc(t, 0)).release().ptr();
}

// The first entry of d with hash h (borrowed). 1: found, 0: none, -1: error.
int find(PyObject* d, Py_hash_t h, PyObject** key, PyObject** value) {
  static PyObject* probe = make_probe();
  probe_hash = h;
  probe_found = nullptr;
  *value = PyDict_GetItemWithError(d, probe);
  if (*value == nullptr) {
    return PyErr_Occurred() ? -1 : 0;
  }
  *key = probe_found;
  return (PyObject*)Py_TYPE(*value) != PyObjects::get().deleted_vt;
}

// len(d)
PyObject* dict_len(PyObject* /*tx*/, PyObject* const* args, size_t /*nargs*/) {
  return PyLong_FromSsize_t(PyDict_GET_SIZE(args[0]));
}

// The value of a constant VT. Another VT has no nodes: its hash or compare can
// run user code.
py::object constant_value(PyObject* vt) {
  const auto& objects = PyObjects::get();
  auto real = py::reinterpret_borrow<py::object>(vt);
  if (PyType_IsSubtype(Py_TYPE(vt), (PyTypeObject*)objects.lazy_vt)) {
    real = steal(PyObject_CallMethodNoArgs(vt, str_realize));
  }
  int constant =
      PySet_Contains(objects.constant_vts, (PyObject*)Py_TYPE(real.ptr()));
  if (constant < 0) {
    throw py::error_already_set();
  }
  auto value = constant == 0 ? py::object()
                             : steal(PyObject_GetAttr(real.ptr(), str_value));
  if (!value || !is_primitive(value.ptr())) {
    PyErr_Format(
        missing_nodes,
        "Dynamo IR: no nodes for the hash or compare of a %s",
        Py_TYPE(real.ptr())->tp_name);
    throw py::error_already_set();
  }
  return value;
}

// const_hash(vt): hash(v) of a constant.
PyObject* const_hash(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return guarded([&] {
    return hash_result(PyObject_Hash(constant_value(args[0]).ptr()));
  });
}

// const_equal(a, b): a is b or a == b, for constants.
PyObject* const_equal(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return guarded([&]() -> PyObject* {
    auto a = constant_value(args[0]);
    auto b = constant_value(args[1]);
    int r = PyObject_RichCompareBool(a.ptr(), b.ptr(), Py_EQ);
    return r < 0 ? nullptr : PyBool_FromLong(r);
  });
}

// dict_find(d, h): the first entry with the hash h, or None. It compares no
// keys, so it runs no user code.
PyObject* dict_find(PyObject* /*tx*/, PyObject* const* args, size_t /*nargs*/) {
  return guarded([&]() -> PyObject* {
    PyObject *key = nullptr, *value = nullptr;
    int r = find(args[0], PyLong_AsSsize_t(args[1]), &key, &value);
    if (r < 0) {
      return nullptr;
    }
    return r == 0 ? Py_NewRef(Py_None) : PyTuple_Pack(2, key, value);
  });
}

// entry_key(e): the key VT.
PyObject* entry_key(PyObject* /*tx*/, PyObject* const* args, size_t /*nargs*/) {
  return PyObject_GetAttr(PyTuple_GET_ITEM(args[0], 0), str_vt);
}

// entry_value(e): the value VT.
PyObject* entry_value(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return Py_NewRef(PyTuple_GET_ITEM(args[0], 1));
}

// guard_vt_type(vt, cls): type(vt) is cls, for a VT that an op read.
PyObject* guard_vt_type(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return (PyObject*)Py_TYPE(args[0]) == args[1] ? Py_NewRef(Py_None)
                                                : fail("another type of VT");
}

// A HashableTracker for the constant key with the hash h, without its __init__.
py::object new_hashable_tracker(PyObject* key, PyObject* h) {
  PyTypeObject* type = PyObjects::get().tracker;
  auto t = steal(type->tp_alloc(type, 0));
  if (PyObject_SetAttr(t.ptr(), str_vt, key) < 0 ||
      PyObject_SetAttr(t.ptr(), str_hash, h) < 0 ||
      PyObject_SetAttr(t.ptr(), str_hash_is_identity, Py_False) < 0) {
    throw py::error_already_set();
  }
  return t;
}

// dict_insert(d, key, h, value): d[key] = value for a hash h that
// dict_find did not find, so nothing is compared.
PyObject* dict_insert(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return guarded([&] {
    auto tracker = new_hashable_tracker(args[1], args[2]);
    return PyDict_SetItem(args[0], tracker.ptr(), args[3]) < 0
        ? nullptr
        : Py_NewRef(Py_None);
  });
}

// dict_replace(d, entry, value): the write to a key that is present. The stored
// key stays.
PyObject* dict_replace(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return PyDict_SetItem(args[0], PyTuple_GET_ITEM(args[1], 0), args[2]) < 0
      ? nullptr
      : Py_NewRef(Py_None);
}

// dict_delete(d, entry)
PyObject* dict_delete(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return PyDict_DelItem(args[0], PyTuple_GET_ITEM(args[1], 0)) < 0
      ? nullptr
      : Py_NewRef(Py_None);
}

// dict_popitem(d): the last entry, which is removed.
PyObject* dict_popitem(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return PyObject_CallMethod(args[0], "popitem", nullptr);
}

PyObject* dict_clear(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  PyDict_Clear(args[0]);
  return Py_NewRef(Py_None);
}

// reconstruct_all(vt): a removed key is not a key update.
PyObject* reconstruct_all(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return PyObject_SetAttr(args[0], str_should_reconstruct_all, Py_True) < 0
      ? nullptr
      : Py_NewRef(Py_None);
}

// check_side_effect(vt): vt may be written here, although this path does not.
PyObject* check_side_effect(
    PyObject* tx,
    PyObject* const* args,
    size_t /*nargs*/) {
  return guarded([&] {
    auto output = steal(PyObject_GetAttr(tx, str_output));
    auto effects = steal(PyObject_GetAttr(output.ptr(), str_side_effects));
    auto ignored = steal(PyObject_GetAttr(effects.ptr(), str_ignore_mutation));
    int skip = PySequence_Contains(ignored.ptr(), args[0]);
    if (skip < 0) {
      throw py::error_already_set();
    }
    if (skip == 0) {
      steal(PyObject_CallMethodOneArg(
          effects.ptr(), str_check_allowed_side_effect, args[0]));
    }
    return Py_NewRef(Py_None);
  });
}

// A key compare in d can run a user __eq__. Its exception must reach the
// caller: fn would run the __eq__ again.
PyObject* user_code_result(PyObject* r) {
  user_error = r == nullptr;
  return r;
}

PyObject* dict_empty(
    PyObject* /*tx*/,
    PyObject* const* /*args*/,
    size_t /*nargs*/) {
  return PyDict_New();
}

// dict_copy(d): compares keys only when d has many removed entries.
PyObject* dict_copy(PyObject* /*tx*/, PyObject* const* args, size_t /*nargs*/) {
  return user_code_result(PyDict_Copy(args[0]));
}

// dict_merge(d, other): d.update(other)
PyObject* dict_merge(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return user_code_result(
      PyDict_Update(args[0], args[1]) < 0 ? nullptr : Py_NewRef(Py_None));
}

// view_dict(view): the dict VT of a view VT.
PyObject* view_dict(PyObject* /*tx*/, PyObject* const* args, size_t /*nargs*/) {
  return PyObject_GetAttr(args[0], str_dv_dict);
}

} // namespace

void init_dict_ops(py::module& m) {
  str_check_allowed_side_effect =
      PyUnicode_InternFromString("check_allowed_side_effect");
  str_dv_dict = PyUnicode_InternFromString("dv_dict");
  str_hash = PyUnicode_InternFromString("_hash");
  str_hash_is_identity = PyUnicode_InternFromString("_hash_is_identity");
  str_ignore_mutation =
      PyUnicode_InternFromString("ignore_mutation_on_these_variables");
  str_should_reconstruct_all =
      PyUnicode_InternFromString("should_reconstruct_all");
  str_realize = PyUnicode_InternFromString("realize");
  str_value = PyUnicode_InternFromString("value");
  str_vt = PyUnicode_InternFromString("vt");

  def_cop(m, "dict_len", dict_len, 1);
  def_cop(m, "const_hash", const_hash, 1);
  def_cop(m, "dict_find", dict_find, 2);
  def_cop(m, "entry_key", entry_key, 1);
  def_cop(m, "entry_value", entry_value, 1);
  def_cop(m, "const_equal", const_equal, 2);
  def_cop(m, "guard_vt_type", guard_vt_type, 2);
  def_cop(m, "dict_insert", dict_insert, 4);
  def_cop(m, "dict_replace", dict_replace, 3);
  def_cop(m, "dict_delete", dict_delete, 2);
  def_cop(m, "dict_popitem", dict_popitem, 1);
  def_cop(m, "dict_clear", dict_clear, 1);
  def_cop(m, "reconstruct_all", reconstruct_all, 1);
  def_cop(m, "check_side_effect", check_side_effect, 1);
  def_cop(m, "dict_empty", dict_empty, 0);
  def_cop(m, "dict_copy", dict_copy, 1);
  def_cop(m, "dict_merge", dict_merge, 2);
  def_cop(m, "view_dict", view_dict, 1);
}

} // namespace torch::dynamo::ir
