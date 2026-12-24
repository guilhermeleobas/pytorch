// The lookup of @m_cached (torch/_dynamo/ir/cache.py). A hit stays in C++: the
// key, the table lookup and the replay. A miss calls Python, which records.

#include <torch/csrc/dynamo/ir/common.h>
#include <torch/csrc/dynamo/ir/program.h>
#include <torch/csrc/utils/pythoncapi_compat.h>

#include <structmember.h>

#include <array>

namespace torch::dynamo::ir {

thread_local bool user_error = false;

namespace {

// The Python objects the lookup uses. Loaded on the first call, because
// torch._dynamo imports this module.
struct PyObjects {
  PyTypeObject* vt;
  PyTypeObject* lazy_vt;
  PyTypeObject* user_vt;
  PyTypeObject* class_key;
  PyTypeObject* graph_result_cache;
  PyObject* wrap;
  PyObject* counters;

  static const PyObjects& get() {
    static const PyObjects objects = load();
    return objects;
  }

 private:
  static PyObjects load() {
    auto variables = py::module_::import("torch._dynamo.variables");
    auto cache = py::module_::import("torch._dynamo.ir.cache");
    auto utils = py::module_::import("torch._dynamo.utils");
    auto attr = [](const py::module_& m, const char* name) {
      return py::object(m.attr(name)).release().ptr();
    };
    return {
        (PyTypeObject*)attr(variables, "VariableTracker"),
        (PyTypeObject*)attr(variables, "LazyVariableTracker"),
        (PyTypeObject*)attr(variables, "UserDefinedObjectVariable"),
        (PyTypeObject*)attr(cache, "ClassKey"),
        (PyTypeObject*)attr(cache, "GraphResultCache"),
        attr(cache, "_wrap"),
        attr(utils, "counters")};
  }
};

PyObject* str_ir_builder = nullptr;
PyObject* str_splice = nullptr;
PyObject* str_program = nullptr;
PyObject* str_unwrap = nullptr;
PyObject* str_original_value = nullptr;
PyObject* str_python_type = nullptr;
PyObject* str_m_cache = nullptr;
PyObject* str_m_cache_hit = nullptr;
PyObject* str_m_cache_skip = nullptr;
PyObject* str_lazy_result = nullptr;
PyObject* str_created = nullptr;
PyObject* str__cache = nullptr;
PyObject* str_vt_cls = nullptr;

// Owns r, a new reference. Throws the Python error if r is null.
py::object steal(PyObject* r) {
  if (r == nullptr) {
    throw py::error_already_set();
  }
  return py::reinterpret_steal<py::object>(r);
}

// The base class of IRBuilder: the flags that each lookup reads.
struct BuilderFlags {
  PyObject_HEAD
  // Use the cache.
  char cache_enabled;
  // The builder records.
  char enabled;
};

std::array<PyMemberDef, 3> builder_flags_members{
    {{"cache_enabled",
      T_BOOL,
      offsetof(BuilderFlags, cache_enabled),
      0,
      nullptr},
     {"enabled", T_BOOL, offsetof(BuilderFlags, enabled), 0, nullptr},
     {nullptr}}};

PyTypeObject builder_flags_type = {PyVarObject_HEAD_INIT(nullptr, 0)
};

const BuilderFlags& flags(const py::object& builder) {
  if (!PyObject_TypeCheck(builder.ptr(), &builder_flags_type)) {
    PyErr_Format(
        PyExc_TypeError, "expected an IRBuilder, got %R", builder.ptr());
    throw py::error_already_set();
  }
  return *(BuilderFlags*)builder.ptr();
}

// cls.tp_version_tag, which CPython changes when cls or a base changes. 0 if
// cls has no valid tag.
unsigned int type_version(PyTypeObject* cls) {
#if PY_VERSION_HEX >= 0x030C0000
  // Before 3.12, the attribute lookups of the class assign the tag.
  if (cls->tp_version_tag == 0) {
    PyUnstable_Type_AssignVersionTag(cls);
  }
#endif
  return cls->tp_version_tag;
}

// ClassKey(vt, cls, tag), without a call to its Python __new__.
py::object class_key(PyTypeObject* vt, PyObject* cls) {
  if (!PyType_Check(cls)) {
    PyErr_Format(PyExc_TypeError, "expected a class, got %R", cls);
    throw py::error_already_set();
  }
  auto tag = steal(PyLong_FromUnsignedLong(type_version((PyTypeObject*)cls)));
  PyTypeObject* type = PyObjects::get().class_key;
  auto key = steal(type->tp_alloc(type, 3));
  PyTuple_SET_ITEM(key.ptr(), 0, Py_NewRef((PyObject*)vt));
  PyTuple_SET_ITEM(key.ptr(), 1, Py_NewRef(cls));
  PyTuple_SET_ITEM(key.ptr(), 2, tag.release().ptr());
  return key;
}

// The part of the key for an argument: the type of a VT, or the argument
// itself, since the graph has it as a constant.
py::object key_part(PyObject* a) {
  const auto& objects = PyObjects::get();
  PyTypeObject* t = Py_TYPE(a);
  if (t == objects.lazy_vt) {
    // The result of a graph: its real VT has the same key.
    auto cache = steal(PyObject_GetAttr(a, str__cache));
    if (Py_TYPE(cache.ptr()) == objects.graph_result_cache) {
      return steal(PyObject_GetAttr(cache.ptr(), str_vt_cls));
    }
    // The VT itself if it is not realized.
    auto vt = steal(PyObject_CallMethodNoArgs(a, str_unwrap));
    if (vt.ptr() != a) {
      return key_part(vt.ptr());
    }
    auto value = steal(PyObject_CallMethodNoArgs(a, str_original_value));
    return class_key(t, (PyObject*)Py_TYPE(value.ptr()));
  }
  if (PyType_IsSubtype(t, objects.user_vt)) {
    auto cls = steal(PyObject_CallMethodNoArgs(a, str_python_type));
    return class_key(t, cls.ptr());
  }
  return py::reinterpret_borrow<py::object>(
      PyType_IsSubtype(t, objects.vt) ? (PyObject*)t : a);
}

// d[key], or null if d has no key.
py::object dict_get(PyObject* d, PyObject* key) {
  PyObject* found = nullptr;
  if (PyDict_GetItemRef(d, key, &found) < 0) {
    throw py::error_already_set();
  }
  return py::reinterpret_steal<py::object>(found);
}

// counters[group][name] += 1. The dict calls skip the Python __setitem__
// lookup of Counter.
void count(PyObject* group, PyObject* name) {
  PyObject* counters = PyObjects::get().counters;
  auto counter = dict_get(counters, group);
  if (!counter) {
    // The defaultdict makes it.
    counter = steal(PyObject_GetItem(counters, group));
  }
  auto old = dict_get(counter.ptr(), name);
  Py_ssize_t n = old ? PyLong_AsSsize_t(old.ptr()) : 0;
  auto value = steal(PyLong_FromSsize_t(n + 1));
  if (PyDict_SetItem(counter.ptr(), name, value.ptr()) < 0) {
    throw py::error_already_set();
  }
}

// The result of graph on args as a VT. Null if the graph does not apply: a
// guard failed or an op raised.
py::object replay(
    const py::object& graph,
    PyObject* tx,
    PyObject* const* args,
    size_t nargs) {
  const auto& objects = PyObjects::get();
  // Owned: the replay can run code that clears the cache.
  auto program = steal(PyObject_GetAttr(graph.ptr(), str_program));
  user_error = false;
  PyObject* r = program.cast<Program&>().run(tx, args, nargs);
  if (r != nullptr && !PyObject_TypeCheck(r, objects.vt)) {
    std::array<PyObject*, 2> argv{tx, r};
    PyObject* vt = PyObject_Vectorcall(objects.wrap, argv.data(), 2, nullptr);
    Py_DECREF(r);
    r = vt;
    if (r != nullptr && Py_TYPE(r) == objects.lazy_vt) {
      count(str_lazy_result, str_created);
    }
  }
  if (r == nullptr) {
    if (user_error || !PyErr_ExceptionMatches(PyExc_Exception)) {
      throw py::error_already_set();
    }
    PyErr_Clear();
  }
  return py::reinterpret_steal<py::object>(r);
}

// fn with a cache in front of it.
struct CachedFn {
  PyObject_HEAD
  vectorcallfunc vectorcall;
  PyObject* fn;
  // record(tx, key, *args): the result of a call that no graph applies to.
  PyObject* record;
  // key -> its graphs, tried in order. None in place of a graph: run fn.
  PyObject* cache;
  PyObject* dict;
};

py::object call(
    CachedFn* self,
    PyObject* const* args,
    size_t nargsf,
    PyObject* kwnames) {
  size_t n = PyVectorcall_NARGS(nargsf);
  auto call_fn = [&] {
    return steal(PyObject_Vectorcall(self->fn, args, nargsf, kwnames));
  };
  if (n == 0 || (kwnames != nullptr && PyTuple_GET_SIZE(kwnames) > 0)) {
    return call_fn();
  }
  PyObject* tx = args[0];
  auto builder = steal(PyObject_GetAttr(tx, str_ir_builder));
  if (!flags(builder).cache_enabled) {
    return call_fn();
  }
  auto key = steal(PyTuple_New(static_cast<Py_ssize_t>(n) - 1));
  for (size_t i = 1; i < n; i++) {
    PyTuple_SET_ITEM(key.ptr(), i - 1, key_part(args[i]).release().ptr());
  }
  auto graphs = dict_get(self->cache, key.ptr());
  for (Py_ssize_t i = 0; graphs && i < PyList_GET_SIZE(graphs.ptr()); i++) {
    auto graph = steal(PyList_GetItemRef(graphs.ptr(), i));
    if (graph.is_none()) {
      count(str_m_cache, str_m_cache_skip);
      return call_fn();
    }
    auto out = replay(graph, tx, args + 1, n - 1);
    if (!out) {
      continue;
    }
    count(str_m_cache, str_m_cache_hit);
    // Inside another recording, the graph is copied into the outer graph.
    if (flags(builder).enabled) {
      auto inputs = steal(PyTuple_New(static_cast<Py_ssize_t>(n) - 1));
      for (size_t j = 1; j < n; j++) {
        PyTuple_SET_ITEM(inputs.ptr(), j - 1, Py_NewRef(args[j]));
      }
      return steal(PyObject_CallMethodObjArgs(
          builder.ptr(),
          str_splice,
          graph.ptr(),
          inputs.ptr(),
          out.ptr(),
          nullptr));
    }
    return out;
  }
  c10::SmallVector<PyObject*, 8> argv{tx, key.ptr()};
  argv.append(args + 1, args + n);
  return steal(
      PyObject_Vectorcall(self->record, argv.data(), argv.size(), nullptr));
}

PyObject* cached_fn_vectorcall(
    PyObject* self,
    PyObject* const* args,
    size_t nargsf,
    PyObject* kwnames) {
  try {
    return call((CachedFn*)self, args, nargsf, kwnames).release().ptr();
  } catch (py::error_already_set& e) {
    e.restore();
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
  }
  return nullptr;
}

PyObject* cached_fn_new(PyTypeObject* type, PyObject* args, PyObject* kwargs) {
  PyObject *fn = nullptr, *record = nullptr, *cache = nullptr;
  if (!PyArg_ParseTuple(args, "OOO!", &fn, &record, &PyDict_Type, &cache)) {
    return nullptr;
  }
  auto* self = (CachedFn*)type->tp_alloc(type, 0);
  if (self != nullptr) {
    self->vectorcall = cached_fn_vectorcall;
    self->fn = Py_NewRef(fn);
    self->record = Py_NewRef(record);
    self->cache = Py_NewRef(cache);
  }
  return (PyObject*)self;
}

int cached_fn_traverse(PyObject* o, visitproc visit, void* arg) {
  auto* self = (CachedFn*)o;
  Py_VISIT(self->fn);
  Py_VISIT(self->record);
  Py_VISIT(self->cache);
  Py_VISIT(self->dict);
  return 0;
}

int cached_fn_clear(PyObject* o) {
  auto* self = (CachedFn*)o;
  Py_CLEAR(self->fn);
  Py_CLEAR(self->record);
  Py_CLEAR(self->cache);
  Py_CLEAR(self->dict);
  return 0;
}

void cached_fn_dealloc(PyObject* o) {
  PyObject_GC_UnTrack(o);
  cached_fn_clear(o);
  Py_TYPE(o)->tp_free(o);
}

std::array<PyMemberDef, 2> cached_fn_members{
    {{"cache", T_OBJECT_EX, offsetof(CachedFn, cache), READONLY, nullptr},
     {nullptr}}};

// functools.wraps writes to __dict__.
std::array<PyGetSetDef, 2> cached_fn_getset{
    {{"__dict__",
      PyObject_GenericGetDict,
      PyObject_GenericSetDict,
      nullptr,
      nullptr},
     {nullptr}}};

PyTypeObject cached_fn_type = {PyVarObject_HEAD_INIT(nullptr, 0)
};

} // namespace

void init_cache(py::module& m) {
  str_ir_builder = PyUnicode_InternFromString("ir_builder");
  str_splice = PyUnicode_InternFromString("splice");
  str_program = PyUnicode_InternFromString("program");
  str_unwrap = PyUnicode_InternFromString("unwrap");
  str_original_value = PyUnicode_InternFromString("original_value");
  str_python_type = PyUnicode_InternFromString("python_type");
  str_m_cache = PyUnicode_InternFromString("m_cache");
  str_m_cache_hit = PyUnicode_InternFromString("m_cache_hit");
  str_m_cache_skip = PyUnicode_InternFromString("m_cache_skip");
  str_lazy_result = PyUnicode_InternFromString("lazy_result");
  str_created = PyUnicode_InternFromString("created");
  str__cache = PyUnicode_InternFromString("_cache");
  str_vt_cls = PyUnicode_InternFromString("vt_cls");

  cached_fn_type.tp_name = "torch._C._dynamo.ir.CachedFn";
  cached_fn_type.tp_basicsize = sizeof(CachedFn);
  cached_fn_type.tp_flags =
      Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC | Py_TPFLAGS_HAVE_VECTORCALL;
  cached_fn_type.tp_new = cached_fn_new;
  cached_fn_type.tp_call = PyVectorcall_Call;
  cached_fn_type.tp_vectorcall_offset = offsetof(CachedFn, vectorcall);
  cached_fn_type.tp_dictoffset = offsetof(CachedFn, dict);
  cached_fn_type.tp_traverse = cached_fn_traverse;
  cached_fn_type.tp_clear = cached_fn_clear;
  cached_fn_type.tp_dealloc = cached_fn_dealloc;
  cached_fn_type.tp_members = cached_fn_members.data();
  cached_fn_type.tp_getset = cached_fn_getset.data();
  if (PyType_Ready(&cached_fn_type) < 0) {
    throw py::error_already_set();
  }
  m.attr("CachedFn") = py::handle((PyObject*)&cached_fn_type);

  builder_flags_type.tp_name = "torch._C._dynamo.ir.BuilderFlags";
  builder_flags_type.tp_basicsize = sizeof(BuilderFlags);
  builder_flags_type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  builder_flags_type.tp_new = PyType_GenericNew;
  builder_flags_type.tp_members = builder_flags_members.data();
  if (PyType_Ready(&builder_flags_type) < 0) {
    throw py::error_already_set();
  }
  m.attr("BuilderFlags") = py::handle((PyObject*)&builder_flags_type);

  m.def("type_version", [](const py::type& cls) {
    return type_version((PyTypeObject*)cls.ptr());
  });
}

} // namespace torch::dynamo::ir
