// The lookup of @slot_cached (torch/_dynamo/rrjit/cache.py). A hit stays in
// C++: the key, the table lookup and the replay. A miss calls Python, which
// records.

#include <torch/csrc/dynamo/ir/common.h>
#include <torch/csrc/dynamo/ir/program.h>
#include <torch/csrc/utils/pythoncapi_compat.h>

#include <structmember.h>

#include <array>

namespace torch::dynamo::ir {

namespace {

PyObject* str_rrjit_graphs = nullptr;
PyObject* str_slot_graph = nullptr;
PyObject* str_hit = nullptr;
PyObject* str_no_graph = nullptr;

// A recording runs: the slots inside it are a part of its graph.
bool recording = false;

// torch._dynamo.utils.counters. Loaded on the first call, because torch._dynamo
// imports this module.
PyObject* counters_dict() {
  static PyObject* counters =
      py::object(py::module_::import("torch._dynamo.utils").attr("counters"))
          .release()
          .ptr();
  return counters;
}

// Owns r, a new reference. Throws the Python error if r is null.
py::object steal(PyObject* r) {
  if (r == nullptr) {
    throw py::error_already_set();
  }
  return py::reinterpret_steal<py::object>(r);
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
  PyObject* counters = counters_dict();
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

// fn with a cache in front of it.
struct CachedFn {
  PyObject_HEAD
  vectorcallfunc vectorcall;
  PyObject* fn;
  // record(key, *args): the result of a call that no graph applies to.
  PyObject* record;
  // restart(key): raises the exception that traces the frame again.
  PyObject* restart;
  // The VT classes that can be in a key -> the attribute with the user's class
  // that such a VT stands for, or None.
  PyObject* vt_classes;
  // key -> its program, or None to run fn.
  PyObject* cache;
  PyObject* dict;
};

// (VT class, cls, cls.tp_version_tag). CPython changes the tag when cls or a base
// changes, so the graph has what it reads from cls as constants. Null if cls is
// not a class, or has no tag: a change would not be seen.
py::object user_class_part(PyObject* vt_class, const py::object& cls) {
  if (!PyType_Check(cls.ptr())) {
    return py::object();
  }
  auto* type = (PyTypeObject*)cls.ptr();
#if PY_VERSION_HEX >= 0x030C0000
  // Before 3.12, the attribute lookups of the class assign the tag.
  PyUnstable_Type_AssignVersionTag(type);
#endif
  if (type->tp_version_tag == 0) {
    return py::object();
  }
  auto tag = steal(PyLong_FromUnsignedLong(type->tp_version_tag));
  return steal(PyTuple_Pack(3, vt_class, cls.ptr(), tag.ptr()));
}

// The part of the key for an argument: the class of a VT, with the user's class if
// it stands for one, or the argument itself, since the graph has it as a constant.
// Null if it cannot be in a key.
py::object key_part(PyObject* vt_classes, PyObject* a) {
  PyObject* t = (PyObject*)Py_TYPE(a);
  if (auto attr = dict_get(vt_classes, t)) {
    return attr.is_none()
        ? py::reinterpret_borrow<py::object>(t)
        : user_class_part(t, steal(PyObject_GetAttr(a, attr.ptr())));
  }
  // Not the class of a VT, which is the part for a VT of that class.
  bool constant = a == Py_None || PyUnicode_CheckExact(a) ||
      (PyType_CheckExact(a) && !dict_get(vt_classes, a));
  return py::reinterpret_borrow<py::object>(constant ? a : nullptr);
}

// tx.rrjit_graphs, the config flag at the start of the frame.
bool enabled(PyObject* tx) {
  PyObject* r = nullptr;
  if (PyObject_GetOptionalAttr(tx, str_rrjit_graphs, &r) < 0) {
    throw py::error_already_set();
  }
  return py::reinterpret_steal<py::object>(r).ptr() == Py_True;
}

py::object call(
    CachedFn* self,
    PyObject* const* args,
    size_t nargsf,
    PyObject* kwnames) {
  size_t n = PyVectorcall_NARGS(nargsf);
  auto call_fn = [&] {
    return steal(PyObject_Vectorcall(self->fn, args, nargsf, kwnames));
  };
  if (recording || n == 0 ||
      (kwnames != nullptr && PyTuple_GET_SIZE(kwnames) > 0) ||
      !enabled(args[0])) {
    return call_fn();
  }
  auto key = steal(PyTuple_New(static_cast<Py_ssize_t>(n) - 1));
  for (size_t i = 1; i < n; i++) {
    auto part = key_part(self->vt_classes, args[i]);
    if (!part) {
      return call_fn();
    }
    PyTuple_SET_ITEM(key.ptr(), i - 1, part.release().ptr());
  }
  // Owned: the replay can run code that clears the cache.
  auto program = dict_get(self->cache, key.ptr());
  if (program && program.is_none()) {
    count(str_slot_graph, str_no_graph);
    return call_fn();
  }
  if (program) {
    PyObject* r = program.cast<Program&>().run(args, n);
    if (r != nullptr) {
      count(str_slot_graph, str_hit);
      return steal(r);
    }
    if (PyErr_ExceptionMatches(late_guard_failure)) {
      PyErr_Clear();
      return steal(PyObject_CallOneArg(self->restart, key.ptr()));
    }
    if (!PyErr_ExceptionMatches(guard_failure)) {
      throw py::error_already_set();
    }
    PyErr_Clear();
  }
  c10::SmallVector<PyObject*, 8> argv{key.ptr()};
  argv.append(args, args + n);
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
  PyObject *fn = nullptr, *record = nullptr, *restart = nullptr,
           *vt_classes = nullptr, *cache = nullptr;
  if (!PyArg_ParseTuple(
          args,
          "OOOO!O!",
          &fn,
          &record,
          &restart,
          &PyDict_Type,
          &vt_classes,
          &PyDict_Type,
          &cache)) {
    return nullptr;
  }
  auto* self = (CachedFn*)type->tp_alloc(type, 0);
  if (self != nullptr) {
    self->vectorcall = cached_fn_vectorcall;
    self->fn = Py_NewRef(fn);
    self->record = Py_NewRef(record);
    self->restart = Py_NewRef(restart);
    self->vt_classes = Py_NewRef(vt_classes);
    self->cache = Py_NewRef(cache);
  }
  return (PyObject*)self;
}

int cached_fn_traverse(PyObject* o, visitproc visit, void* arg) {
  auto* self = (CachedFn*)o;
  Py_VISIT(self->fn);
  Py_VISIT(self->record);
  Py_VISIT(self->restart);
  Py_VISIT(self->vt_classes);
  Py_VISIT(self->cache);
  Py_VISIT(self->dict);
  return 0;
}

int cached_fn_clear(PyObject* o) {
  auto* self = (CachedFn*)o;
  Py_CLEAR(self->fn);
  Py_CLEAR(self->record);
  Py_CLEAR(self->restart);
  Py_CLEAR(self->vt_classes);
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
  str_rrjit_graphs = PyUnicode_InternFromString("rrjit_graphs");
  str_slot_graph = PyUnicode_InternFromString("slot_graph");
  str_hit = PyUnicode_InternFromString("hit");
  str_no_graph = PyUnicode_InternFromString("no graph");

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

  m.def("set_recording", [](bool on) { recording = on; });
}

} // namespace torch::dynamo::ir
