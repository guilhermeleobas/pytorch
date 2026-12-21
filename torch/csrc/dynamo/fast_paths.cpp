// C fast paths for hot Python helpers of Dynamo tracing:
// - config_fast: ConfigModule attribute reads (torch/utils/_config_module.py).
// - stack_key: the stack_trace cache key of SubgraphTracer.create_proxy.

#include <torch/csrc/dynamo/fast_paths.h>
#include <torch/csrc/utils/pybind.h>

#include <algorithm>
#include <string>
#include <vector>

namespace torch::dynamo {

namespace py = pybind11;

// ConfigModule attribute reads in C. A config module's type has a Python
// __getattr__, so CPython's slot first runs the generic module lookup, which
// fails and makes an AttributeError, then calls __getattr__. For a name in
// _config (and not a real module or class attribute), config_getattro reads
// the common entry here; any other entry or name takes the original slot.
namespace config_fast {
getattrofunc orig_getattro = nullptr;
PyObject* sentinel = nullptr;
PyObject* immutable_types = nullptr;
PyObject *s_config, *s_hide, *s_deprecated, *s_alias, *s_env_force,
    *s_user_override, *s_env_default, *s_justknob, *s_default;

// The entry's value, nullptr with no error to take the Python path, or
// nullptr with an error.
PyObject* read_entry(PyObject* e) {
  auto attr = [&](PyObject* name) {
    return py::reinterpret_steal<py::object>(PyObject_GetAttr(e, name));
  };
  py::object hide = attr(s_hide);
  py::object deprecated = attr(s_deprecated);
  py::object alias = attr(s_alias);
  py::object justknob = attr(s_justknob);
  if (!hide || !deprecated || !alias || !justknob) {
    return nullptr;
  }
  if (hide.ptr() != Py_False || deprecated.ptr() != Py_False ||
      alias.ptr() != Py_None || justknob.ptr() != Py_None) {
    return nullptr;
  }
  py::object force = attr(s_env_force);
  if (!force) {
    return nullptr;
  }
  if (force.ptr() != sentinel) {
    return force.release().ptr();
  }
  py::object cv = attr(s_user_override);
  if (!cv) {
    return nullptr;
  }
  PyObject* val = nullptr;
  if (!PyContextVar_CheckExact(cv.ptr()) ||
      PyContextVar_Get(cv.ptr(), nullptr, &val) < 0) {
    return nullptr;
  }
  if (val != nullptr && val != sentinel) {
    return val;
  }
  Py_XDECREF(val);
  py::object env_default = attr(s_env_default);
  if (!env_default) {
    return nullptr;
  }
  if (env_default.ptr() != sentinel) {
    return env_default.release().ptr();
  }
  py::object def = attr(s_default);
  if (!def) {
    return nullptr;
  }
  int immutable = PyObject_IsInstance(def.ptr(), immutable_types);
  if (immutable < 0) {
    return nullptr;
  }
  // A mutable default is copied to user_override in Python.
  return immutable ? def.release().ptr() : nullptr;
}

PyObject* config_getattro(PyObject* self, PyObject* name) {
  if (PyUnicode_CheckExact(name) && PyModule_Check(self)) {
    PyObject* d = PyModule_GetDict(self);
    PyObject* cfg = PyDict_GetItemWithError(d, s_config);
    if (cfg != nullptr && PyDict_CheckExact(cfg) &&
        PyDict_GetItemWithError(d, name) == nullptr &&
        _PyType_Lookup(Py_TYPE(self), name) == nullptr) {
      PyObject* e = PyDict_GetItemWithError(cfg, name);
      if (e != nullptr) {
        PyObject* r = read_entry(e);
        if (r != nullptr) {
          return r;
        }
      }
    }
    if (PyErr_Occurred()) {
      return nullptr;
    }
  }
  return orig_getattro(self, name);
}

// Give the ConfigModule subclass cls the C lookup. False if its slot is not
// the one the first type had (a different __getattribute__).
bool install(py::handle cls, py::handle sent, py::handle immutable) {
  PyTypeObject* t = (PyTypeObject*)cls.ptr();
  if (!PyType_Check(cls.ptr()) || !(t->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
    return false;
  }
  if (t->tp_getattro == config_getattro) {
    return true;
  }
  if (orig_getattro == nullptr) {
    sentinel = sent.inc_ref().ptr();
    immutable_types = immutable.inc_ref().ptr();
    s_config = PyUnicode_InternFromString("_config");
    s_hide = PyUnicode_InternFromString("hide");
    s_deprecated = PyUnicode_InternFromString("deprecated");
    s_alias = PyUnicode_InternFromString("alias");
    s_env_force = PyUnicode_InternFromString("env_value_force");
    s_user_override = PyUnicode_InternFromString("user_override");
    s_env_default = PyUnicode_InternFromString("env_value_default");
    s_justknob = PyUnicode_InternFromString("justknob");
    s_default = PyUnicode_InternFromString("default");
    orig_getattro = t->tp_getattro;
  } else if (t->tp_getattro != orig_getattro) {
    return false;
  }
  t->tp_getattro = config_getattro;
  PyType_Modified(t);
  return true;
}
} // namespace config_fast

// The stack_trace cache key of SubgraphTracer.create_proxy for the inline
// chain from tx: the same tuple the Python code builds (filename, lineno,
// name, end_lineno, colno, end_colno, source lines) per frame, outermost
// first, without the torch/nn/modules frames and the uninteresting files.
namespace stack_key {
PyObject *s_f_code, *s_co_filename, *s_co_name, *s_lineno, *s_cur_inst,
    *s_positions, *s_end_lineno, *s_col_offset, *s_end_col_offset, *s_parent,
    *s_unknown;

py::object getattr_or(PyObject* o, PyObject* name, PyObject* dflt) {
  PyObject* r = PyObject_GetAttr(o, name);
  if (r == nullptr) {
    if (!PyErr_ExceptionMatches(PyExc_AttributeError)) {
      throw py::error_already_set();
    }
    PyErr_Clear();
    return py::reinterpret_borrow<py::object>(dflt);
  }
  return py::reinterpret_steal<py::object>(r);
}

py::object get(PyObject* o, PyObject* name) {
  PyObject* r = PyObject_GetAttr(o, name);
  if (r == nullptr) {
    throw py::error_already_set();
  }
  return py::reinterpret_steal<py::object>(r);
}

// linecache.getline(filename, lineno) with the cache read in C.
py::object getline(
    py::handle cache,
    py::handle getline_fn,
    py::handle filename,
    Py_ssize_t lineno) {
  PyObject* entry = PyDict_GetItemWithError(cache.ptr(), filename.ptr());
  if (entry != nullptr && PyTuple_Check(entry) &&
      PyTuple_GET_SIZE(entry) != 1 && PyTuple_GET_SIZE(entry) > 2 &&
      PyList_Check(PyTuple_GET_ITEM(entry, 2))) {
    PyObject* lines = PyTuple_GET_ITEM(entry, 2);
    if (1 <= lineno && lineno <= PyList_GET_SIZE(lines)) {
      return py::reinterpret_borrow<py::object>(
          PyList_GET_ITEM(lines, lineno - 1));
    }
    return py::str("");
  }
  if (PyErr_Occurred()) {
    throw py::error_already_set();
  }
  return getline_fn(filename, lineno);
}

py::object key(
    py::handle tx_in,
    py::handle uninteresting,
    py::handle cache,
    py::handle getline_fn) {
  if (s_f_code == nullptr) {
    s_f_code = PyUnicode_InternFromString("f_code");
    s_co_filename = PyUnicode_InternFromString("co_filename");
    s_co_name = PyUnicode_InternFromString("co_name");
    s_lineno = PyUnicode_InternFromString("lineno");
    s_cur_inst = PyUnicode_InternFromString("current_instruction");
    s_positions = PyUnicode_InternFromString("positions");
    s_end_lineno = PyUnicode_InternFromString("end_lineno");
    s_col_offset = PyUnicode_InternFromString("col_offset");
    s_end_col_offset = PyUnicode_InternFromString("end_col_offset");
    s_parent = PyUnicode_InternFromString("parent");
    s_unknown = PyUnicode_InternFromString("<unknown>");
  }
  std::vector<py::object> frames;
  py::object tx = py::reinterpret_borrow<py::object>(tx_in);
  while (!tx.is_none() && PyObject_IsTrue(tx.ptr())) {
    py::object code = get(tx.ptr(), s_f_code);
    py::object filename = getattr_or(code.ptr(), s_co_filename, s_unknown);
    std::string fname = py::cast<std::string>(filename);
    std::replace(fname.begin(), fname.end(), '\\', '/');
    bool from_nn = fname.find("torch/nn/modules") != std::string::npos;
    if (!from_nn) {
      int skip = PySequence_Contains(uninteresting.ptr(), filename.ptr());
      if (skip < 0) {
        throw py::error_already_set();
      }
      if (!skip) {
        py::object name = getattr_or(code.ptr(), s_co_name, s_unknown);
        py::object lineno = get(tx.ptr(), s_lineno);
        py::object positions =
            get(get(tx.ptr(), s_cur_inst).ptr(), s_positions);
        py::object end_kw = py::none(), colno = py::none(),
                   end_colno = py::none();
        if (!positions.is_none()) {
          end_kw = get(positions.ptr(), s_end_lineno);
          colno = get(positions.ptr(), s_col_offset);
          end_colno = get(positions.ptr(), s_end_col_offset);
        }
        // FrameSummary: end_lineno defaults to lineno.
        py::object end_lineno = end_kw.is_none() ? lineno : end_kw;
        py::list lines;
        if (!lineno.is_none()) {
          Py_ssize_t start = py::cast<Py_ssize_t>(lineno);
          Py_ssize_t last = start;
#if PY_VERSION_HEX >= 0x030D0000
          if (!end_lineno.is_none()) {
            last = py::cast<Py_ssize_t>(end_lineno);
          }
#endif
          for (Py_ssize_t l = start; l <= last; l++) {
            lines.append(getline(cache, getline_fn, filename, l));
          }
        }
        frames.push_back(py::make_tuple(
            filename,
            lineno,
            name,
            end_lineno,
            colno,
            end_colno,
            py::tuple(lines)));
      }
    }
    tx = getattr_or(tx.ptr(), s_parent, Py_None);
  }
  py::tuple out(frames.size());
  for (size_t i = 0; i < frames.size(); i++) {
    out[i] = frames[frames.size() - 1 - i];
  }
  return std::move(out);
}
} // namespace stack_key

PyObject* torch_c_dynamo_fast_paths_init() {
  static struct PyModuleDef module = {
      PyModuleDef_HEAD_INIT,
      "torch._C._dynamo.fast_paths",
      nullptr,
      -1,
      nullptr};
  PyObject* m = PyModule_Create(&module);
  if (m == nullptr) {
    return nullptr;
  }
#ifdef Py_GIL_DISABLED
  PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED);
#endif
  auto py_m = py::handle(m).cast<py::module>();
  py_m.def("install_config_getattro", &config_fast::install);
  py_m.def("stack_trace_key", &stack_key::key);
  return m;
}

} // namespace torch::dynamo
