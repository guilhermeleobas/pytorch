// Ops that are not on one VT type: the index conversions that
// PySequence_GetItem, PySequence_SetItem and PySequence_DelItem do before they
// call the slot, and the checks on a boxed VT that a slot path needs (C
// functions, registered as COps).

#include <torch/csrc/dynamo/ir/common.h>

namespace torch::dynamo::ir {
namespace {

// The sign of the int x: -1, 0 or 1.
int long_sign(PyObject* x) {
  int overflow = 0;
  long long v = PyLong_AsLongLongAndOverflow(x, &overflow);
  if (overflow != 0) {
    return overflow;
  }
  return (v > 0) - (v < 0);
}

// pynumber_as_ssize_t(x, err): PyNumber_AsSsize_t(x, err) on an int item:
// _PyNumber_Index is the nb_index slot, dispatched before the op. Out of the
// Py_ssize_t range raises err("cannot fit 'int' into an index-sized
// integer"), or clips to the range when err is None. A C ssize_t, so a bool or
// an int subclass comes back as a plain int.
PyObject* pynumber_as_ssize_t(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  PyObject* x = args[0];
  PyObject* err = args[1];
  Py_ssize_t v = PyLong_AsSsize_t(x);
  if (v == -1 && PyErr_Occurred()) {
    if (!PyErr_ExceptionMatches(PyExc_OverflowError)) {
      return nullptr;
    }
    PyErr_Clear();
    if (err == Py_None) {
      return PyLong_FromSsize_t(
          long_sign(x) > 0 ? PY_SSIZE_T_MAX : PY_SSIZE_T_MIN);
    }
    PyErr_SetString(err, "cannot fit 'int' into an index-sized integer");
    return nullptr;
  }
  return PyLong_CheckExact(x) ? Py_NewRef(x) : PyLong_FromSsize_t(v);
}

// wrap_index(i, n): i + n if i is negative, else i: the index
// PySequence_GetItem, PySequence_SetItem and PySequence_DelItem give to the
// slot.
PyObject* wrap_index(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  PyObject* i = args[0];
  return long_sign(i) < 0 ? PyNumber_Add(i, args[1]) : Py_NewRef(i);
}

// The slot took its no-source path (no guards): a VT with a source is not
// this graph.
PyObject* vt_no_source(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  PyObject* source = PyObject_GetAttr(args[0], str_source);
  if (source == nullptr) {
    return nullptr;
  }
  Py_DECREF(source);
  if (source != Py_None) {
    PyErr_SetString(guard_failure, "a VT with a source");
    return nullptr;
  }
  return Py_NewRef(Py_None);
}

// The slot took its write path: an immutable VT is not this graph.
PyObject* vt_mutable(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  PyObject* r = PyObject_CallMethodNoArgs(args[0], str_is_mutable);
  if (r == nullptr) {
    return nullptr;
  }
  int ok = PyObject_IsTrue(r);
  Py_DECREF(r);
  if (ok < 0) {
    return nullptr;
  }
  if (ok == 0) {
    PyErr_SetString(guard_failure, "an immutable VT");
    return nullptr;
  }
  return Py_NewRef(Py_None);
}

} // namespace

void init_misc_ops(py::module& m) {
  def_cop(m, "pynumber_as_ssize_t", pynumber_as_ssize_t, 2);
  def_cop(m, "wrap_index", wrap_index, 2);
  def_cop(m, "vt_no_source", vt_no_source, 1);
  def_cop(m, "vt_mutable", vt_mutable, 1);
}

} // namespace torch::dynamo::ir
