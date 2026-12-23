// The tuple ops. Each op is a C function, registered as a COp: record time (its
// __call__) and replay (a CallOp node) run the same function.

#include <torch/csrc/dynamo/ir/common.h>

namespace torch::dynamo::ir {
namespace {

// tuple_new(*items): the tuple of the operands.
PyObject* tuple_new(PyObject* /*tx*/, PyObject* const* args, size_t nargs) {
  PyObject* t = PyTuple_New(static_cast<Py_ssize_t>(nargs));
  if (t == nullptr) {
    return nullptr;
  }
  for (size_t i = 0; i < nargs; i++) {
    PyTuple_SET_ITEM(t, static_cast<Py_ssize_t>(i), Py_NewRef(args[i]));
  }
  return t;
}

// len(t)
PyObject* tuple_len(PyObject* /*tx*/, PyObject* const* args, size_t /*nargs*/) {
  return PyLong_FromSsize_t(PyTuple_GET_SIZE(args[0]));
}

// t[i]: tupleitem (sq_item), IndexError if i is out of range.
PyObject* tuple_get(PyObject* /*tx*/, PyObject* const* args, size_t /*nargs*/) {
  return PyTuple_Type.tp_as_sequence->sq_item(args[0], as_ssize(args[1]));
}

// t[s]. t[:] is t, like CPython.
PyObject* tuple_slice(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return PyObject_GetItem(args[0], args[1]);
}

// a + b. With an empty side, CPython returns the other operand itself: not
// this graph.
PyObject* tuple_concat(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  PyObject* a = args[0];
  PyObject* b = args[1];
  if (PyTuple_GET_SIZE(a) == 0 || PyTuple_GET_SIZE(b) == 0) {
    PyErr_SetString(guard_failure, "tuple_concat: an empty operand");
    return nullptr;
  }
  return PySequence_Concat(a, b);
}

// t * n. An exact tuple returns itself for n == 1 or when empty: not this
// graph.
PyObject* tuple_repeat(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  PyObject* t = args[0];
  Py_ssize_t n = as_ssize(args[1]);
  if (PyTuple_GET_SIZE(t) == 0 || n == 1) {
    PyErr_SetString(guard_failure, "tuple_repeat: the result is the operand");
    return nullptr;
  }
  return PySequence_Repeat(t, n);
}

} // namespace

void init_tuple_ops(py::module& m) {
  def_cop(m, "tuple_new", tuple_new, -1);
  def_cop(m, "tuple_len", tuple_len, 1);
  def_cop(m, "tuple_get", tuple_get, 2);
  def_cop(m, "tuple_slice", tuple_slice, 2);
  def_cop(m, "tuple_concat", tuple_concat, 2);
  def_cop(m, "tuple_repeat", tuple_repeat, 2);
}

} // namespace torch::dynamo::ir
