// The list ops: reads and writes on a list's storage, a Python list of its
// item VTs. Each op is a C function, registered as a COp: record time (its
// __call__) and replay (a CallOp node) run the same function. The writes run
// after the slot's mutated() effect node, and give None.

#include <torch/csrc/dynamo/ir/common.h>

namespace torch::dynamo::ir {
namespace {

// len(t)
PyObject* list_len(PyObject* /*tx*/, PyObject* const* args, size_t /*nargs*/) {
  return PyLong_FromSsize_t(PyList_GET_SIZE(args[0]));
}

// t[i]: list_item (sq_item), IndexError if i is out of range.
PyObject* list_get(PyObject* /*tx*/, PyObject* const* args, size_t /*nargs*/) {
  return PyList_Type.tp_as_sequence->sq_item(args[0], as_ssize(args[1]));
}

// t[s]
PyObject* list_slice(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return PyObject_GetItem(args[0], args[1]);
}

// a + b. A list has no identity result: [] + x is a new list.
PyObject* list_concat(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return PySequence_Concat(args[0], args[1]);
}

// t * n, like list_repeat: x * 1 is a new list.
PyObject* list_repeat(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return PySequence_Repeat(args[0], as_ssize(args[1]));
}

// t[i] = v (v is a VT): list_ass_item (sq_ass_item).
PyObject* list_setitem(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return PyList_Type.tp_as_sequence->sq_ass_item(
             args[0], as_ssize(args[1]), args[2]) == 0
      ? Py_NewRef(Py_None)
      : nullptr;
}

// del t[i]: list_ass_item (sq_ass_item) with no value.
PyObject* list_delitem(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return PyList_Type.tp_as_sequence->sq_ass_item(
             args[0], as_ssize(args[1]), nullptr) == 0
      ? Py_NewRef(Py_None)
      : nullptr;
}

// t[s] = v (v: a list's storage).
PyObject* list_setslice(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return PyObject_SetItem(args[0], args[1], args[2]) == 0 ? Py_NewRef(Py_None)
                                                          : nullptr;
}

// del t[s]
PyObject* list_delslice(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  return PyObject_DelItem(args[0], args[1]) == 0 ? Py_NewRef(Py_None) : nullptr;
}

// t.extend(v): t[len(t):] = v. list_ass_slice copies v first when v is t.
PyObject* list_extend(
    PyObject* /*tx*/,
    PyObject* const* args,
    size_t /*nargs*/) {
  Py_ssize_t n = PyList_GET_SIZE(args[0]);
  return PyList_SetSlice(args[0], n, n, args[1]) == 0 ? Py_NewRef(Py_None)
                                                      : nullptr;
}

} // namespace

void init_list_ops(py::module& m) {
  def_cop(m, "list_len", list_len, 1);
  def_cop(m, "list_get", list_get, 2);
  def_cop(m, "list_slice", list_slice, 2);
  def_cop(m, "list_concat", list_concat, 2);
  def_cop(m, "list_repeat", list_repeat, 2);
  def_cop(m, "list_setitem", list_setitem, 3);
  def_cop(m, "list_delitem", list_delitem, 2);
  def_cop(m, "list_setslice", list_setslice, 3);
  def_cop(m, "list_delslice", list_delslice, 2);
  def_cop(m, "list_extend", list_extend, 2);
}

} // namespace torch::dynamo::ir
