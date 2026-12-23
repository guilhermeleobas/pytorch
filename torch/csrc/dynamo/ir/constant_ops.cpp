// The ops on constants: int, float, bool, complex, str, bytes and None. Each
// op is a C function, registered as a COp: record time (its __call__) and
// replay (a CallOp node) run the same function.

#include <torch/csrc/dynamo/ir/common.h>

namespace torch::dynamo::ir {
namespace {

// An abstract API call on two primitives (operator.sub is PyNumber_Subtract).
#define IR_BINARY(name, api)                                        \
  PyObject* name(PyObject* /*tx*/, PyObject* const* args, size_t) { \
    return api(args[0], args[1]);                                   \
  }

#define IR_COMPARE(name, op)                                        \
  PyObject* name(PyObject* /*tx*/, PyObject* const* args, size_t) { \
    return PyObject_RichCompare(args[0], args[1], op);              \
  }

// type.__slot__(a, b): the slot of type (int.__add__ is long_add). The slot
// needs a to be a type instance (a subclass too); it takes any b.
#define IR_SLOT_BINARY(name, Type, slot)                            \
  PyObject* name(PyObject* /*tx*/, PyObject* const* args, size_t) { \
    return Type.tp_as_number->slot(args[0], args[1]);               \
  }

// type.__slot__(a): the unary slot of type (int.__neg__ is long_neg), on a
// type instance (a subclass too: int.__index__ of an IntEnum member).
#define IR_SLOT_UNARY(name, Type, slot)                             \
  PyObject* name(PyObject* /*tx*/, PyObject* const* args, size_t) { \
    return Type.tp_as_number->slot(args[0]);                        \
  }

// type.__bool__(a): nb_bool gives a C int; the slot wrapper gives a bool.
#define IR_SLOT_BOOL(name, Type)                                    \
  PyObject* name(PyObject* /*tx*/, PyObject* const* args, size_t) { \
    int r = Type.tp_as_number->nb_bool(args[0]);                    \
    return r < 0 ? nullptr : PyBool_FromLong(r);                    \
  }

// A slot of a type that is not a number slot, on an instance of that type
// (str.__len__ is sq_length, int.__repr__ is tp_repr).
#define IR_TYPE_UNARY(name, type_ptr, f)                            \
  PyObject* name(PyObject* /*tx*/, PyObject* const* args, size_t) { \
    return f(type_ptr, args[0]);                                    \
  }

// str and bytes sequence slots: a is an exact str (bytes).
#define IR_SEQ_BINARY(name, type_ptr, f)                            \
  PyObject* name(PyObject* /*tx*/, PyObject* const* args, size_t) { \
    return f(args[0], args[1]);                                     \
  }

PyObject* slot_repr(PyTypeObject* t, PyObject* a) {
  return t->tp_repr(a);
}

PyObject* slot_len(PyTypeObject* t, PyObject* a) {
  Py_ssize_t n = t->tp_as_sequence->sq_length(a);
  return n < 0 ? nullptr : PyLong_FromSsize_t(n);
}

PyObject* none_bool(PyTypeObject* /*t*/, PyObject* /*a*/) {
  return Py_NewRef(Py_False);
}

PyObject* contains(PyObject* a, PyObject* b) {
  int r = PySequence_Contains(a, b);
  return r < 0 ? nullptr : Py_NewRef(r ? Py_True : Py_False);
}

// str.__mul__ (wrap_indexargfunc): the count as PyNumber_AsSsize_t, then
// sq_repeat.
PyObject* repeat(PyObject* a, PyObject* b) {
  Py_ssize_t n = PyNumber_AsSsize_t(b, PyExc_OverflowError);
  if (n == -1 && PyErr_Occurred()) {
    return nullptr;
  }
  return Py_TYPE(a)->tp_as_sequence->sq_repeat(a, n);
}

// Each constant op: X(kind, name, kind arguments...). The name is the Python
// name, ir.<name> (constant.py: <type.__name__>_<slot>).
#define IR_CONSTANT_OPS(X)                                               \
  /* int: int.__add__ is the slot; the others are operator functions. */ \
  X(SLOT_BINARY, int_add, PyLong_Type, nb_add)                           \
  X(BINARY, int_sub, PyNumber_Subtract)                                  \
  X(BINARY, int_mul, PyNumber_Multiply)                                  \
  X(BINARY, int_floordiv, PyNumber_FloorDivide)                          \
  X(BINARY, int_mod, PyNumber_Remainder)                                 \
  X(BINARY, int_divmod, PyNumber_Divmod)                                 \
  X(BINARY, int_truediv, PyNumber_TrueDivide)                            \
  X(BINARY, int_and, PyNumber_And)                                       \
  X(BINARY, int_or, PyNumber_Or)                                         \
  X(BINARY, int_xor, PyNumber_Xor)                                       \
  X(BINARY, int_lshift, PyNumber_Lshift)                                 \
  X(BINARY, int_rshift, PyNumber_Rshift)                                 \
  X(COMPARE, int_lt, Py_LT)                                              \
  X(COMPARE, int_le, Py_LE)                                              \
  X(COMPARE, int_eq, Py_EQ)                                              \
  X(COMPARE, int_ne, Py_NE)                                              \
  X(COMPARE, int_gt, Py_GT)                                              \
  X(COMPARE, int_ge, Py_GE)                                              \
  X(SLOT_UNARY, int_neg, PyLong_Type, nb_negative)                       \
  X(SLOT_UNARY, int_pos, PyLong_Type, nb_positive)                       \
  X(SLOT_UNARY, int_abs, PyLong_Type, nb_absolute)                       \
  X(SLOT_UNARY, int_invert, PyLong_Type, nb_invert)                      \
  X(SLOT_BOOL, int_bool, PyLong_Type)                                    \
  X(SLOT_UNARY, int_int, PyLong_Type, nb_int)                            \
  X(SLOT_UNARY, int_index, PyLong_Type, nb_index)                        \
  X(SLOT_UNARY, int_float, PyLong_Type, nb_float)                        \
  /* float */                                                            \
  X(BINARY, float_add, PyNumber_Add)                                     \
  X(BINARY, float_sub, PyNumber_Subtract)                                \
  X(BINARY, float_mul, PyNumber_Multiply)                                \
  X(BINARY, float_truediv, PyNumber_TrueDivide)                          \
  X(BINARY, float_floordiv, PyNumber_FloorDivide)                        \
  X(BINARY, float_mod, PyNumber_Remainder)                               \
  X(BINARY, float_divmod, PyNumber_Divmod)                               \
  X(COMPARE, float_lt, Py_LT)                                            \
  X(COMPARE, float_le, Py_LE)                                            \
  X(COMPARE, float_eq, Py_EQ)                                            \
  X(COMPARE, float_ne, Py_NE)                                            \
  X(COMPARE, float_gt, Py_GT)                                            \
  X(COMPARE, float_ge, Py_GE)                                            \
  X(SLOT_UNARY, float_neg, PyFloat_Type, nb_negative)                    \
  X(SLOT_UNARY, float_pos, PyFloat_Type, nb_positive)                    \
  X(SLOT_UNARY, float_abs, PyFloat_Type, nb_absolute)                    \
  X(SLOT_BOOL, float_bool, PyFloat_Type)                                 \
  X(SLOT_UNARY, float_int, PyFloat_Type, nb_int)                         \
  X(SLOT_UNARY, float_float, PyFloat_Type, nb_float)                     \
  /* bool has its own nb_and, nb_or, nb_xor and nb_invert. */            \
  X(BINARY, bool_and, PyNumber_And)                                      \
  X(BINARY, bool_or, PyNumber_Or)                                        \
  X(BINARY, bool_xor, PyNumber_Xor)                                      \
  X(SLOT_UNARY, bool_invert, PyBool_Type, nb_invert)                     \
  /* complex has no order: its __lt__ gives NotImplemented. */           \
  X(BINARY, complex_add, PyNumber_Add)                                   \
  X(BINARY, complex_sub, PyNumber_Subtract)                              \
  X(BINARY, complex_mul, PyNumber_Multiply)                              \
  X(BINARY, complex_truediv, PyNumber_TrueDivide)                        \
  X(COMPARE, complex_eq, Py_EQ)                                          \
  X(COMPARE, complex_ne, Py_NE)                                          \
  X(SLOT_UNARY, complex_neg, PyComplex_Type, nb_negative)                \
  X(SLOT_UNARY, complex_pos, PyComplex_Type, nb_positive)                \
  X(SLOT_UNARY, complex_abs, PyComplex_Type, nb_absolute)                \
  X(SLOT_BOOL, complex_bool, PyComplex_Type)                             \
  /* len and repr */                                                     \
  X(TYPE_UNARY, str_len, &PyUnicode_Type, slot_len)                      \
  X(TYPE_UNARY, bytes_len, &PyBytes_Type, slot_len)                      \
  X(TYPE_UNARY, int_repr, &PyLong_Type, slot_repr)                       \
  X(TYPE_UNARY, bool_repr, &PyBool_Type, slot_repr)                      \
  X(TYPE_UNARY, float_repr, &PyFloat_Type, slot_repr)                    \
  X(TYPE_UNARY, complex_repr, &PyComplex_Type, slot_repr)                \
  X(TYPE_UNARY, str_repr, &PyUnicode_Type, slot_repr)                    \
  X(TYPE_UNARY, bytes_repr, &PyBytes_Type, slot_repr)                    \
  X(TYPE_UNARY, NoneType_repr, Py_TYPE(Py_None), slot_repr)              \
  X(TYPE_UNARY, NoneType_bool, Py_TYPE(Py_None), none_bool)              \
  X(TYPE_UNARY, ellipsis_repr, Py_TYPE(Py_Ellipsis), slot_repr)          \
  /* str: s % arg, the sequence slots and the comparisons */             \
  X(BINARY, str_mod, PyNumber_Remainder)                                 \
  X(SEQ_BINARY, str_getitem, &PyUnicode_Type, PyObject_GetItem)          \
  X(SEQ_BINARY, str_contains, &PyUnicode_Type, contains)                 \
  X(SEQ_BINARY, str_add, &PyUnicode_Type, PySequence_Concat)             \
  X(SEQ_BINARY, str_mul, &PyUnicode_Type, repeat)                        \
  X(COMPARE, str_lt, Py_LT)                                              \
  X(COMPARE, str_le, Py_LE)                                              \
  X(COMPARE, str_eq, Py_EQ)                                              \
  X(COMPARE, str_ne, Py_NE)                                              \
  X(COMPARE, str_gt, Py_GT)                                              \
  X(COMPARE, str_ge, Py_GE)                                              \
  /* bytes */                                                            \
  X(BINARY, bytes_mod, PyNumber_Remainder)                               \
  X(SEQ_BINARY, bytes_getitem, &PyBytes_Type, PyObject_GetItem)          \
  X(SEQ_BINARY, bytes_contains, &PyBytes_Type, contains)                 \
  X(SEQ_BINARY, bytes_add, &PyBytes_Type, PySequence_Concat)             \
  X(SEQ_BINARY, bytes_mul, &PyBytes_Type, repeat)                        \
  X(COMPARE, bytes_lt, Py_LT)                                            \
  X(COMPARE, bytes_le, Py_LE)                                            \
  X(COMPARE, bytes_eq, Py_EQ)                                            \
  X(COMPARE, bytes_ne, Py_NE)                                            \
  X(COMPARE, bytes_gt, Py_GT)                                            \
  X(COMPARE, bytes_ge, Py_GE)

#define IR_DEFINE(kind, name, ...) IR_##kind(name, __VA_ARGS__)
IR_CONSTANT_OPS(IR_DEFINE)
#undef IR_DEFINE

#define IR_ARITY_BINARY 2
#define IR_ARITY_COMPARE 2
#define IR_ARITY_SLOT_BINARY 2
#define IR_ARITY_SEQ_BINARY 2
#define IR_ARITY_SLOT_UNARY 1
#define IR_ARITY_SLOT_BOOL 1
#define IR_ARITY_TYPE_UNARY 1

} // namespace

void init_constant_ops(py::module& m) {
#define IR_REGISTER(kind, name, ...) def_cop(m, #name, name, IR_ARITY_##kind);
  IR_CONSTANT_OPS(IR_REGISTER)
#undef IR_REGISTER
}

} // namespace torch::dynamo::ir
