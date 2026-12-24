#pragma once
// Shared parts of the C++ nodes of a Dynamo IR graph (torch/_dynamo/ir):
// the node base classes, operands and the Python objects the nodes check.

#include <c10/util/Exception.h>
#include <c10/util/SmallVector.h>
#include <torch/csrc/python_headers.h>
#include <torch/csrc/utils/pybind.h>

#include <memory>
#include <string>
#include <vector>

namespace torch::dynamo::ir {

namespace py = pybind11;

// The exceptions the nodes raise, made by init_exceptions().
extern PyObject* guard_failure;
extern PyObject* missing_nodes;
// An op that runs user code failed: the error goes to the caller of the replay,
// because the slot would run the user code again.
extern thread_local bool user_error;
// Interned attribute names, set by init_strings().
extern PyObject* str_output;
extern PyObject* str_side_effects;
extern PyObject* str_mutation;
extern PyObject* str_source;
extern PyObject* str_is_mutable;

struct Node {
  virtual ~Node() = default;
  // Writes a new reference to slots[out] (if the node has a value). Gives
  // false with a Python error set when the node raises. tx: the tx of the
  // replay, which the effect nodes report to (None in a test).
  virtual bool run(PyObject** slots, PyObject* tx) = 0;
  int out = -1;
};

using NodePtr = std::shared_ptr<Node>;

// An operand: the value in a slot (a node), or a literal fixed at compile
// time (a guard's type or value).
struct Operand {
  int slot;
  py::object literal;
  PyObject* get(PyObject** slots) const {
    return slot >= 0 ? slots[slot] : literal.ptr();
  }
};

// Python gives the operands as two lists: the slot of each operand, -1 for a
// literal, and the literals.
inline std::vector<Operand> operands(
    const std::vector<int>& slots,
    const py::list& literals) {
  std::vector<Operand> r;
  for (size_t i = 0; i < slots.size(); i++) {
    r.push_back(
        {slots[i], slots[i] >= 0 ? py::object() : py::object(literals[i])});
  }
  return r;
}

inline bool set_out(PyObject** slots, int out, PyObject* r) {
  if (r == nullptr) {
    return false;
  }
  if (out >= 0) {
    slots[out] = r;
  } else {
    Py_DECREF(r);
  }
  return true;
}

// i as a Py_ssize_t: i is an exact int that fits in one.
inline Py_ssize_t as_ssize(PyObject* i) {
#if PY_VERSION_HEX >= 0x030C0000
  if (PyUnstable_Long_IsCompact((PyLongObject*)i)) {
    return PyUnstable_Long_CompactValue((PyLongObject*)i);
  }
#endif
  return PyLong_AsSsize_t(i);
}

// An op: fn(tx, *operands), its Python fn.
struct PyOp : Node {
  std::vector<Operand> args;
  py::object fn;
  PyOp(int out_, std::vector<int> slots, py::list literals, py::object fn_)
      : args(operands(slots, literals)), fn(std::move(fn_)) {
    out = out_;
  }
  bool run(PyObject** slots, PyObject* tx) override {
    c10::SmallVector<PyObject*, 8> argv{tx};
    for (const auto& a : args) {
      argv.push_back(a.get(slots));
    }
    return set_out(
        slots,
        out,
        PyObject_Vectorcall(fn.ptr(), argv.data(), argv.size(), nullptr));
  }
};

// The op itself, like a CPython slot function: a new reference, or nullptr
// with a Python error set. It trusts its operands: the slot code picks the op
// from the VT types, and the cache key and the ops that make the operands keep
// those types at replay. tx: the tx of the trace (None in a test).
using OpFn = PyObject* (*)(PyObject* tx, PyObject* const* args, size_t nargs);

// A C op. Python calls it (__call__) at record time; a CallOp node runs it at
// replay.
struct COp {
  std::string name;
  OpFn fn = nullptr;
  int arity = -1; // operands, without the tx. -1: any number
};

// The node of a COp.
struct CallOp : Node {
  OpFn fn;
  std::vector<Operand> args;
  CallOp(
      int out_,
      const std::vector<int>& slots,
      const py::list& literals,
      const COp& op)
      : fn(op.fn), args(operands(slots, literals)) {
    out = out_;
  }
  bool run(PyObject** slots, PyObject* tx) override {
    c10::SmallVector<PyObject*, 8> argv;
    for (const auto& a : args) {
      argv.push_back(a.get(slots));
    }
    return set_out(slots, out, fn(tx, argv.data(), argv.size()));
  }
};

// Adds the COp name to m: torch._C._dynamo.ir.<name>.
void def_cop(py::module& m, const char* name, OpFn fn, int arity);

// Each file registers its nodes on the torch._C._dynamo.ir module.
void init_strings();
void init_exceptions(py::module& m);
void init_instructions(py::module& m);
void init_constant_ops(py::module& m);
void init_misc_ops(py::module& m);
void init_tuple_ops(py::module& m);
void init_list_ops(py::module& m);
void init_dict_ops(py::module& m);
void init_set_ops(py::module& m);
void init_getattr_ops(py::module& m);
void init_cache(py::module& m);

} // namespace torch::dynamo::ir
