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

// The exception the guards raise, made by init_exceptions().
extern PyObject* guard_failure;
// The same, after a node that may write: the slot cannot run again.
extern PyObject* late_guard_failure;

struct Node {
  virtual ~Node() = default;
  // Writes a new reference to slots[out] (if the node has a value). Gives
  // false with a Python error set when the node raises.
  virtual bool run(PyObject** slots) = 0;
  int out = -1;
  // The slot catches an exception of this node, and the graph does not have
  // that path: the graph does not apply.
  bool in_try = false;
  // This node, or one before it, may write.
  bool written = false;
  // Where a guard that fails goes on, an index in the program, or -1.
  int on_fail = -1;
  // The program ends here: see End.
  bool ends = false;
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

// The one instruction that computes: fn(*operands). names: the last operands
// are keyword arguments with these names.
struct Call : Node {
  std::vector<Operand> args;
  py::object fn;
  py::tuple names;
  Call(
      int out_,
      const std::vector<int>& slots,
      const py::list& literals,
      py::object fn_,
      py::tuple names_)
      : args(operands(slots, literals)),
        fn(std::move(fn_)),
        names(std::move(names_)) {
    out = out_;
  }
  bool run(PyObject** slots) override {
    // The first entry is free for the callee (PY_VECTORCALL_ARGUMENTS_OFFSET).
    c10::SmallVector<PyObject*, 8> argv{nullptr};
    for (const auto& a : args) {
      argv.push_back(a.get(slots));
    }
    size_t n = args.size() - names.size();
    return set_out(
        slots,
        out,
        PyObject_Vectorcall(
            fn.ptr(),
            argv.data() + 1,
            n | PY_VECTORCALL_ARGUMENTS_OFFSET,
            names.empty() ? nullptr : names.ptr()));
  }
};

// The end of a path. The value of the program is slot out, or -1 if the node
// before it always raises.
struct End : Node {
  explicit End(int out_) {
    out = out_;
    ends = true;
  }
  bool run(PyObject** slots) override {
    return true;
  }
};

// Each file registers its nodes on the torch._C._dynamo.ir module.
void init_exceptions(py::module& m);
void init_instructions(py::module& m);
void init_cache(py::module& m);

} // namespace torch::dynamo::ir
