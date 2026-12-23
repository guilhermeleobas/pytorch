#pragma once

#include <c10/util/ScopeExit.h>
#include <torch/csrc/dynamo/ir/common.h>

#include <algorithm>

namespace torch::dynamo::ir {

// The replay of a graph: runs its nodes in order. The slots have the inputs and
// then the value of each node. output is the slot of the result, or -1.
struct Program {
  size_t num_inputs = 0;
  size_t num_slots = 0;
  int output = -1;
  std::vector<NodePtr> nodes{};

  // The inputs are borrowed. A new reference, or nullptr with a Python error
  // set.
  PyObject* run(PyObject* tx, PyObject* const* inputs, size_t n) const {
    if (n != num_inputs) {
      PyErr_SetString(PyExc_TypeError, "Dynamo IR: wrong number of inputs");
      return nullptr;
    }
    try {
      c10::SmallVector<PyObject*, 16> slots(num_slots, nullptr);
      std::copy_n(inputs, num_inputs, slots.begin());
      auto clear = c10::make_scope_exit([&] {
        for (size_t i = num_inputs; i < num_slots; i++) {
          Py_XDECREF(slots[i]);
        }
      });
      for (const auto& node : nodes) {
        if (!node->run(slots.data(), tx)) {
          return nullptr;
        }
      }
      return Py_NewRef(output >= 0 ? slots[output] : Py_None);
    } catch (py::error_already_set& e) {
      e.restore();
    } catch (const std::exception& e) {
      PyErr_SetString(PyExc_RuntimeError, e.what());
    }
    return nullptr;
  }
};

} // namespace torch::dynamo::ir
