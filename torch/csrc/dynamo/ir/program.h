#pragma once

#include <c10/util/ScopeExit.h>
#include <torch/csrc/dynamo/ir/common.h>

#include <algorithm>

namespace torch::dynamo::ir {

// The replay of a graph: runs its nodes in order, up to an End. A guard that
// fails can go to the nodes of another path. The slots have the inputs and then
// the value of each node.
struct Program {
  size_t num_inputs = 0;
  size_t num_slots = 0;
  std::vector<NodePtr> nodes{};

  // The inputs are borrowed. A new reference, or nullptr with a Python error
  // set: guard_failure if the graph does not apply, or late_guard_failure if a
  // node that may write has run.
  PyObject* run(PyObject* const* inputs, size_t n) const {
    if (n != num_inputs) {
      PyErr_SetString(PyExc_TypeError, "Dynamo IR: wrong number of inputs");
      return nullptr;
    }
    auto miss = [](const Node& node, const char* why) -> PyObject* {
      PyErr_SetString(node.written ? late_guard_failure : guard_failure, why);
      return nullptr;
    };
    try {
      c10::SmallVector<PyObject*, 16> slots(num_slots, nullptr);
      std::copy_n(inputs, num_inputs, slots.begin());
      auto clear = c10::make_scope_exit([&] {
        for (size_t i = num_inputs; i < num_slots; i++) {
          Py_XDECREF(slots[i]);
        }
      });
      for (size_t i = 0;;) {
        Node& node = *nodes[i];
        if (node.ends) {
          return node.out >= 0 ? Py_NewRef(slots[node.out])
                               : miss(node, "the last call did not raise");
        }
        if (node.run(slots.data())) {
          i++;
        } else if (node.on_fail >= 0 && !PyErr_Occurred()) {
          i = node.on_fail;
        } else if (node.in_try && PyErr_ExceptionMatches(PyExc_Exception)) {
          return miss(node, "the slot catches an exception");
        } else if (PyErr_ExceptionMatches(guard_failure)) {
          return miss(node, "a guard");
        } else {
          return nullptr;
        }
      }
    } catch (py::error_already_set& e) {
      e.restore();
    } catch (const std::exception& e) {
      PyErr_SetString(PyExc_RuntimeError, e.what());
    }
    return nullptr;
  }
};

} // namespace torch::dynamo::ir
