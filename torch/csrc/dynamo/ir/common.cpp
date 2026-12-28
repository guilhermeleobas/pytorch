#include <torch/csrc/dynamo/ir/common.h>

namespace torch::dynamo::ir {

PyObject* guard_failure = nullptr;
PyObject* late_guard_failure = nullptr;

void init_exceptions(py::module& m) {
  guard_failure = PyErr_NewExceptionWithDoc(
      "torch._C._dynamo.ir.GuardFailure",
      "A guard does not hold at run time: the graph does not apply.",
      PyExc_Exception,
      nullptr);
  if (guard_failure == nullptr) {
    throw py::error_already_set();
  }
  m.attr("GuardFailure") = py::handle(guard_failure);
  late_guard_failure = PyErr_NewExceptionWithDoc(
      "torch._C._dynamo.ir.LateGuardFailure",
      "The graph does not apply, and it may have written something.",
      nullptr,
      nullptr);
  if (late_guard_failure == nullptr) {
    throw py::error_already_set();
  }
  m.attr("LateGuardFailure") = py::handle(late_guard_failure);
}

} // namespace torch::dynamo::ir
