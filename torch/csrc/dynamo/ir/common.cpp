#include <torch/csrc/dynamo/ir/common.h>

namespace torch::dynamo::ir {

PyObject* guard_failure = nullptr;
PyObject* missing_nodes = nullptr;

void init_exceptions(py::module& m) {
  auto make = [&m](const char* name, const char* doc, PyObject* base) {
    std::string qualname = std::string("torch._C._dynamo.ir.") + name;
    PyObject* cls =
        PyErr_NewExceptionWithDoc(qualname.c_str(), doc, base, nullptr);
    if (cls == nullptr) {
      throw py::error_already_set();
    }
    m.attr(name) = py::handle(cls);
    return cls;
  };
  guard_failure = make(
      "GuardFailure",
      "A guard does not hold at run time: the graph does not apply.",
      PyExc_Exception);
  missing_nodes = make(
      "MissingNodes",
      "Raised on a path that has no nodes.",
      PyExc_AssertionError);
}

} // namespace torch::dynamo::ir
