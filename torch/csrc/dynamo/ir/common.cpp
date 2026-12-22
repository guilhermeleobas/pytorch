#include <torch/csrc/dynamo/ir/common.h>

namespace torch::dynamo::ir {

PyObject* guard_failure = nullptr;
PyObject* missing_nodes = nullptr;
PyObject* str_output = nullptr;
PyObject* str_side_effects = nullptr;
PyObject* str_mutation = nullptr;
PyObject* str_source = nullptr;
PyObject* str_is_mutable = nullptr;

void init_strings() {
  str_output = PyUnicode_InternFromString("output");
  str_side_effects = PyUnicode_InternFromString("side_effects");
  str_mutation = PyUnicode_InternFromString("mutation");
  str_source = PyUnicode_InternFromString("source");
  str_is_mutable = PyUnicode_InternFromString("is_mutable");
}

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
      "Raised on a path that has no IR ops yet.",
      PyExc_AssertionError);
}

void def_cop(py::module& m, const char* name, OpFn fn, int arity) {
  m.attr(name) = py::cast(COp{name, fn, arity});
}

} // namespace torch::dynamo::ir
