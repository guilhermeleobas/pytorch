// The torch._C._dynamo.ir module: the nodes of a Dynamo IR graph in C++. Python
// records the graph (torch/_dynamo/ir), lowers it to these nodes
// (RecordGraph.compile) and runs them in order (Program). A
// node reads and writes numbered value slots. The nodes are in common.h (Call)
// and instructions.cpp. They know nothing about lists, dicts or attributes: that
// is in the Python functions that the Call nodes run.

#include <torch/csrc/dynamo/ir/common.h>
#include <torch/csrc/dynamo/ir/ir.h>
#include <torch/csrc/dynamo/ir/program.h>

namespace torch::dynamo {

using namespace torch::dynamo::ir;

namespace {

// program(tx, *inputs). A plain CPython method: the argument handling of a
// pybind method costs more than a small node.
PyObject* program_call(
    PyObject* self,
    PyObject* const* args,
    Py_ssize_t nargs) {
  if (nargs == 0) {
    PyErr_SetString(PyExc_TypeError, "Dynamo IR: a program needs the tx");
    return nullptr;
  }
  const auto& program = *py::handle(self).cast<Program*>();
  return program.run(args[0], args + 1, static_cast<size_t>(nargs) - 1);
}

PyMethodDef program_call_def = {
    "__call__",
    reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(program_call)),
    METH_FASTCALL,
    "program(tx, *inputs): the result of the graph on inputs."};

} // namespace

PyObject* torch_c_dynamo_ir_init() {
  static struct PyModuleDef module = {
      PyModuleDef_HEAD_INIT, "torch._C._dynamo.ir", nullptr, -1, nullptr};
  PyObject* m = PyModule_Create(&module);
  if (m == nullptr) {
    return nullptr;
  }
#ifdef Py_GIL_DISABLED
  PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED);
#endif
  auto py_m = py::handle(m).cast<py::module>();
  init_exceptions(py_m);
  py::class_<Node, NodePtr>(py_m, "Node");
  py::class_<Program> program_cls(py_m, "Program");
  program_cls.def(py::init([](size_t num_inputs,
                              size_t num_slots,
                              int output,
                              std::vector<NodePtr> nodes) {
    return Program{num_inputs, num_slots, output, std::move(nodes)};
  }));
  program_cls.attr("__call__") = py::reinterpret_steal<py::object>(
      PyDescr_NewMethod((PyTypeObject*)program_cls.ptr(), &program_call_def));
  py::class_<Call, Node, std::shared_ptr<Call>>(py_m, "Call")
      .def(py::init<int, std::vector<int>, py::list, py::object>());
  init_instructions(py_m);
  init_cache(py_m);
  return m;
}

} // namespace torch::dynamo
