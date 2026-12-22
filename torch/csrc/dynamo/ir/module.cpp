// The torch._C._dynamo.ir module: the nodes of a Dynamo IR graph in C++. Python
// records the graph (torch/_dynamo/ir), lowers it to these nodes
// (RecordGraph.compile) and runs them in order (Program, recordgraph.py). A
// node reads and writes numbered value slots. An op without its own C function
// runs its Python fn (PyOp).
//
// The nodes are in common.h, instructions.cpp and the *_ops.cpp files.

#include <torch/csrc/dynamo/ir/common.h>
#include <torch/csrc/dynamo/ir/ir.h>

namespace torch::dynamo {

using namespace torch::dynamo::ir;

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
  init_strings();
  auto py_m = py::handle(m).cast<py::module>();
  init_exceptions(py_m);
  py::class_<Node, NodePtr>(py_m, "Node")
      .def(
          "run",
          [](Node& node, const py::list& slots, py::handle tx) {
            PyObject** items = PySequence_Fast_ITEMS(slots.ptr());
            PyObject* old = node.out >= 0 ? items[node.out] : nullptr;
            if (!node.run(items, tx.ptr())) {
              throw py::error_already_set();
            }
            Py_XDECREF(old);
          },
          "Runs the node on the values in slots, and puts its value in "
          "slots[out].");
  py::class_<PyOp, Node, std::shared_ptr<PyOp>>(py_m, "PyOp")
      .def(py::init<int, std::vector<int>, py::list, py::object>());
  py::class_<COp>(py_m, "COp")
      .def_readonly("name", &COp::name)
      .def_readonly("arity", &COp::arity)
      .def("__repr__", [](const COp& op) { return "<C op " + op.name + ">"; })
      .def("__call__", [](const COp& op, const py::args& args) {
        PyObject* const* argv = &PyTuple_GET_ITEM(args.ptr(), 0);
        size_t nargs = PyTuple_GET_SIZE(args.ptr());
        PyObject* r = op.fn(argv, nargs);
        if (r == nullptr) {
          throw py::error_already_set();
        }
        return py::reinterpret_steal<py::object>(r);
      });
  py::class_<CallOp, Node, std::shared_ptr<CallOp>>(py_m, "CallOp")
      .def(py::init<
           int,
           const std::vector<int>&,
           const py::list&,
           const COp&>());
  init_instructions(py_m);
  init_constant_ops(py_m);
  init_misc_ops(py_m);
  init_tuple_ops(py_m);
  init_list_ops(py_m);
  init_dict_ops(py_m);
  init_set_ops(py_m);
  return m;
}

} // namespace torch::dynamo
