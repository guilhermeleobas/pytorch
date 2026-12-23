// The torch._C._dynamo.ir module: the nodes of a Dynamo IR graph in C++. Python
// records the graph (torch/_dynamo/ir), lowers it to these nodes
// (RecordGraph.compile) and runs them in order (Program). A
// node reads and writes numbered value slots. An op without its own C function
// runs its Python fn (PyOp).
//
// The nodes are in common.h, instructions.cpp and the *_ops.cpp files.

#include <c10/util/ScopeExit.h>
#include <torch/csrc/dynamo/ir/common.h>
#include <torch/csrc/dynamo/ir/ir.h>

#include <algorithm>

namespace torch::dynamo {

using namespace torch::dynamo::ir;

namespace {

// The replay of a graph: runs its nodes in order. The slots have the inputs and
// then the value of each node. output is the slot of the result, or -1.
struct Program {
  size_t num_inputs = 0;
  size_t num_slots = 0;
  int output = -1;
  std::vector<NodePtr> nodes;

  // The inputs are borrowed. A new reference, or nullptr with a Python error
  // set.
  PyObject* run(PyObject* tx, PyObject* const* inputs) const {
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
  }
};

// program(tx, *inputs). A plain CPython method: the argument handling of a
// pybind method costs more than a small node.
PyObject* program_call(
    PyObject* self,
    PyObject* const* args,
    Py_ssize_t nargs) {
  try {
    const auto& program = *py::handle(self).cast<Program*>();
    if (static_cast<size_t>(nargs) != program.num_inputs + 1) {
      PyErr_SetString(PyExc_TypeError, "Dynamo IR: wrong number of inputs");
      return nullptr;
    }
    return program.run(args[0], args + 1);
  } catch (py::error_already_set& e) {
    e.restore();
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
  }
  return nullptr;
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
  init_strings();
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
  py::class_<PyOp, Node, std::shared_ptr<PyOp>>(py_m, "PyOp")
      .def(py::init<int, std::vector<int>, py::list, py::object>());
  py::class_<COp>(py_m, "COp")
      .def_readonly("name", &COp::name)
      .def_readonly("arity", &COp::arity)
      .def("__repr__", [](const COp& op) { return "<C op " + op.name + ">"; })
      .def("__call__", [](const COp& op, py::handle tx, const py::args& args) {
        PyObject* const* argv = &PyTuple_GET_ITEM(args.ptr(), 0);
        PyObject* r = op.fn(tx.ptr(), argv, PyTuple_GET_SIZE(args.ptr()));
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
