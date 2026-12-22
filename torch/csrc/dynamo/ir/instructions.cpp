// The instruction nodes: const, mutated, raise and the guards.

#include <torch/csrc/dynamo/ir/common.h>

namespace torch::dynamo::ir {
namespace {

struct Const : Node {
  py::object value;
  Const(int out_, py::object value_) : value(std::move(value_)) {
    out = out_;
  }
  bool run(PyObject** slots, PyObject* /*tx*/) override {
    slots[out] = Py_NewRef(value.ptr());
    return true;
  }
};

// An effect: the VT in slot x was written. Reports it to the tx's side
// effects (tx.output.side_effects.mutation(vt)).
struct Mutated : Node {
  int x;
  explicit Mutated(int x_) : x(x_) {}
  bool run(PyObject** slots, PyObject* tx) override {
    if (tx == Py_None) {
      PyErr_SetString(
          missing_nodes, "Dynamo IR: an effect node needs a tx to replay");
      return false;
    }
    PyObject* output = PyObject_GetAttr(tx, str_output);
    if (output == nullptr) {
      return false;
    }
    PyObject* side_effects = PyObject_GetAttr(output, str_side_effects);
    Py_DECREF(output);
    if (side_effects == nullptr) {
      return false;
    }
    PyObject* r =
        PyObject_CallMethodOneArg(side_effects, str_mutation, slots[x]);
    Py_DECREF(side_effects);
    Py_XDECREF(r);
    return r != nullptr;
  }
};

// The raise node: raises exc_type() (exc_type.__new__ if it takes arguments).
struct Raise : Node {
  py::object exc_type;
  explicit Raise(py::object exc_type_) : exc_type(std::move(exc_type_)) {}
  bool run(PyObject** slots, PyObject* /*tx*/) override {
    PyObject* t = exc_type.ptr();
    PyObject* exc = PyObject_CallNoArgs(t);
    if (exc == nullptr) {
      if (!PyErr_ExceptionMatches(PyExc_TypeError)) {
        return false;
      }
      PyErr_Clear();
      py::tuple empty;
      exc = ((PyTypeObject*)t)->tp_new((PyTypeObject*)t, empty.ptr(), nullptr);
      if (exc == nullptr) {
        return false;
      }
    }
    PyErr_SetObject((PyObject*)Py_TYPE(exc), exc);
    Py_DECREF(exc);
    return false;
  }
};

struct Guard : Node {
  std::vector<Operand> args;
  Guard(int out_, std::vector<int> slots, py::list literals)
      : args(operands(slots, literals)) {
    out = out_;
  }
  // 1: holds, 0: does not hold, -1: raised.
  virtual int check(PyObject** slots) = 0;
  virtual const char* name() const = 0;
  bool run(PyObject** slots, PyObject* /*tx*/) override {
    int r = check(slots);
    if (r == 0) {
      PyErr_SetString(guard_failure, name());
    }
    return r == 1;
  }
};

// type(x) is t
struct GuardType : Guard {
  using Guard::Guard;
  const char* name() const override {
    return "guard_type";
  }
  int check(PyObject** slots) override {
    return (PyObject*)Py_TYPE(args[0].get(slots)) == args[1].get(slots);
  }
};

// bool(x)
struct GuardTrue : Guard {
  using Guard::Guard;
  const char* name() const override {
    return "guard_true";
  }
  int check(PyObject** slots) override {
    return PyObject_IsTrue(args[0].get(slots));
  }
};

// not x
struct GuardFalse : Guard {
  using Guard::Guard;
  const char* name() const override {
    return "guard_false";
  }
  int check(PyObject** slots) override {
    int r = PyObject_IsTrue(args[0].get(slots));
    return r < 0 ? r : !r;
  }
};

// type(x) is type(v) and x == v. Not PyObject_RichCompareBool: its identity
// shortcut would say nan == nan.
struct GuardEq : Guard {
  using Guard::Guard;
  const char* name() const override {
    return "guard_eq";
  }
  int check(PyObject** slots) override {
    PyObject* x = args[0].get(slots);
    PyObject* v = args[1].get(slots);
    if (Py_TYPE(x) != Py_TYPE(v)) {
      return 0;
    }
    PyObject* eq = PyObject_RichCompare(x, v, Py_EQ);
    if (eq == nullptr) {
      return -1;
    }
    int r = PyObject_IsTrue(eq);
    Py_DECREF(eq);
    return r;
  }
};

// x is y
struct GuardIs : Guard {
  using Guard::Guard;
  const char* name() const override {
    return "guard_is";
  }
  int check(PyObject** slots) override {
    return args[0].get(slots) == args[1].get(slots);
  }
};

template <typename T>
void def_guard(py::module& m, const char* name) {
  py::class_<T, Guard, std::shared_ptr<T>>(m, name).def(
      py::init<int, std::vector<int>, py::list>());
}

} // namespace

void init_instructions(py::module& m) {
  py::class_<Const, Node, std::shared_ptr<Const>>(m, "Const")
      .def(py::init<int, py::object>());
  py::class_<Mutated, Node, std::shared_ptr<Mutated>>(m, "Mutated")
      .def(py::init<int>());
  py::class_<Raise, Node, std::shared_ptr<Raise>>(m, "Raise")
      .def(py::init<py::object>());
  py::class_<Guard, Node, std::shared_ptr<Guard>>(m, "Guard");
  def_guard<GuardType>(m, "GuardType");
  def_guard<GuardTrue>(m, "GuardTrue");
  def_guard<GuardFalse>(m, "GuardFalse");
  def_guard<GuardEq>(m, "GuardEq");
  def_guard<GuardIs>(m, "GuardIs");
}

} // namespace torch::dynamo::ir
