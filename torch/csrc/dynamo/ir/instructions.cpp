// The instruction nodes: const, unbox, build and the guards.

#include <torch/csrc/dynamo/ir/common.h>

#include <structmember.h>

#include <array>

namespace torch::dynamo::ir {
namespace {

struct Const : Node {
  py::object value;
  Const(int out_, py::object value_) : value(std::move(value_)) {
    out = out_;
  }
  bool run(PyObject** slots) override {
    slots[out] = Py_NewRef(value.ptr());
    return true;
  }
};

PyObject* str_unbox = nullptr;

// UnboxField(name): the method `def unbox(self): return self.<name>`, with no
// Python call. A method descriptor, so a subclass can override it.
struct UnboxField {
  PyObject_HEAD
  vectorcallfunc vectorcall;
  PyObject* name;
};

PyObject* unbox_field_call(
    PyObject* self,
    PyObject* const* args,
    size_t nargsf,
    PyObject* kwnames) {
  if (PyVectorcall_NARGS(nargsf) != 1 ||
      (kwnames != nullptr && PyTuple_GET_SIZE(kwnames) > 0)) {
    PyErr_SetString(PyExc_TypeError, "unbox() takes no arguments");
    return nullptr;
  }
  return PyObject_GenericGetAttr(args[0], ((UnboxField*)self)->name);
}

PyObject* unbox_field_new(
    PyTypeObject* type,
    PyObject* args,
    PyObject* /*kwargs*/) {
  PyObject* name = nullptr;
  if (!PyArg_ParseTuple(args, "U", &name)) {
    return nullptr;
  }
  auto* self = (UnboxField*)type->tp_alloc(type, 0);
  if (self != nullptr) {
    self->vectorcall = unbox_field_call;
    self->name = Py_NewRef(name);
    PyUnicode_InternInPlace(&self->name);
  }
  return (PyObject*)self;
}

void unbox_field_dealloc(PyObject* self) {
  Py_CLEAR(((UnboxField*)self)->name);
  Py_TYPE(self)->tp_free(self);
}

PyObject* unbox_field_get(PyObject* self, PyObject* obj, PyObject* /*type*/) {
  return obj == nullptr ? Py_NewRef(self) : PyMethod_New(self, obj);
}

std::array<PyMemberDef, 2> unbox_field_members{
    {{"name", T_OBJECT_EX, offsetof(UnboxField, name), READONLY, nullptr},
     {nullptr}}};

PyTypeObject unbox_field_type = {PyVarObject_HEAD_INIT(nullptr, 0)
};

// x.unbox(): the storage of the VT in slot x. A plain value is its own storage.
// If the VT class has an UnboxField, the node reads the field with no call.
struct Unbox : Node {
  int x;
  py::object vt_class;
  // The type of the last value, whether it is a VT, and its UnboxField or null.
  py::object type;
  bool is_vt = false;
  py::object field;
  Unbox(int out_, int x_, const py::object& vt_class_)
      : x(x_), vt_class(vt_class_) {
    out = out_;
  }
  void set_type(PyTypeObject* t) {
    is_vt = PyType_IsSubtype(t, (PyTypeObject*)vt_class.ptr());
    field = py::object();
    if (is_vt) {
      py::object unbox = py::handle((PyObject*)t).attr(py::handle(str_unbox));
      if (Py_TYPE(unbox.ptr()) == &unbox_field_type) {
        field = std::move(unbox);
      }
    }
    type = py::reinterpret_borrow<py::object>((PyObject*)t);
  }
  bool run(PyObject** slots) override {
    PyObject* v = slots[x];
    if ((PyObject*)Py_TYPE(v) != type.ptr()) {
      set_type(Py_TYPE(v));
    }
    if (field) {
      PyObject* name = ((UnboxField*)field.ptr())->name;
      return set_out(slots, out, PyObject_GenericGetAttr(v, name));
    }
    if (!is_vt) {
      return set_out(slots, out, Py_NewRef(v));
    }
    return set_out(slots, out, PyObject_CallMethodNoArgs(v, str_unbox));
  }
};

// A new tuple or list of the operands.
struct BuildSequence : Node {
  std::vector<Operand> args;
  bool is_list;
  BuildSequence(
      int out_,
      const std::vector<int>& slots,
      const py::list& literals,
      bool is_list_)
      : args(operands(slots, literals)), is_list(is_list_) {
    out = out_;
  }
  bool run(PyObject** slots) override {
    auto n = static_cast<Py_ssize_t>(args.size());
    PyObject* r = is_list ? PyList_New(n) : PyTuple_New(n);
    if (r == nullptr) {
      return false;
    }
    for (Py_ssize_t i = 0; i < n; i++) {
      PyObject* v = Py_NewRef(args[i].get(slots));
      if (is_list) {
        PyList_SET_ITEM(r, i, v);
      } else {
        PyTuple_SET_ITEM(r, i, v);
      }
    }
    return set_out(slots, out, r);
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
  bool run(PyObject** slots) override {
    int r = check(slots);
    if (r == 0 && on_fail < 0) {
      PyErr_SetString(guard_failure, name());
    }
    return r == 1;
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

// type(x) is cls
struct GuardType : Guard {
  using Guard::Guard;
  const char* name() const override {
    return "guard_type";
  }
  int check(PyObject** slots) override {
    return (PyObject*)Py_TYPE(args[0].get(slots)) == args[1].get(slots);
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

// x is not y
struct GuardIsNot : Guard {
  using Guard::Guard;
  const char* name() const override {
    return "guard_is_not";
  }
  int check(PyObject** slots) override {
    return args[0].get(slots) != args[1].get(slots);
  }
};

template <typename T>
void def_guard(py::module& m, const char* name) {
  py::class_<T, Guard, std::shared_ptr<T>>(m, name).def(
      py::init<int, std::vector<int>, py::list>());
}

} // namespace

void init_instructions(py::module& m) {
  str_unbox = PyUnicode_InternFromString("unbox");
  unbox_field_type.tp_name = "torch._C._dynamo.ir.UnboxField";
  unbox_field_type.tp_basicsize = sizeof(UnboxField);
  unbox_field_type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL |
      Py_TPFLAGS_METHOD_DESCRIPTOR;
  unbox_field_type.tp_new = unbox_field_new;
  unbox_field_type.tp_dealloc = unbox_field_dealloc;
  unbox_field_type.tp_call = PyVectorcall_Call;
  unbox_field_type.tp_vectorcall_offset = offsetof(UnboxField, vectorcall);
  unbox_field_type.tp_descr_get = unbox_field_get;
  unbox_field_type.tp_members = unbox_field_members.data();
  if (PyType_Ready(&unbox_field_type) < 0) {
    throw py::error_already_set();
  }
  m.attr("UnboxField") = py::handle((PyObject*)&unbox_field_type);
  py::class_<Unbox, Node, std::shared_ptr<Unbox>>(m, "Unbox")
      .def(py::init<int, int, const py::object&>());
  py::class_<Const, Node, std::shared_ptr<Const>>(m, "Const")
      .def(py::init<int, py::object>());
  py::class_<BuildSequence, Node, std::shared_ptr<BuildSequence>>(
      m, "BuildSequence")
      .def(py::init<int, const std::vector<int>&, const py::list&, bool>());
  py::class_<Guard, Node, std::shared_ptr<Guard>>(m, "Guard");
  def_guard<GuardTrue>(m, "GuardTrue");
  def_guard<GuardFalse>(m, "GuardFalse");
  def_guard<GuardType>(m, "GuardType");
  def_guard<GuardIs>(m, "GuardIs");
  def_guard<GuardIsNot>(m, "GuardIsNot");
}

} // namespace torch::dynamo::ir
