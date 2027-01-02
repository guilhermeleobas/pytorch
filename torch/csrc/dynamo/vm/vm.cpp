// The Dynamo bytecode micro VM. Each opcode has definitions made of micro-ops:
// guards, which only read, then effects, which never bail. The guards of an
// instruction all run before anything is written, so when none of its
// definitions applies, step() in symbolic_convert.py runs the instruction as if
// the VM did not exist. prologue() mirrors what step() does before a handler.
#include <torch/csrc/dynamo/vm/vm.h>

#include <array>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace torch::dynamo {
namespace {

// (name, kind, signature). Signature letters: d destination register,
// r register, n number or "arg", a attribute name, c classes, f instruction
// flag, N the word "argval", b True/False. Guards must precede effects here.
#define VM_MICRO_OPS(_)             \
  _(PEEK, 'G', "dn")                \
  _(STACK, 'G', "dn")               \
  _(ARGVAL, 'G', "d")               \
  _(CELL, 'G', "dN")                \
  _(BUILTIN, 'G', "dN")             \
  _(GUARD_TRUTHY, 'G', "r")         \
  _(TOP_N, 'G', "dn")               \
  _(LOCAL, 'G', "dN")               \
  _(REALIZED, 'G', "dr")            \
  _(GUARD_TYPE, 'G', "rc")          \
  _(GUARD_INST, 'G', "f")           \
  _(GUARD_NONE, 'G', "r")           \
  _(GUARD_NOT_NONE, 'G', "r")       \
  _(GUARD_LEN, 'G', "rn")           \
  _(FIELD, 'G', "dra")              \
  _(ITEM, 'G', "drr")               \
  _(INT_BINARY, 'G', "drr")         \
  _(COMPARE, 'G', "drr")            \
  _(IS, 'G', "drr")                 \
  _(TRUTH, 'G', "dr")               \
  _(DICT_GET, 'G', "drr")           \
  _(HASH_KEY, 'G', "dr")            \
  _(DICT_CONTAINS, 'G', "drr")      \
  _(NOT_IF_ARG, 'G', "dr")          \
  _(INSTANCE_ATTR, 'G', "dr")       \
  _(GUARD_NO_ATTR_WRITES, 'G', "r") \
  _(GUARD_MUTABLE, 'G', "r")        \
  _(CONSTANT, 'E', "d")             \
  _(NEW_NULL, 'E', "d")             \
  _(BUILD_ATTR, 'E', "drr")         \
  _(BUILD, 'E', "drr")              \
  _(BUILTIN_SOURCE, 'E', "dN")      \
  _(RECORD_READ, 'E', "ra")         \
  _(CONST, 'E', "dr")               \
  _(NEW_TUPLE, 'E', "dr")           \
  _(NEW_LIST, 'E', "dr")            \
  _(MUTATE, 'E', "r")               \
  _(GUARD_CONTAINS, 'E', "rrr")     \
  _(LIST_SET, 'E', "rrr")           \
  _(POP, 'E', "n")                  \
  _(PUSH, 'E', "r")                 \
  _(PUSH_REVERSED, 'E', "r")        \
  _(PUSH_NULL_IF, 'E', "f")         \
  _(SWAP_TOP, 'E', "n")             \
  _(STORE_LOCAL, 'E', "Nr")         \
  _(JUMP, 'E', "")                  \
  _(JUMP_IF, 'E', "rb")

enum Op : uint8_t {
#define VM_ENUM(name, kind, sig) name,
  VM_MICRO_OPS(VM_ENUM)
#undef VM_ENUM
};

struct OpInfo {
  const char* name;
  char kind;
  const char* sig;
};

constexpr OpInfo kOps[] = {
#define VM_INFO(name, kind, sig) {#name, kind, sig},
    VM_MICRO_OPS(VM_INFO)
#undef VM_INFO
};

// Facts of an instruction, computed once. The names are for GUARD_INST.
enum Flag : uint8_t {
  PLAIN_NAME = 1,
  HAS_ARG = 2,
  NO_ARGVAL = 4,
  NONZERO_ARG = 8,
  BOOL_NEXT = 16,
  NOT_ASSERT = 32,
  NO_ARG = 64,
  ODD_ARG = 128,
};
constexpr const char* kFlags[] = {
    "plain_name",
    "has_arg",
    "no_argval",
    "nonzero_arg",
    "bool_next",
    "not_assert",
    "no_arg",
    "odd_arg"};

constexpr int kNumRegisters = 8;

struct MicroOp {
  uint8_t op, dst, a, b, c;
  int n; // -1: inst.arg
  PyObject* lit; // attribute name, tuple of classes or bool
};

struct Definition {
  size_t n_guard = 0;
  std::vector<MicroOp> ops;
};

struct Globals {
  std::array<std::vector<Definition>, 256> defs;
  // Opcodes whose Python handler is under break_graph_if_unsupported: it makes
  // a speculation entry, and so does the VM, to keep the log identical.
  std::array<bool, 256> speculates{};
  // Opcodes with a GUARD_INST on the next instruction.
  std::array<bool, 256> reads_next{};
  PyTypeObject* lazy_type = nullptr;
  PyObject *base_with_source_location, *base_set_name_hint, *constant_create,
      *none_vt, *null_vt, *cell_type, *global_source,
      *dict_getitem_source, *true_vt, *false_vt, *tuple_vt, *list_vt, *mutation_new,
      *hashable_tracker, *attr_source, *vt_build, *speculation_entry,
      *try_get_tracing_context, *get_error_on_graph_break, *reconstruction_off,
      *scope_id, *lazy_constant_types;
  std::array<uint64_t, 256> taken{};
  std::array<uint64_t, 256> given_back{};
};
Globals g;

#define VM_STRINGS(_)                      \
  _(_cache)                                \
  _(_constants_cache)                      \
  _(_current_scope_id)                     \
  _(_failed)                               \
  _(_load_const)                           \
  _(_object_has_getattribute)              \
  _(_record_traced_source)                 \
  _(_source_location_of)                   \
  _(arg)                                   \
  _(argval)                                \
  _(block_stack)                           \
  _(co_filename)                           \
  _(co_name)                               \
  _(current_instruction)                   \
  _(current_speculation)                   \
  _(enabled)                               \
  _(entries)                               \
  _(error_on_graph_break)                  \
  _(exn_tab_entry)                         \
  _(f_builtins)                            \
  _(f_code)                                \
  _(f_globals)                             \
  _(filename)                              \
  _(generator_reconstruction_mode)         \
  _(index)                                 \
  _(install_dict_contains_guard)           \
  _(instruction_pointer)                   \
  _(instructions)                          \
  _(ir_builder)                            \
  _(is_non_empty_graph)                    \
  _(jump)                                  \
  _(lineno)                                \
  _(loc_in_frame)                          \
  _(loc_in_frame_positions)                \
  _(mutation)                              \
  _(mutation_type)                         \
  _(name_of_builtins_dict_key_in_fglobals) \
  _(opcode)                                \
  _(opname)                                \
  _(output)                                \
  _(positions)                             \
  _(reconstruction_inputs)                 \
  _(set_name_hint)                         \
  _(should_compile_partial_graph)          \
  _(side_effects)                          \
  _(source_location)                       \
  _(speculation_log)                       \
  _(stack)                                 \
  _(starts_line)                           \
  _(store_attr_mutations)                  \
  _(symbolic_cellvars)                     \
  _(symbolic_globals)                      \
  _(symbolic_locals)                       \
  _(value)                                 \
  _(value_type)                            \
  _(variable_tracker_cache)                \
  _(vt)                                    \
  _(with_source_location)

#define VM_DECLARE(name) PyObject* s_##name = nullptr;
VM_STRINGS(VM_DECLARE)
#undef VM_DECLARE

// An owned reference.
struct Ref {
  PyObject* p = nullptr;
  Ref() = default;
  explicit Ref(PyObject* obj) : p(obj) {}
  Ref(const Ref&) = delete;
  Ref& operator=(const Ref&) = delete;
  ~Ref() {
    Py_XDECREF(p);
  }
  void set(PyObject* obj) {
    Py_XSETREF(p, obj);
  }
  PyObject* release() {
    PyObject* out = p;
    p = nullptr;
    return out;
  }
  explicit operator bool() const {
    return p != nullptr;
  }
};

PyObject* getattr(PyObject* obj, PyObject* name) {
  return PyObject_GetAttr(obj, name);
}

struct VmInst {
  bool ready = false;
  bool has_exn_entry = false;
  uint8_t flags = 0;
  int opcode = 0;
  int arg = -1;
  int cmp = -1;
  long starts_line = 0; // 0: none
  PyObject* argval = nullptr; // owned
  PyObject* positions = nullptr; // owned
  PyObject* loc = nullptr; // owned (filename, starts_line, co_name)
  PyObject* source_location = nullptr; // owned, tx._source_location_of(inst)
};

// The decoded instructions of one list, shared by the VMs of every frame that
// runs it during a compile. Held by a capsule in TracingContext.vm_cache.
struct Decoded {
  Decoded(PyObject* list, PyObject* file, PyObject* name)
      : instructions(Py_NewRef(list)),
        filename(Py_NewRef(file)),
        co_name(Py_NewRef(name)),
        insts(PyList_GET_SIZE(list)) {}
  Decoded(const Decoded&) = delete;
  Decoded& operator=(const Decoded&) = delete;
  ~Decoded() {
    for (VmInst& vi : insts) {
      Py_XDECREF(vi.argval);
      Py_XDECREF(vi.positions);
      Py_XDECREF(vi.loc);
      Py_XDECREF(vi.source_location);
    }
    Py_DECREF(instructions);
    Py_DECREF(filename);
    Py_DECREF(co_name);
  }
  PyObject *instructions, *filename, *co_name;
  std::vector<VmInst> insts;
};
constexpr const char* kDecoded = "torch._C._dynamo.vm.Decoded";

struct Vm {
  PyObject_HEAD
  PyObject* instructions;
  PyObject* filename;
  PyObject* co_name;
  PyObject* speculation_log;
  PyObject* block_stack;
  PyObject* capsule; // owns decoded
  Decoded* decoded;
  bool non_empty; // tx.is_non_empty_graph() gave True once
};

// The tx state of one run().
struct Frame {
  PyObject* tx = nullptr; // borrowed
  Ref stack, locals, tc;
  Py_ssize_t ip = 0;
  long lineno = 0;
  int partial = -1; // tx.should_compile_partial_graph(), -1: not asked yet
  bool eogb_done = false;
  bool jumped = false;
  PyObject* reg[kNumRegisters] = {};

  ~Frame() {
    clear();
  }
  void clear() {
    for (auto& r : reg) {
      Py_CLEAR(r);
    }
  }
  void set(uint8_t dst, PyObject* owned) {
    Py_XSETREF(reg[dst], owned);
  }
};

bool read_ssize(PyObject* obj, PyObject* name, Py_ssize_t* out) {
  Ref v(getattr(obj, name));
  if (!v) {
    return false;
  }
  *out = PyLong_AsSsize_t(v.p);
  return !(*out == -1 && PyErr_Occurred());
}

// None reads as `none`.
bool read_long(PyObject* obj, PyObject* name, long none, long* out) {
  Ref v(getattr(obj, name));
  if (!v) {
    return false;
  }
  if (v.p == Py_None) {
    *out = none;
    return true;
  }
  *out = PyLong_AsLong(v.p);
  return !(*out == -1 && PyErr_Occurred());
}

int attr_is_true(PyObject* obj, PyObject* name) {
  Ref v(getattr(obj, name));
  return v ? PyObject_IsTrue(v.p) : -1;
}

int method_is_true(PyObject* obj, PyObject* name) {
  Ref v(PyObject_CallMethodNoArgs(obj, name));
  return v ? PyObject_IsTrue(v.p) : -1;
}

bool set_ssize(PyObject* obj, PyObject* name, Py_ssize_t value) {
  Ref v(PyLong_FromSsize_t(value));
  return v && PyObject_SetAttr(obj, name, v.p) == 0;
}

// Whether the class of val has `base` as its method `name`.
bool uses_base(PyObject* val, PyObject* name, PyObject* base) {
  // VT classes are module level and never freed.
  static std::unordered_map<PyTypeObject*, std::array<int8_t, 2>> memo;
  auto& slot = memo[Py_TYPE(val)][base == g.base_set_name_hint];
  if (slot == 0) {
    Ref fn(getattr(reinterpret_cast<PyObject*>(Py_TYPE(val)), name));
    if (!fn) {
      PyErr_Clear();
    }
    slot = fn.p == base ? 1 : -1;
  }
  return slot == 1;
}

bool decode(Vm* self, VmInst& vi, Py_ssize_t ip) {
  PyObject* inst = PyList_GET_ITEM(self->instructions, ip);
  long opcode = 0, arg = 0;
  if (!read_long(inst, s_opcode, 0, &opcode)) {
    return false;
  }
  vi.opcode = opcode >= 0 && opcode < 256 ? static_cast<int>(opcode) : 0;
  if (g.defs[vi.opcode].empty()) {
    vi.ready = true;
    return true;
  }
  if (!read_long(inst, s_arg, -1, &arg) ||
      !read_long(inst, s_starts_line, 0, &vi.starts_line)) {
    return false;
  }
  vi.arg = static_cast<int>(arg);
  Py_XSETREF(vi.argval, getattr(inst, s_argval));
  Py_XSETREF(vi.positions, getattr(inst, s_positions));
  Ref exn(getattr(inst, s_exn_tab_entry));
  if (!vi.argval || !vi.positions || !exn) {
    return false;
  }
  vi.has_exn_entry = exn.p != Py_None;
  if (vi.starts_line) {
    Py_XSETREF(
        vi.loc,
        Py_BuildValue("OlO", self->filename, vi.starts_line, self->co_name));
    if (!vi.loc) {
      return false;
    }
  }

  vi.flags = 0;
  if (vi.argval == Py_None) {
    vi.flags |= NO_ARGVAL;
  }
  vi.flags |= vi.arg >= 0 ? HAS_ARG : NO_ARG;
  if (vi.arg >= 0 && vi.arg % 2) {
    vi.flags |= ODD_ARG;
  }
  if (vi.arg > 0) {
    vi.flags |= NONZERO_ARG;
  }
  vi.cmp = -1;
  if (PyUnicode_CheckExact(vi.argval)) {
    const char* s = PyUnicode_AsUTF8(vi.argval);
    if (!s) {
      return false;
    }
    if (!(s[0] == '_' && s[1] == '_')) {
      vi.flags |= PLAIN_NAME;
    }
    constexpr const char* kCompare[] = {"<", "<=", "==", "!=", ">", ">="};
    constexpr int kCompareOp[] = {Py_LT, Py_LE, Py_EQ, Py_NE, Py_GT, Py_GE};
    for (int i = 0; i < 6; i++) {
      if (PyUnicode_CompareWithASCIIString(vi.argval, kCompare[i]) == 0) {
        vi.cmp = kCompareOp[i];
      }
    }
  }
  if (g.reads_next[vi.opcode] && ip + 1 < PyList_GET_SIZE(self->instructions)) {
    Ref next(getattr(PyList_GET_ITEM(self->instructions, ip + 1), s_opname));
    if (!next) {
      return false;
    }
    for (const char* name :
         {"POP_JUMP_IF_TRUE", "POP_JUMP_IF_FALSE", "UNARY_NOT"}) {
      if (PyUnicode_CompareWithASCIIString(next.p, name) == 0) {
        vi.flags |= BOOL_NEXT;
      }
    }
    if (PyUnicode_CompareWithASCIIString(next.p, "LOAD_ASSERTION_ERROR") != 0) {
      vi.flags |= NOT_ASSERT;
    }
  }
  vi.ready = true;
  return true;
}

// 1: the VM applies, 0: it does not, -1: error.
int sync_state(Vm* self, Frame& f) {
  if (PyList_GET_SIZE(self->block_stack) != 0) {
    return 0;
  }
  f.stack.set(getattr(f.tx, s_stack));
  f.locals.set(getattr(f.tx, s_symbolic_locals));
  if (!f.stack || !f.locals || !read_long(f.tx, s_lineno, 0, &f.lineno)) {
    return -1;
  }
  if (!PyList_CheckExact(f.stack.p) || !PyDict_CheckExact(f.locals.p)) {
    return 0;
  }
  Ref ir_builder(getattr(f.tx, s_ir_builder));
  if (!ir_builder) {
    return -1;
  }
  int recording = attr_is_true(ir_builder.p, s_enabled);
  if (recording != 0) {
    return recording < 0 ? -1 : 0;
  }
  f.tc.set(PyObject_CallNoArgs(g.try_get_tracing_context));
  if (!f.tc) {
    return -1;
  }
  if (f.tc.p == Py_None) {
    return 0;
  }
  Ref inputs(getattr(self->speculation_log, s_reconstruction_inputs));
  if (!inputs) {
    return -1;
  }
  return inputs.p == Py_None ? 1 : 0;
}

// The checkpoint of step() (current: it becomes tx.current_speculation) and of
// break_graph_if_unsupported. 1: done, 0: the entry is not one to pass (failed
// or diverged), nothing was consumed and Python redoes the instruction, -1:
// error.
int checkpoint(Vm* self, Frame& f, PyObject* inst, long line, bool current) {
  PyObject* log = self->speculation_log;
  Ref entries(getattr(log, s_entries));
  Py_ssize_t index = 0;
  if (!entries || !read_ssize(log, s_index, &index)) {
    return -1;
  }
  Ref entry;
  if (PyList_GET_SIZE(entries.p) == index) {
    entry.set(PyObject_CallFunction(
        g.speculation_entry, "OlnO", self->filename, line, f.ip, inst));
    if (!entry || PyList_Append(entries.p, entry.p) < 0) {
      return -1;
    }
  } else {
    entry.set(Py_XNewRef(PyList_GetItem(entries.p, index)));
    if (!entry) {
      return -1;
    }
    Py_ssize_t entry_ip = 0;
    long entry_line = 0;
    if (!read_ssize(entry.p, s_instruction_pointer, &entry_ip) ||
        !read_long(entry.p, s_lineno, 0, &entry_line)) {
      return -1;
    }
    Ref filename(getattr(entry.p, s_filename));
    if (!filename) {
      return -1;
    }
    int same = PyObject_RichCompareBool(filename.p, self->filename, Py_EQ);
    int failed = attr_is_true(entry.p, s__failed);
    if (same < 0 || failed < 0) {
      return -1;
    }
    if (!same || failed || entry_ip != f.ip || entry_line != line) {
      return 0;
    }
  }
  if (!set_ssize(log, s_index, index + 1) ||
      (current && PyObject_SetAttr(f.tx, s_current_speculation, entry.p) < 0)) {
    return -1;
  }
  return 1;
}

// What step() does before it runs a handler. Same return values as checkpoint.
int prologue(Vm* self, VmInst& vi, Frame& f) {
  PyObject* inst = PyList_GET_ITEM(self->instructions, f.ip);
  if (!f.eogb_done) {
    Ref v(PyObject_CallNoArgs(g.get_error_on_graph_break));
    if (!v || PyObject_SetAttr(f.tx, s_error_on_graph_break, v.p) < 0) {
      return -1;
    }
    f.eogb_done = true;
  }
  if (PyObject_SetAttr(f.tx, s_current_instruction, inst) < 0) {
    return -1;
  }
  long line =
      vi.starts_line && vi.starts_line != f.lineno ? vi.starts_line : f.lineno;
  bool step_checkpoint = false;
  if (PyList_GET_SIZE(f.stack.p) == 0) {
    if (f.partial < 0) {
      f.partial = method_is_true(f.tx, s_should_compile_partial_graph);
      if (f.partial < 0) {
        return -1;
      }
    }
    if (f.partial && !self->non_empty) {
      int non_empty = method_is_true(f.tx, s_is_non_empty_graph);
      if (non_empty < 0) {
        return -1;
      }
      self->non_empty = non_empty;
    }
    step_checkpoint = f.partial && self->non_empty;
  }
  // An instruction with an empty stack and a handler checkpoint has no
  // definition that passes, so one instruction never makes two entries.
  if (step_checkpoint || g.speculates[vi.opcode]) {
    int ok = checkpoint(self, f, inst, line, step_checkpoint);
    if (ok <= 0) {
      return ok;
    }
  }
  if (!set_ssize(f.tx, s_instruction_pointer, f.ip + 1)) {
    return -1;
  }
  if (line != f.lineno) { // tx.starts_line(line)
    if (PyObject_SetAttr(f.tx, s_lineno, PyTuple_GET_ITEM(vi.loc, 1)) < 0 ||
        PyObject_SetAttr(f.tc.p, s_loc_in_frame, vi.loc) < 0) {
      return -1;
    }
    f.lineno = line;
  }
  return PyObject_SetAttr(f.tc.p, s_loc_in_frame_positions, vi.positions) < 0
      ? -1
      : 1;
}

// The vt of a realized lazy VT, else nullptr. Never runs __getattr__, which
// would realize.
PyObject* realized_vt(PyObject* lazy) {
  Ref cache(PyObject_GenericGetAttr(lazy, s__cache));
  if (!cache) {
    PyErr_Clear();
    return nullptr;
  }
  PyObject* vt = getattr(cache.p, s_vt);
  if (!vt) {
    PyErr_Clear();
  } else if (vt == Py_None) {
    Py_CLEAR(vt);
  }
  return vt;
}

// A guard that ran Python failed: bail, unless it was not an Exception.
int bail_on_error() {
  if (!PyErr_ExceptionMatches(PyExc_Exception)) {
    return -1;
  }
  PyErr_Clear();
  return 0;
}

int int_index(PyObject* seq, PyObject* key, Py_ssize_t* out) {
  Py_ssize_t size = PySequence_Fast_GET_SIZE(seq);
  Py_ssize_t i = PyLong_AsSsize_t(key);
  if (i == -1 && PyErr_Occurred()) {
    PyErr_Clear();
    return 0;
  }
  if (i < 0) {
    i += size;
  }
  *out = i;
  return i >= 0 && i < size;
}

// obj is an exact UserDefinedObjectVariable and the attribute is an entry of
// the instance dict that no class attribute shadows.
int instance_attr(PyObject* obj, PyObject* name, PyObject** out) {
  Ref has_getattribute(getattr(obj, s__object_has_getattribute));
  Ref value_type(getattr(obj, s_value_type));
  Ref value(getattr(obj, s_value));
  if (!has_getattribute || !value_type || !value) {
    return bail_on_error();
  }
  if (has_getattribute.p != Py_False || !PyType_Check(value_type.p)) {
    return 0;
  }
  auto* type = reinterpret_cast<PyTypeObject*>(value_type.p);
  static PyObject* s_dict = PyUnicode_InternFromString("__dict__");
  PyObject* dict_descr = _PyType_Lookup(type, s_dict);
  if (_PyType_Lookup(type, name) != nullptr ||
      (dict_descr && !Py_IS_TYPE(dict_descr, &PyGetSetDescr_Type))) {
    return 0;
  }
  Ref dict(PyObject_GenericGetDict(value.p, nullptr));
  if (!dict) {
    return bail_on_error();
  }
  if (!PyDict_CheckExact(dict.p)) {
    return 0;
  }
  PyObject* item = PyDict_GetItemWithError(dict.p, name);
  if (!item) {
    return PyErr_Occurred() ? bail_on_error() : 0;
  }
  *out = Py_NewRef(item);
  return 1;
}

// side_effects.mutation(obj) cannot raise Unsupported.
int mutable_outside_hops(PyObject* tx, PyObject* obj) {
  Ref mutation_type(getattr(obj, s_mutation_type));
  Ref output(getattr(tx, s_output));
  if (!mutation_type || !output) {
    return bail_on_error();
  }
  Ref mode(getattr(output.p, s_generator_reconstruction_mode));
  if (!mode) {
    return bail_on_error();
  }
  if (mutation_type.p == Py_None || mode.p != g.reconstruction_off) {
    return 0;
  }
  Ref scope(getattr(g.scope_id, s_value));
  if (!scope) {
    PyErr_Clear(); // no value yet in this thread: the top scope
    return 1;
  }
  return PyLong_AsLong(scope.p) == 1;
}

// The value of the builtin that `name` means in tx, if it is callable: what
// load_builtin_from_argval of a global reads. Anything else stays in Python.
int builtin(PyObject* tx, PyObject* name, PyObject** out) {
  Ref globals(getattr(tx, s_f_globals));
  Ref symbolic(getattr(tx, s_symbolic_globals));
  Ref builtins(getattr(tx, s_f_builtins));
  if (!globals || !symbolic || !builtins) {
    return -1;
  }
  if (!PyDict_CheckExact(globals.p) || !PyDict_CheckExact(symbolic.p) ||
      !PyDict_CheckExact(builtins.p)) {
    return 0;
  }
  for (PyObject* shadow : {globals.p, symbolic.p}) {
    int found = PyDict_Contains(shadow, name);
    if (found != 0) {
      return found < 0 ? -1 : 0;
    }
  }
  PyObject* value = PyDict_GetItemWithError(builtins.p, name);
  if (!value) {
    return PyErr_Occurred() ? -1 : 0;
  }
  if (!PyCallable_Check(value)) {
    return 0;
  }
  *out = Py_NewRef(value);
  return 1;
}

// 1: every guard passes, 0: one does not, -1: error.
int run_guards(const Definition& def, const VmInst& vi, Frame& f) {
  for (size_t k = 0; k < def.n_guard; k++) {
    const MicroOp& op = def.ops[k];
    const int n = op.n < 0 ? vi.arg : op.n;
    switch (op.op) {
      case PEEK: {
        Py_ssize_t size = PyList_GET_SIZE(f.stack.p);
        if (n < 0 || n >= size) {
          return 0;
        }
        f.set(op.dst, Py_NewRef(PyList_GET_ITEM(f.stack.p, size - 1 - n)));
        break;
      }
      case STACK: {
        Py_ssize_t size = PyList_GET_SIZE(f.stack.p);
        if (n < 1 || n > size) {
          return 0;
        }
        f.set(op.dst, Py_NewRef(PyList_GET_ITEM(f.stack.p, size - n)));
        break;
      }
      case CELL: { // tx._cellvar(argval)
        PyObject* cell = PyDict_GetItemWithError(f.locals.p, vi.argval);
        if (cell &&
            PyType_IsSubtype(
                Py_TYPE(cell),
                reinterpret_cast<PyTypeObject*>(g.cell_type))) {
          f.set(op.dst, Py_NewRef(cell));
          break;
        }
        if (PyErr_Occurred()) {
          return -1;
        }
        Ref cells(getattr(f.tx, s_symbolic_cellvars));
        if (!cells) {
          return -1;
        }
        if (!PyDict_CheckExact(cells.p)) {
          return 0;
        }
        cell = PyDict_GetItemWithError(cells.p, vi.argval);
        if (!cell) {
          return PyErr_Occurred() ? -1 : 0;
        }
        f.set(op.dst, Py_NewRef(cell));
        break;
      }
      case BUILTIN: {
        PyObject* value = nullptr;
        int ok = builtin(f.tx, vi.argval, &value);
        if (ok <= 0) {
          return ok;
        }
        f.set(op.dst, value);
        break;
      }
      case GUARD_TRUTHY: {
        int truth = PyObject_IsTrue(f.reg[op.a]);
        if (truth <= 0) {
          return truth < 0 ? bail_on_error() : 0;
        }
        break;
      }
      case ARGVAL:
        f.set(op.dst, Py_NewRef(vi.argval));
        break;
      case TOP_N: {
        Py_ssize_t size = PyList_GET_SIZE(f.stack.p);
        if (n < 0 || n > size) {
          return 0;
        }
        PyObject* items = PyList_GetSlice(f.stack.p, size - n, size);
        if (!items) {
          return -1;
        }
        f.set(op.dst, items);
        break;
      }
      case LOCAL: {
        PyObject* x = PyDict_GetItemWithError(f.locals.p, vi.argval);
        if (!x) {
          return PyErr_Occurred() ? -1 : 0;
        }
        PyObject* vt = PyType_IsSubtype(Py_TYPE(x), g.lazy_type)
            ? realized_vt(x)
            : nullptr;
        f.set(op.dst, vt ? vt : Py_NewRef(x));
        break;
      }
      case REALIZED: {
        PyObject* x = f.reg[op.a];
        if (!PyType_IsSubtype(Py_TYPE(x), g.lazy_type)) {
          f.set(op.dst, Py_NewRef(x));
          break;
        }
        if (Py_TYPE(x) != g.lazy_type) {
          return 0; // LazyConstantVariable stays in Python
        }
        PyObject* vt = realized_vt(x);
        if (!vt) {
          return 0;
        }
        f.set(op.dst, vt);
        break;
      }
      case GUARD_TYPE: {
        auto* t = reinterpret_cast<PyObject*>(Py_TYPE(f.reg[op.a]));
        bool hit = false;
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(op.lit); i++) {
          hit |= PyTuple_GET_ITEM(op.lit, i) == t;
        }
        if (!hit) {
          return 0;
        }
        break;
      }
      case GUARD_INST:
        if (!(vi.flags & n)) {
          return 0;
        }
        break;
      case GUARD_NONE:
        if (f.reg[op.a] != Py_None) {
          return 0;
        }
        break;
      case GUARD_NOT_NONE:
        if (f.reg[op.a] == Py_None) {
          return 0;
        }
        break;
      case GUARD_LEN: {
        PyObject* x = f.reg[op.a];
        if (!(PyList_CheckExact(x) || PyTuple_CheckExact(x)) ||
            PySequence_Fast_GET_SIZE(x) != n) {
          return 0;
        }
        break;
      }
      case FIELD: {
        PyObject* x = f.reg[op.a];
        if (Py_TYPE(x)->tp_getattro != PyObject_GenericGetAttr) {
          return 0;
        }
        PyObject* v = getattr(x, op.lit);
        if (!v) {
          return bail_on_error();
        }
        f.set(op.dst, v);
        break;
      }
      case ITEM: {
        PyObject *seq = f.reg[op.a], *key = f.reg[op.b];
        Py_ssize_t i = 0;
        if (!(PyList_CheckExact(seq) || PyTuple_CheckExact(seq)) ||
            !PyLong_CheckExact(key) || !int_index(seq, key, &i)) {
          return 0;
        }
        f.set(op.dst, Py_NewRef(PySequence_Fast_GET_ITEM(seq, i)));
        break;
      }
      case INT_BINARY: {
        PyObject *x = f.reg[op.a], *y = f.reg[op.b];
        if (!PyLong_CheckExact(x) || !PyLong_CheckExact(y)) {
          return 0;
        }
        const PyNumberMethods* nb = PyLong_Type.tp_as_number;
        binaryfunc slot = vi.arg == 0 ? nb->nb_add
            : vi.arg == 10            ? nb->nb_subtract
            : vi.arg == 5             ? nb->nb_multiply
                                      : nullptr;
        if (!slot) {
          return 0;
        }
        PyObject* z = slot(x, y);
        if (!z) {
          return bail_on_error();
        }
        f.set(op.dst, z);
        break;
      }
      case COMPARE: {
        PyObject *x = f.reg[op.a], *y = f.reg[op.b];
        if (!(PyLong_CheckExact(x) || PyUnicode_CheckExact(x)) ||
            !Py_IS_TYPE(y, Py_TYPE(x)) || vi.cmp < 0) {
          return 0;
        }
        PyObject* z = Py_TYPE(x)->tp_richcompare(x, y, vi.cmp);
        if (!z) {
          return bail_on_error();
        }
        f.set(op.dst, z);
        break;
      }
      case IS: {
        bool same = f.reg[op.a] == f.reg[op.b];
        f.set(op.dst, PyBool_FromLong(vi.arg == 1 ? !same : same));
        break;
      }
      case TRUTH: {
        PyObject* x = f.reg[op.a];
        if (!(PyBool_Check(x) || PyLong_CheckExact(x) || x == Py_None)) {
          return 0;
        }
        f.set(op.dst, PyBool_FromLong(PyObject_IsTrue(x)));
        break;
      }
      case DICT_GET: {
        PyObject* items = f.reg[op.a];
        if (!PyDict_CheckExact(items)) {
          return 0;
        }
        Ref key(PyObject_CallOneArg(g.hashable_tracker, f.reg[op.b]));
        if (!key) {
          return bail_on_error();
        }
        PyObject* item = PyDict_GetItemWithError(items, key.p);
        if (!item) {
          return PyErr_Occurred() ? bail_on_error() : 0;
        }
        f.set(op.dst, Py_NewRef(item));
        break;
      }
      case HASH_KEY: {
        PyObject* key = PyObject_CallOneArg(g.hashable_tracker, f.reg[op.a]);
        if (!key) {
          return bail_on_error();
        }
        f.set(op.dst, key);
        break;
      }
      case DICT_CONTAINS: {
        if (!PyDict_CheckExact(f.reg[op.a])) {
          return 0;
        }
        int found = PyDict_Contains(f.reg[op.a], f.reg[op.b]);
        if (found < 0) {
          return bail_on_error();
        }
        f.set(op.dst, PyBool_FromLong(found));
        break;
      }
      case NOT_IF_ARG: {
        bool x = f.reg[op.a] == Py_True;
        f.set(op.dst, PyBool_FromLong(vi.arg == 1 ? !x : x));
        break;
      }
      case INSTANCE_ATTR: {
        PyObject* out = nullptr;
        int ok = instance_attr(f.reg[op.a], vi.argval, &out);
        if (ok <= 0) {
          return ok;
        }
        f.set(op.dst, out);
        break;
      }
      case GUARD_NO_ATTR_WRITES: {
        Ref output(getattr(f.tx, s_output));
        Ref side_effects(output ? getattr(output.p, s_side_effects) : nullptr);
        Ref writes(
            side_effects ? getattr(side_effects.p, s_store_attr_mutations)
                         : nullptr);
        if (!writes) {
          return bail_on_error();
        }
        int found = PySequence_Contains(writes.p, f.reg[op.a]);
        if (found != 0) {
          return found < 0 ? bail_on_error() : 0;
        }
        break;
      }
      case GUARD_MUTABLE: {
        int ok = mutable_outside_hops(f.tx, f.reg[op.a]);
        if (ok <= 0) {
          return ok;
        }
        break;
      }
      default:
        PyErr_SetString(PyExc_SystemError, "Dynamo VM: effect used as a guard");
        return -1;
    }
  }
  return 1;
}

// tx.push: a VT with no source_location gets the one of the instruction.
bool push(Vm* self, VmInst& vi, Frame& f, PyObject* val) {
  Ref loc(getattr(val, s_source_location));
  if (!loc) {
    return false;
  }
  if (loc.p == Py_None) {
    if (!vi.source_location) { // the object the Python cache returns
      vi.source_location = PyObject_CallMethodOneArg(
          f.tx,
          s__source_location_of,
          PyList_GET_ITEM(self->instructions, f.ip));
      if (!vi.source_location) {
        return false;
      }
    }
    if (vi.source_location != Py_None) {
      if (uses_base(val, s_with_source_location, g.base_with_source_location)) {
        if (PyObject_SetAttr(val, s_source_location, vi.source_location) < 0) {
          return false;
        }
      } else {
        Ref out(PyObject_CallMethodOneArg(
            val, s_with_source_location, vi.source_location));
        return out && PyList_Append(f.stack.p, out.p) == 0;
      }
    }
  }
  return PyList_Append(f.stack.p, val) == 0;
}

// VariableTracker.build(tx, value, source). The hit of
// LazyVariableTracker.create in the cache of sources is taken here.
PyObject* build_sourced(PyObject* tx, PyObject* value, PyObject* source) {
  int constant = PySequence_Contains(
      g.lazy_constant_types, reinterpret_cast<PyObject*>(Py_TYPE(value)));
  if (constant < 0) {
    return nullptr;
  }
  if (!constant) {
    Ref output(getattr(tx, s_output));
    Ref cache(output ? getattr(output.p, s_variable_tracker_cache) : nullptr);
    if (!cache) {
      return nullptr;
    }
    PyObject* hit = PyDict_GetItemWithError(cache.p, source);
    if (hit || PyErr_Occurred()) {
      return Py_XNewRef(hit);
    }
  }
  PyObject* args[] = {tx, value, source};
  return PyObject_Vectorcall(g.vt_build, args, 3, nullptr);
}

bool run_effect(Vm* self, const MicroOp& op, VmInst& vi, Frame& f) {
  const int n = op.n < 0 ? vi.arg : op.n;
  switch (op.op) {
    case CONSTANT: {
      Ref cache(getattr(f.tx, s__constants_cache));
      if (!cache) {
        return false;
      }
      PyObject* vt = PyList_GetItem(cache.p, vi.arg);
      if (!vt) {
        return false;
      }
      if (vt != Py_None) {
        f.set(op.dst, Py_NewRef(vt));
        return true;
      }
      PyObject* loaded = PyObject_CallMethodOneArg(
          f.tx, s__load_const, PyList_GET_ITEM(self->instructions, f.ip));
      if (!loaded) {
        return false;
      }
      f.set(op.dst, loaded);
      return true;
    }
    case NEW_NULL: {
      PyObject* vt = PyObject_CallNoArgs(g.null_vt);
      if (!vt) {
        return false;
      }
      f.set(op.dst, vt);
      return true;
    }
    case BUILD_ATTR: {
      PyObject* args[] = {f.reg[op.b], vi.argval};
      Ref source(PyObject_Vectorcall(g.attr_source, args, 2, nullptr));
      if (!source) {
        return false;
      }
      PyObject* vt = build_sourced(f.tx, f.reg[op.a], source.p);
      if (!vt) {
        return false;
      }
      f.set(op.dst, vt);
      return true;
    }
    case BUILD: {
      PyObject* vt = build_sourced(f.tx, f.reg[op.a], f.reg[op.b]);
      if (!vt) {
        return false;
      }
      f.set(op.dst, vt);
      return true;
    }
    case BUILTIN_SOURCE: {
      Ref output(getattr(f.tx, s_output));
      Ref key(
          output ? getattr(output.p, s_name_of_builtins_dict_key_in_fglobals)
                 : nullptr);
      if (!key) {
        return false;
      }
      Ref builtins(PyObject_CallOneArg(g.global_source, key.p));
      if (!builtins) {
        return false;
      }
      PyObject* args[] = {builtins.p, vi.argval};
      PyObject* source =
          PyObject_Vectorcall(g.dict_getitem_source, args, 2, nullptr);
      if (!source) {
        return false;
      }
      f.set(op.dst, source);
      return true;
    }
    case RECORD_READ: { // side_effects._record_traced_source(AttrSource(...))
      if (f.reg[op.a] == Py_None) {
        return true;
      }
      PyObject* args[] = {f.reg[op.a], op.lit};
      Ref source(PyObject_Vectorcall(g.attr_source, args, 2, nullptr));
      Ref output(source ? getattr(f.tx, s_output) : nullptr);
      Ref side_effects(output ? getattr(output.p, s_side_effects) : nullptr);
      if (!side_effects) {
        return false;
      }
      return static_cast<bool>(Ref(PyObject_CallMethodOneArg(
          side_effects.p, s__record_traced_source, source.p)));
    }
    case CONST: {
      PyObject* x = f.reg[op.a];
      PyObject* vt = x == Py_None ? Py_NewRef(g.none_vt)
          : x == Py_True          ? Py_NewRef(g.true_vt)
          : x == Py_False         ? Py_NewRef(g.false_vt)
                                  : PyObject_CallOneArg(g.constant_create, x);
      if (!vt) {
        return false;
      }
      f.set(op.dst, vt);
      return true;
    }
    case NEW_TUPLE: {
      PyObject* vt = PyObject_CallOneArg(g.tuple_vt, f.reg[op.a]);
      if (!vt) {
        return false;
      }
      f.set(op.dst, vt);
      return true;
    }
    case NEW_LIST: {
      Ref mutation_type(PyObject_CallNoArgs(g.mutation_new));
      if (!mutation_type) {
        return false;
      }
      static PyObject* kwnames = Py_BuildValue("(s)", "mutation_type");
      PyObject* args[] = {f.reg[op.a], mutation_type.p};
      PyObject* vt = PyObject_Vectorcall(g.list_vt, args, 1, kwnames);
      if (!vt) {
        return false;
      }
      f.set(op.dst, vt);
      return true;
    }
    case MUTATE: {
      Ref output(getattr(f.tx, s_output));
      Ref side_effects(output ? getattr(output.p, s_side_effects) : nullptr);
      if (!side_effects) {
        return false;
      }
      return static_cast<bool>(Ref(
          PyObject_CallMethodOneArg(side_effects.p, s_mutation, f.reg[op.a])));
    }
    case GUARD_CONTAINS: { // obj.install_dict_contains_guard(tx, key, ...)
      static PyObject* kwnames = Py_BuildValue("(s)", "key_present");
      PyObject* args[] = {f.reg[op.a], f.tx, f.reg[op.b], f.reg[op.c]};
      return static_cast<bool>(Ref(PyObject_VectorcallMethod(
          s_install_dict_contains_guard, args, 3, kwnames)));
    }
    case LIST_SET: {
      PyObject* items = f.reg[op.a];
      Py_ssize_t i = 0;
      if (!int_index(items, f.reg[op.b], &i)) {
        PyErr_SetString(PyExc_SystemError, "Dynamo VM: LIST_SET out of range");
        return false;
      }
      return PyList_SetItem(items, i, Py_NewRef(f.reg[op.c])) == 0;
    }
    case POP: {
      Py_ssize_t size = PyList_GET_SIZE(f.stack.p);
      return PyList_SetSlice(f.stack.p, size - n, size, nullptr) == 0;
    }
    case PUSH:
      return push(self, vi, f, f.reg[op.a]);
    case PUSH_REVERSED: {
      // A copy: nothing here writes items, but push runs Python.
      Ref items(PySequence_Tuple(f.reg[op.a]));
      if (!items) {
        return false;
      }
      for (Py_ssize_t i = PyTuple_GET_SIZE(items.p) - 1; i >= 0; i--) {
        if (!push(self, vi, f, PyTuple_GET_ITEM(items.p, i))) {
          return false;
        }
      }
      return true;
    }
    case PUSH_NULL_IF: {
      if (!(vi.flags & n)) {
        return true;
      }
      Ref null(PyObject_CallNoArgs(g.null_vt));
      return null && push(self, vi, f, null.p);
    }
    case SWAP_TOP: {
      Py_ssize_t size = PyList_GET_SIZE(f.stack.p);
      PyObject* top = PyList_GET_ITEM(f.stack.p, size - 1);
      PyList_SET_ITEM(
          f.stack.p, size - 1, PyList_GET_ITEM(f.stack.p, size - n));
      PyList_SET_ITEM(f.stack.p, size - n, top);
      return true;
    }
    case STORE_LOCAL: {
      PyObject* x = f.reg[op.a];
      if (!uses_base(x, s_set_name_hint, g.base_set_name_hint)) {
        Ref done(PyObject_CallMethodOneArg(x, s_set_name_hint, vi.argval));
        if (!done) {
          return false;
        }
      }
      return PyDict_SetItem(f.locals.p, vi.argval, x) == 0;
    }
    case JUMP_IF:
      if (f.reg[op.a] != op.lit) {
        return true;
      }
      [[fallthrough]];
    case JUMP:
      f.jumped = true;
      return static_cast<bool>(Ref(PyObject_CallMethodOneArg(
          f.tx, s_jump, PyList_GET_ITEM(self->instructions, f.ip))));
    default:
      PyErr_SetString(PyExc_SystemError, "Dynamo VM: guard used as an effect");
      return false;
  }
}

// Runs instructions from tx.instruction_pointer while a definition applies.
// True: step() goes on at tx.instruction_pointer.
PyObject* vm_run(PyObject* obj, PyObject* tx) {
  auto* self = reinterpret_cast<Vm*>(obj);
  Frame f;
  f.tx = tx;
  {
    Ref ip(getattr(tx, s_instruction_pointer));
    if (!ip) {
      return nullptr;
    }
    if (ip.p == Py_None) {
      Py_RETURN_TRUE;
    }
    f.ip = PyLong_AsSsize_t(ip.p);
  }
  for (;;) {
    if (f.ip < 0 || f.ip >= static_cast<Py_ssize_t>(self->decoded->insts.size())) {
      Py_RETURN_TRUE;
    }
    VmInst& vi = self->decoded->insts[f.ip];
    if (!vi.ready && !decode(self, vi, f.ip)) {
      return nullptr;
    }
    const auto& defs = g.defs[vi.opcode];
    if (defs.empty() || vi.has_exn_entry) {
      Py_RETURN_TRUE;
    }
    if (!f.stack) {
      int ok = sync_state(self, f);
      if (ok <= 0) {
        return ok < 0 ? nullptr : Py_NewRef(Py_True);
      }
    }
    const Definition* def = nullptr;
    for (const auto& candidate : defs) {
      int ok = run_guards(candidate, vi, f);
      if (ok < 0) {
        return nullptr;
      }
      if (ok) {
        def = &candidate;
        break;
      }
      f.clear();
    }
    int ready = def ? prologue(self, vi, f) : 0;
    if (ready < 0) {
      return nullptr;
    }
    if (ready == 0) {
      g.given_back[vi.opcode]++;
      Py_RETURN_TRUE;
    }
    for (size_t k = def->n_guard; k < def->ops.size(); k++) {
      if (!run_effect(self, def->ops[k], vi, f)) {
        return nullptr;
      }
    }
    f.clear();
    g.taken[vi.opcode]++;
    if (f.jumped) {
      f.jumped = false;
      if (!read_ssize(tx, s_instruction_pointer, &f.ip)) {
        return nullptr;
      }
    } else {
      f.ip += 1;
    }
  }
}

// Points self->decoded at the entry of cache for these instructions.
bool share_decoded(Vm* self, PyObject* cache) {
  Ref key(PyLong_FromVoidPtr(self->instructions));
  if (!key) {
    return false;
  }
  PyObject* hit = PyDict_GetItemWithError(cache, key.p);
  if (!hit && PyErr_Occurred()) {
    return false;
  }
  if (hit) {
    auto* decoded =
        static_cast<Decoded*>(PyCapsule_GetPointer(hit, kDecoded));
    if (!decoded) {
      return false;
    }
    // Equal code objects share instructions but may differ in filename.
    if (decoded->filename == self->filename &&
        decoded->co_name == self->co_name) {
      self->capsule = Py_NewRef(hit);
      self->decoded = decoded;
      return true;
    }
  }
  auto decoded = std::make_unique<Decoded>(
      self->instructions, self->filename, self->co_name);
  self->capsule =
      PyCapsule_New(decoded.get(), kDecoded, [](PyObject* capsule) {
        delete static_cast<Decoded*>(
            PyCapsule_GetPointer(capsule, kDecoded));
      });
  if (!self->capsule) {
    return false;
  }
  self->decoded = decoded.release();
  return PyDict_SetItem(cache, key.p, self->capsule) == 0;
}

PyObject* vm_new(PyTypeObject* type, PyObject* args, PyObject* /*kwargs*/) {
  PyObject *tx = nullptr, *cache = nullptr;
  if (!PyArg_ParseTuple(args, "OO!", &tx, &PyDict_Type, &cache)) {
    return nullptr;
  }
  Ref self_ref(type->tp_alloc(type, 0));
  if (!self_ref) {
    return nullptr;
  }
  auto* self = reinterpret_cast<Vm*>(self_ref.p);
  self->instructions = getattr(tx, s_instructions);
  Ref code(getattr(tx, s_f_code));
  if (!self->instructions || !code) {
    return nullptr;
  }
  self->filename = getattr(code.p, s_co_filename);
  self->co_name = getattr(code.p, s_co_name);
  self->speculation_log = getattr(tx, s_speculation_log);
  self->block_stack = getattr(tx, s_block_stack);
  if (!self->filename || !self->co_name || !self->speculation_log ||
      !self->block_stack) {
    return nullptr;
  }
  if (!PyList_CheckExact(self->instructions) ||
      !PyList_CheckExact(self->block_stack)) {
    PyErr_SetString(
        PyExc_TypeError, "Dynamo VM: instructions and block_stack are lists");
    return nullptr;
  }
  if (!share_decoded(self, cache)) {
    return nullptr;
  }
  return self_ref.release();
}

void vm_dealloc(PyObject* obj) {
  auto* self = reinterpret_cast<Vm*>(obj);
  Py_XDECREF(self->capsule);
  Py_XDECREF(self->instructions);
  Py_XDECREF(self->filename);
  Py_XDECREF(self->co_name);
  Py_XDECREF(self->speculation_log);
  Py_XDECREF(self->block_stack);
  Py_TYPE(obj)->tp_free(obj);
}

PyObject* vm_micro_ops(PyObject* /*self*/, PyObject* /*args*/) {
  constexpr auto size = static_cast<Py_ssize_t>(std::size(kOps));
  Ref out(PyList_New(size));
  if (!out) {
    return nullptr;
  }
  for (Py_ssize_t i = 0; i < size; i++) {
    PyObject* item =
        Py_BuildValue("(sCs)", kOps[i].name, kOps[i].kind, kOps[i].sig);
    if (!item) {
      return nullptr;
    }
    PyList_SET_ITEM(out.p, i, item);
  }
  return out.release();
}

PyObject* vm_flags(PyObject* /*self*/, PyObject* /*args*/) {
  Ref out(PyDict_New());
  if (!out) {
    return nullptr;
  }
  for (size_t i = 0; i < std::size(kFlags); i++) {
    Ref bit(PyLong_FromLong(1L << i));
    if (!bit || PyDict_SetItemString(out.p, kFlags[i], bit.p) < 0) {
      return nullptr;
    }
  }
  return out.release();
}

// table: {opcode: [(n_guard, [(op, dst, a, b, c, n, lit)])]}, already checked
// by torch/_dynamo/vm/lower.py. objects: the Python objects the VM holds.
PyObject* vm_load(PyObject* /*self*/, PyObject* args) {
  PyObject *table = nullptr, *objects = nullptr, *speculates = nullptr;
  if (!PyArg_ParseTuple(
          args,
          "O!O!O",
          &PyDict_Type,
          &table,
          &PyDict_Type,
          &objects,
          &speculates)) {
    return nullptr;
  }
  PyObject* lazy_type = nullptr;
  const std::pair<const char*, PyObject**> wanted[] = {
      {"lazy_type", &lazy_type},
      {"with_source_location", &g.base_with_source_location},
      {"set_name_hint", &g.base_set_name_hint},
      {"constant_create", &g.constant_create},
      {"none_vt", &g.none_vt},
      {"null_vt", &g.null_vt},
      {"cell_type", &g.cell_type},
      {"global_source", &g.global_source},
      {"dict_getitem_source", &g.dict_getitem_source},
      {"true_vt", &g.true_vt},
      {"false_vt", &g.false_vt},
      {"tuple_vt", &g.tuple_vt},
      {"list_vt", &g.list_vt},
      {"mutation_new", &g.mutation_new},
      {"hashable_tracker", &g.hashable_tracker},
      {"attr_source", &g.attr_source},
      {"vt_build", &g.vt_build},
      {"speculation_entry", &g.speculation_entry},
      {"try_get_tracing_context", &g.try_get_tracing_context},
      {"get_error_on_graph_break", &g.get_error_on_graph_break},
      {"reconstruction_off", &g.reconstruction_off},
      {"scope_id", &g.scope_id},
      {"lazy_constant_types", &g.lazy_constant_types}};
  for (const auto& [name, slot] : wanted) {
    PyObject* value = PyDict_GetItemString(objects, name);
    if (!value) {
      PyErr_Format(PyExc_KeyError, "Dynamo VM: missing object %s", name);
      return nullptr;
    }
    Py_XSETREF(*slot, Py_NewRef(value));
  }
  g.lazy_type = reinterpret_cast<PyTypeObject*>(lazy_type);

  Ref iter(PyObject_GetIter(speculates));
  if (!iter) {
    return nullptr;
  }
  while (PyObject* item = PyIter_Next(iter.p)) {
    long opcode = PyLong_AsLong(item);
    Py_DECREF(item);
    if (opcode < 0 || opcode > 255) {
      PyErr_SetString(PyExc_ValueError, "Dynamo VM: bad opcode");
      return nullptr;
    }
    g.speculates[opcode] = true;
  }

  Py_ssize_t pos = 0;
  PyObject *key = nullptr, *defs = nullptr;
  while (PyDict_Next(table, &pos, &key, &defs)) {
    long opcode = PyLong_AsLong(key);
    if (opcode < 0 || opcode > 255) {
      PyErr_SetString(PyExc_ValueError, "Dynamo VM: bad opcode");
      return nullptr;
    }
    auto& out = g.defs[opcode];
    out.clear();
    for (Py_ssize_t i = 0; i < PyList_Size(defs); i++) {
      Definition def;
      Py_ssize_t n_guard = 0;
      PyObject* ops = nullptr;
      if (!PyArg_ParseTuple(
              PyList_GET_ITEM(defs, i), "nO!", &n_guard, &PyList_Type, &ops)) {
        return nullptr;
      }
      def.n_guard = n_guard;
      for (Py_ssize_t k = 0; k < PyList_GET_SIZE(ops); k++) {
        unsigned char op = 0, dst = 0, a = 0, b = 0, c = 0;
        int n = 0;
        PyObject* lit = nullptr;
        if (!PyArg_ParseTuple(
                PyList_GET_ITEM(ops, k),
                "bbbbbiO",
                &op,
                &dst,
                &a,
                &b,
                &c,
                &n,
                &lit)) {
          return nullptr;
        }
        g.reads_next[opcode] |=
            op == GUARD_INST && (n == BOOL_NEXT || n == NOT_ASSERT);
        def.ops.push_back({op, dst, a, b, c, n, Py_NewRef(lit)});
      }
      out.push_back(std::move(def));
    }
  }
  Py_RETURN_NONE;
}

// {opcode: (taken, given_back)} since the last reset, for tests and timing.
PyObject* vm_stats(PyObject* /*self*/, PyObject* /*args*/) {
  Ref out(PyDict_New());
  if (!out) {
    return nullptr;
  }
  for (int i = 0; i < 256; i++) {
    if (!g.taken[i] && !g.given_back[i]) {
      continue;
    }
    Ref key(PyLong_FromLong(i));
    Ref value(Py_BuildValue(
        "(KK)",
        static_cast<unsigned long long>(g.taken[i]),
        static_cast<unsigned long long>(g.given_back[i])));
    if (!key || !value || PyDict_SetItem(out.p, key.p, value.p) < 0) {
      return nullptr;
    }
  }
  return out.release();
}

PyObject* vm_reset_stats(PyObject* /*self*/, PyObject* /*args*/) {
  g.taken = {};
  g.given_back = {};
  Py_RETURN_NONE;
}

PyMethodDef vm_type_methods[] = {
    {"run", vm_run, METH_O, "run(tx): execute instructions of tx."},
    {nullptr, nullptr, 0, nullptr}};

PyMethodDef vm_module_methods[] = {
    {"micro_ops", vm_micro_ops, METH_NOARGS, "(name, kind, signature) list."},
    {"flags", vm_flags, METH_NOARGS, "GUARD_INST flag names to bits."},
    {"load", vm_load, METH_VARARGS, "load(table, objects, speculates)."},
    {"stats", vm_stats, METH_NOARGS, "{opcode: (taken, given_back)}."},
    {"reset_stats", vm_reset_stats, METH_NOARGS, "Zero stats()."},
    {nullptr, nullptr, 0, nullptr}};

PyTypeObject VmType = {PyVarObject_HEAD_INIT(nullptr, 0)
};

} // namespace

PyObject* torch_c_dynamo_vm_init() {
  static struct PyModuleDef module = {
      PyModuleDef_HEAD_INIT,
      "torch._C._dynamo.vm",
      nullptr,
      -1,
      vm_module_methods};
#define VM_INTERN(name)                         \
  s_##name = PyUnicode_InternFromString(#name); \
  if (!s_##name) {                              \
    return nullptr;                             \
  }
  VM_STRINGS(VM_INTERN)
#undef VM_INTERN

  VmType.tp_name = "torch._C._dynamo.vm.Vm";
  VmType.tp_basicsize = sizeof(Vm);
  VmType.tp_flags = Py_TPFLAGS_DEFAULT;
  VmType.tp_new = vm_new;
  VmType.tp_dealloc = vm_dealloc;
  VmType.tp_methods = vm_type_methods;
  if (PyType_Ready(&VmType) < 0) {
    return nullptr;
  }
  PyObject* m = PyModule_Create(&module);
  if (!m) {
    return nullptr;
  }
#ifdef Py_GIL_DISABLED
  PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED);
#endif
  if (PyModule_AddObjectRef(m, "Vm", reinterpret_cast<PyObject*>(&VmType)) <
      0) {
    Py_DECREF(m);
    return nullptr;
  }
  return m;
}

} // namespace torch::dynamo
