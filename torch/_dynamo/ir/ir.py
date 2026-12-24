"""The Dynamo IR ops (@op). Each op is an OpNode class (node.py) for the
Python operation it names on plain values: tuple_get(t, i) is t[i].
ir.tuple_get.fn(tx, t, i) only computes; ir.tuple_get(tx, unbox(t), unbox(i))
also records it (tx.ir_builder.call, builder.py).

A value is a Python object: a primitive, a tuple of values, or an FX proxy for
a symbolic int, float or bool (SymInt, SymFloat, SymBool). On bad input an op
raises the exception CPython raises, with CPython's message.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from torch._C._dynamo import ir as cir

from .. import variables
from .builder import plain
from .instruction import GuardEq, GuardFailure, GuardType
from .node import op, Unboxed, unsupported


if TYPE_CHECKING:
    from collections.abc import Callable

    from ..symbolic_convert import InstructionTranslatorBase
    from .builder import IRBuilder


# A slot calls these when it makes a decision on a value; each one records a
# guard node in builder.


def py_type(u: Any) -> type:
    """The Python type of u at run time: the type a proxy stands for."""
    if is_sym(u):
        return sym_example(u).node.pytype
    return type(u)


# ir.unbox(vt): give an op the storage of vt, not the VT.
unbox = Unboxed


def type_of(builder: IRBuilder, u: Any) -> type:
    """The Python type of u, recorded as guard_type."""
    t = py_type(plain(u))
    builder.guard(GuardType, u, t)
    return t


def value(builder: IRBuilder, u: Any) -> Any:
    """u's value, recorded as guard_eq: the slot uses the value itself."""
    p = plain(u)
    v = sym_concrete(p) if is_sym(p) else p
    builder.guard(GuardEq, u, v)
    return v


# The index conversions before a sequence slot (torch/csrc/dynamo/ir/misc.cpp).
pynumber_as_ssize_t = op(cir.pynumber_as_ssize_t)
wrap_index = op(cir.wrap_index)

# tuple


# The tuple ops are C functions (torch/csrc/dynamo/ir/tuple_ops.cpp): record
# time and replay run the same code.
tuple_new = op(cir.tuple_new)
tuple_len = op(cir.tuple_len)
tuple_get = op(cir.tuple_get)
tuple_slice = op(cir.tuple_slice)
tuple_concat = op(cir.tuple_concat)
tuple_repeat = op(cir.tuple_repeat)


# A list's storage is a Python list of its item VTs. The list ops are C
# functions (torch/csrc/dynamo/ir/list_ops.cpp): record time and replay run the
# same code.
list_len = op(cir.list_len)
list_get = op(cir.list_get)
list_slice = op(cir.list_slice)
list_concat = op(cir.list_concat)
list_repeat = op(cir.list_repeat)

# The list writes. Each runs after a mutated() effect node (the slot calls
# ListVariable._record_write first). list_setitem takes v as a VT.
list_setitem = op(cir.list_setitem)
list_delitem = op(cir.list_delitem)
list_setslice = op(cir.list_setslice)
list_delslice = op(cir.list_delslice)
list_extend = op(cir.list_extend)


# A slot path's checks on a boxed VT (torch/csrc/dynamo/ir/misc.cpp).
vt_no_source = op(cir.vt_no_source)
vt_mutable = op(cir.vt_mutable)

# dict: the storage is the dict of HashableTracker keys to value VTs
# (torch/csrc/dynamo/ir/dict_ops.cpp).
dict_len = op(cir.dict_len)
# A lookup: the hash of the key, the first entry with that hash, and a compare
# with its key. An entry is a (tracker, value) tuple.
const_hash = op(cir.const_hash)
dict_find = op(cir.dict_find)
entry_key = op(cir.entry_key)
entry_value = op(cir.entry_value)
const_equal = op(cir.const_equal)
guard_vt_type = op(cir.guard_vt_type)
# The dict writes. Each runs after a mutated() effect node.
dict_insert = op(cir.dict_insert)
dict_replace = op(cir.dict_replace)
dict_delete = op(cir.dict_delete)
dict_popitem = op(cir.dict_popitem)
dict_clear = op(cir.dict_clear)
reconstruct_all = op(cir.reconstruct_all)
check_side_effect = op(cir.check_side_effect)
# Whole dicts.
dict_empty = op(cir.dict_empty)
dict_copy = op(cir.dict_copy)
dict_merge = op(cir.dict_merge)
# dict == dict compares each entry.


@op
def dict_vt_new(tx: InstructionTranslatorBase, storage: Any) -> Any:
    """The VT of a new dict."""
    mutation_type = variables.base.ValueMutationNew()
    return variables.ConstDictVariable(storage, mutation_type=mutation_type)


@op
def view_new(tx: InstructionTranslatorBase, cls: Any, d: Any) -> Any:
    """The VT of a new view (cls) of the dict VT d."""
    return cls.create(d)


view_dict = op(cir.view_dict)


# set: the storage is the dict of HashableTracker elements
# (torch/csrc/dynamo/ir/set_ops.cpp).
set_len = op(cir.set_len)


# User objects: the steps of PyObject_GenericGetAttr on a UserDefinedObjectVariable
# (torch/csrc/dynamo/ir/getattr_ops.cpp). What the class has for the name is not a
# node, because the @m_cached key has the class and its version tag.
vt_realize = op(cir.vt_realize)


@op
def guard_type_version(
    tx: InstructionTranslatorBase, o: Any, cls: type, tag: int
) -> None:
    """o is a cls, and cls has not changed since the recording."""
    from .cache import type_version

    if o.python_type() is not cls or type_version(cls) != tag:
        raise GuardFailure(f"not an unchanged {cls.__name__}")


# The value: a pending write, the instance __dict__, the class or a __slots__ member.
guard_no_pending_attr = op(cir.guard_no_pending_attr)
pending_attr = op(cir.pending_attr)
guard_not_in_instance_dict = op(cir.guard_not_in_instance_dict)
instance_dict = op(cir.instance_dict)
pydict_getitem = op(cir.pydict_getitem)
pydict_contains = op(cir.pydict_contains)
guard_not_in_pydict = op(cir.guard_not_in_pydict)
guard_dict_unmodified = op(cir.guard_dict_unmodified)
pytype_lookup = op(cir.pytype_lookup)
member_get = op(cir.member_get)
# Its source.
attr_source = op(cir.attr_source, build=True)
nn_module_source = op(cir.nn_module_source, build=True)
dict_item_source = op(cir.dict_item_source, build=True)
module_stack_source = op(cir.module_stack_source, build=True)
mro_source = op(cir.mro_source, build=True)
# Its VT. lazy_constant is the path of VariableTracker.build for a constant.
vt_build = op(cir.vt_build, build=True)
lazy_constant = op(cir.lazy_constant, build=True)
method_function = op(cir.method_function, build=True)
method_new = op(cir.method_new, build=True)


def emit_build(builder: IRBuilder, value: Any, source: Any, result: Any) -> Any:
    """Record result = VariableTracker.build(tx, value, source). value is a node,
    and source is a node or None."""
    if type(result) is not variables.LazyConstantVariable:
        return builder.emit(vt_build, (value, source), {}, out=result, boxed=True)
    args = (value, source, type(result.original_value()))
    return builder.emit(lazy_constant, args, {}, out=result, boxed=True)


# int, float, complex and str: the slots of ConstantVariable (constant.py)
# record ir.<type>_<name>. They are C functions
# (torch/csrc/dynamo/ir/constant_ops.cpp). The CPython operation picks the
# result type, so int / int is a float.
int_add = op(cir.int_add)
int_sub = op(cir.int_sub)
int_mul = op(cir.int_mul)
int_floordiv = op(cir.int_floordiv)
int_mod = op(cir.int_mod)
int_divmod = op(cir.int_divmod)
int_truediv = op(cir.int_truediv)
int_and = op(cir.int_and)
int_or = op(cir.int_or)
int_xor = op(cir.int_xor)
int_lshift = op(cir.int_lshift)
int_rshift = op(cir.int_rshift)
int_lt = op(cir.int_lt)
int_le = op(cir.int_le)
int_eq = op(cir.int_eq)
int_ne = op(cir.int_ne)
int_gt = op(cir.int_gt)
int_ge = op(cir.int_ge)
int_neg = op(cir.int_neg)
int_pos = op(cir.int_pos)
int_abs = op(cir.int_abs)
int_invert = op(cir.int_invert)
int_bool = op(cir.int_bool)
int_int = op(cir.int_int)
int_index = op(cir.int_index)
int_float = op(cir.int_float)

float_add = op(cir.float_add)
float_sub = op(cir.float_sub)
float_mul = op(cir.float_mul)
float_truediv = op(cir.float_truediv)
float_floordiv = op(cir.float_floordiv)
float_mod = op(cir.float_mod)
float_divmod = op(cir.float_divmod)
float_lt = op(cir.float_lt)
float_le = op(cir.float_le)
float_eq = op(cir.float_eq)
float_ne = op(cir.float_ne)
float_gt = op(cir.float_gt)
float_ge = op(cir.float_ge)
float_neg = op(cir.float_neg)
float_pos = op(cir.float_pos)
float_abs = op(cir.float_abs)
float_bool = op(cir.float_bool)
float_int = op(cir.float_int)
float_float = op(cir.float_float)

# bool has its own nb_and, nb_or, nb_xor and nb_invert. Its other slots are int's.
bool_and = op(cir.bool_and)
bool_or = op(cir.bool_or)
bool_xor = op(cir.bool_xor)
bool_invert = op(cir.bool_invert)

complex_add = op(cir.complex_add)
complex_sub = op(cir.complex_sub)
complex_mul = op(cir.complex_mul)
complex_truediv = op(cir.complex_truediv)
# complex has no order: its __lt__ gives NotImplemented.
complex_neg = op(cir.complex_neg)
complex_pos = op(cir.complex_pos)
complex_abs = op(cir.complex_abs)
complex_bool = op(cir.complex_bool)
complex_eq = op(cir.complex_eq)
complex_ne = op(cir.complex_ne)

# s % arg
str_len = op(cir.str_len)
bytes_len = op(cir.bytes_len)

# The repr slots. The names follow constant.py: <type.__name__>_<slot>.
int_repr = op(cir.int_repr)
bool_repr = op(cir.bool_repr)
float_repr = op(cir.float_repr)
complex_repr = op(cir.complex_repr)
str_repr = op(cir.str_repr)
bytes_repr = op(cir.bytes_repr)
NoneType_repr = op(cir.NoneType_repr)
NoneType_bool = op(cir.NoneType_bool)
ellipsis_repr = op(cir.ellipsis_repr)

str_mod = op(cir.str_mod)
str_getitem = op(cir.str_getitem)
str_contains = op(cir.str_contains)
str_add = op(cir.str_add)
str_mul = op(cir.str_mul)
str_lt = op(cir.str_lt)
str_le = op(cir.str_le)
str_eq = op(cir.str_eq)
str_ne = op(cir.str_ne)
str_gt = op(cir.str_gt)
str_ge = op(cir.str_ge)

bytes_mod = op(cir.bytes_mod)
bytes_getitem = op(cir.bytes_getitem)
bytes_contains = op(cir.bytes_contains)
bytes_add = op(cir.bytes_add)
bytes_mul = op(cir.bytes_mul)
bytes_lt = op(cir.bytes_lt)
bytes_le = op(cir.bytes_le)
bytes_eq = op(cir.bytes_eq)
bytes_ne = op(cir.bytes_ne)
bytes_gt = op(cir.bytes_gt)
bytes_ge = op(cir.bytes_ge)


# symbolic. A SymInt, SymFloat or SymBool (an int, float or bool whose value
# the trace does not know, e.g. an input under dynamic=True) is its FX proxy;
# the proxy node's example_value is the torch.SymInt / SymFloat / SymBool. An
# op on it adds an FX node.


def _example(p: Any) -> Any:
    import torch.fx

    if not isinstance(p, torch.fx.Proxy):
        return None
    return p.node.meta.get("example_value")


def is_sym(u: object) -> bool:
    import torch

    return isinstance(_example(u), (torch.SymInt, torch.SymFloat, torch.SymBool))


def sym_example(u: Any) -> Any:
    return u.node.meta["example_value"]


def sym_concrete(u: Any) -> bool | int | float:
    """u's value, which adds a shape env guard: the trace is specialized to it.
    A slot that uses it records a guard node (branch, value)."""
    from torch.fx.experimental.symbolic_shapes import guard_scalar

    return guard_scalar(sym_example(u))


@op
def sym_call(tx: InstructionTranslatorBase, fn: Callable[..., Any], *args: Any) -> Any:
    """fn(*args) with a symbolic operand, as a new FX node. A primitive operand
    is a constant in the node. The int and float ops use it."""
    import torch
    from torch._dynamo.utils import set_example_value

    examples = [sym_example(a) if is_sym(a) else a for a in args]
    try:
        example = fn(*examples)
    except TypeError:
        # A dunder SymInt / SymFloat / SymBool does not have (SymBool < 1).
        unsupported(f"{fn.__name__} on {', '.join(map(repr, examples))}")
    if not isinstance(example, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        return example
    proxy = tx.output.create_proxy("call_function", fn, args, {})
    set_example_value(proxy.node, example)
    tx.output.current_tracer.track_produced_symints(example, proxy)
    return proxy
