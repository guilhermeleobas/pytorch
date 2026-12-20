"""The Dynamo IR ops (@op). Each op is an OpNode class (node.py) for the
Python operation it names on plain values: tuple_get(t, i) is t[i].
ir.tuple_get.fn(t, i) only computes; ir.tuple_get(tx, t, i) also records it
(tx.ir_builder.call, builder.py).

A value is a Python object: a primitive, a tuple of values, or an FX proxy for
a symbolic int, float or bool (SymInt, SymFloat, SymBool). On bad input an op
raises the exception CPython raises, with CPython's message.
"""

from __future__ import annotations

import operator
import sys
from typing import Any, TYPE_CHECKING

from .builder import plain
from .instruction import GuardEq, GuardFalse, GuardTrue, GuardType
from .node import op, unsupported


if TYPE_CHECKING:
    from collections.abc import Callable

    from .builder import IRBuilder


# A slot calls these when it makes a decision on a value; each one records a
# guard node in builder.


def py_type(u: Any) -> type:
    """The Python type of u at run time: the type a proxy stands for."""
    if is_sym(u):
        return sym_example(u).node.pytype
    return type(u)


def type_of(builder: IRBuilder, u: Any) -> type:
    """The Python type of u, recorded as guard_type."""
    t = py_type(plain(u))
    builder.guard(GuardType, u, t)
    return t


def guard_branch(builder: IRBuilder, x: Any) -> bool:
    """The outcome of a branch on a bool value, recorded as guard_true or
    guard_false."""
    p = plain(x)
    outcome = sym_concrete(p) if is_sym(p) else p
    builder.guard(GuardTrue if outcome else GuardFalse, x)
    return outcome


def value(builder: IRBuilder, u: Any) -> Any:
    """u's value, recorded as guard_eq: the slot uses the value itself."""
    p = plain(u)
    v = sym_concrete(p) if is_sym(p) else p
    builder.guard(GuardEq, u, v)
    return v


@op
def pynumber_as_ssize_t(x: int, err: type[Exception]) -> int:
    """PyNumber_AsSsize_t(x, err) on an index: _PyNumber_Index is the nb_index
    slot, dispatched before the op. Out of the Py_ssize_t range raises err."""
    if not -sys.maxsize - 1 <= x <= sys.maxsize:
        raise err("cannot fit 'int' into an index-sized integer")
    # A C ssize_t, so a bool or an int subclass comes back as a plain int.
    return int(x)

# tuple


@op
def wrap_index(i: int, n: int) -> int:
    """i + n if i is negative, else i: the index PySequence_GetItem,
    PySequence_SetItem and PySequence_DelItem give to the slot."""
    if is_sym(i) or is_sym(n):
        unsupported("wrap_index on a symbolic int")
    return i + n if i < 0 else i


@op
def tuple_new(*items: Any) -> tuple[Any, ...]:
    return items


@op
def tuple_len(t: tuple[Any, ...]) -> int:
    return len(t)


@op
def tuple_get(t: tuple[Any, ...], i: int) -> Any:
    """t[i], like tupleitem: no negative index, IndexError if out of range."""
    if not 0 <= i < len(t):
        raise IndexError("tuple index out of range")
    return t[i]


@op
def tuple_slice(t: tuple[Any, ...], s: slice) -> tuple[Any, ...]:
    """t[s]. t[:] is t, like CPython."""
    return t[s]


@op
def tuple_concat(a: tuple[Any, ...], b: tuple[Any, ...]) -> tuple[Any, ...]:
    return a + b


@op
def tuple_repeat(t: tuple[Any, ...], n: int) -> tuple[Any, ...]:
    return t * n


# int, float, complex and str: the binary slots of ConstantVariable
# (constant.py) record ir.<type>_<name>. The Python operation picks the result
# type, so int / int is a float, like CPython.


def _binop(name: str, py: Callable[[Any, Any], Any]) -> type:
    def run(a: Any, b: Any) -> Any:
        if is_sym(a) or is_sym(b):
            return sym_call.fn(py, a, b)
        return py(a, b)

    return op(run, name=name)


def _unaryop(name: str, py: Callable[[Any], Any]) -> type:
    def run(a: Any) -> Any:
        if is_sym(a):
            return sym_call.fn(py, a)
        return py(a)

    return op(run, name=name)


int_add = _binop("int_add", int.__add__)
int_sub = _binop("int_sub", operator.sub)
int_mul = _binop("int_mul", operator.mul)
int_floordiv = _binop("int_floordiv", operator.floordiv)
int_mod = _binop("int_mod", operator.mod)
int_divmod = _binop("int_divmod", divmod)
int_truediv = _binop("int_truediv", operator.truediv)
int_and = _binop("int_and", operator.and_)
int_or = _binop("int_or", operator.or_)
int_xor = _binop("int_xor", operator.xor)
int_lshift = _binop("int_lshift", operator.lshift)
int_rshift = _binop("int_rshift", operator.rshift)
int_lt = _binop("int_lt", operator.lt)
int_le = _binop("int_le", operator.le)
int_eq = _binop("int_eq", operator.eq)
int_ne = _binop("int_ne", operator.ne)
int_gt = _binop("int_gt", operator.gt)
int_ge = _binop("int_ge", operator.ge)
int_neg = _unaryop("int_neg", int.__neg__)
int_pos = _unaryop("int_pos", int.__pos__)
int_abs = _unaryop("int_abs", int.__abs__)
int_invert = _unaryop("int_invert", int.__invert__)
int_bool = _unaryop("int_bool", int.__bool__)
int_int = _unaryop("int_int", int.__int__)
int_index = _unaryop("int_index", int.__index__)
int_float = _unaryop("int_float", int.__float__)

float_add = _binop("float_add", operator.add)
float_sub = _binop("float_sub", operator.sub)
float_mul = _binop("float_mul", operator.mul)
float_truediv = _binop("float_truediv", operator.truediv)
float_floordiv = _binop("float_floordiv", operator.floordiv)
float_mod = _binop("float_mod", operator.mod)
float_divmod = _binop("float_divmod", divmod)
float_lt = _binop("float_lt", operator.lt)
float_le = _binop("float_le", operator.le)
float_eq = _binop("float_eq", operator.eq)
float_ne = _binop("float_ne", operator.ne)
float_gt = _binop("float_gt", operator.gt)
float_ge = _binop("float_ge", operator.ge)
float_neg = _unaryop("float_neg", float.__neg__)
float_pos = _unaryop("float_pos", float.__pos__)
float_abs = _unaryop("float_abs", float.__abs__)
float_bool = _unaryop("float_bool", float.__bool__)
float_int = _unaryop("float_int", float.__int__)
float_float = _unaryop("float_float", float.__float__)

# bool has its own nb_and, nb_or, nb_xor and nb_invert. Its other slots are int's.
bool_and = _binop("bool_and", operator.and_)
bool_or = _binop("bool_or", operator.or_)
bool_xor = _binop("bool_xor", operator.xor)
bool_invert = _unaryop("bool_invert", bool.__invert__)

complex_add = _binop("complex_add", operator.add)
complex_sub = _binop("complex_sub", operator.sub)
complex_mul = _binop("complex_mul", operator.mul)
complex_truediv = _binop("complex_truediv", operator.truediv)
# complex has no order: its __lt__ gives NotImplemented.
complex_eq = _binop("complex_eq", operator.eq)
complex_ne = _binop("complex_ne", operator.ne)

# s % arg
str_mod = _binop("str_mod", operator.mod)
str_lt = _binop("str_lt", operator.lt)
str_le = _binop("str_le", operator.le)
str_eq = _binop("str_eq", operator.eq)
str_ne = _binop("str_ne", operator.ne)
str_gt = _binop("str_gt", operator.gt)
str_ge = _binop("str_ge", operator.ge)

bytes_lt = _binop("bytes_lt", operator.lt)
bytes_le = _binop("bytes_le", operator.le)
bytes_eq = _binop("bytes_eq", operator.eq)
bytes_ne = _binop("bytes_ne", operator.ne)
bytes_gt = _binop("bytes_gt", operator.gt)
bytes_ge = _binop("bytes_ge", operator.ge)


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
def sym_call(fn: Callable[..., Any], *args: Any) -> Any:
    """fn(*args) with a symbolic operand, as a new FX node. A primitive operand
    is a constant in the node. The int and float ops use it."""
    import torch
    from torch._dynamo.symbolic_convert import InstructionTranslator
    from torch._dynamo.utils import set_example_value

    examples = [sym_example(a) if is_sym(a) else a for a in args]
    try:
        example = fn(*examples)
    except TypeError:
        # A dunder SymInt / SymFloat / SymBool does not have (SymBool < 1).
        unsupported(f"{fn.__name__} on {', '.join(map(repr, examples))}")
    if not isinstance(example, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        return example
    tx = InstructionTranslator.current_tx()
    proxy = tx.output.create_proxy("call_function", fn, args, {})
    set_example_value(proxy.node, example)
    tx.output.current_tracer.track_produced_symints(example, proxy)
    return proxy
