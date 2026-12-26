"""What a slot uses of the Dynamo IR, under config.enable_method_specialization.
ir.call(tx, fn, *args) computes fn(*args) and, while tx.ir_builder records, adds a
call node.
fn is a function of CPython (int.__add__), or a leaf, a Python function of
Dynamo that takes the tx first (leaves.py)."""

from __future__ import annotations

import functools
import types
from typing import Any, TYPE_CHECKING

from .. import variables
from ..exc import raise_observed_exception
from . import leaves
from .builder import as_result, plain, VALUES
from .node import Unboxed


if TYPE_CHECKING:
    from collections.abc import Callable

    from ..symbolic_convert import InstructionTranslatorBase


# ir.unbox(vt): give fn the value that vt holds, not the VT.
unbox = Unboxed
_Function = types.FunctionType


def call(tx: InstructionTranslatorBase, fn: Callable[..., Any], *args: Any) -> Any:
    """fn(*args). While tx.ir_builder records, it also adds a call node."""
    b = tx.ir_builder
    if b.enabled:
        return b.call(fn, args, writes=fn in leaves.WRITES)
    # Only the call itself, with no node to make. Dynamo with the cache off runs
    # this for each step of a slot, so it is short.
    values = [a.a.unbox() if type(a) is Unboxed else a for a in args]
    if type(fn) is _Function:
        result = fn(tx, *values)
        if type(result) not in VALUES:
            return result
    else:
        try:
            result = fn(*values)
        except Exception as e:
            raise_observed_exception(type(e), tx, args=list(e.args))
        if type(result) not in VALUES:
            return as_result(fn, result)
    return variables.ConstantVariable.create(result)


def is_true(tx: InstructionTranslatorBase, vt: Any) -> bool:
    """bool() of the value of vt, for an if in a slot. While tx.ir_builder
    records, it adds a guard: each way of the if has its own graph."""
    if type(vt) is Unboxed:
        vt = vt.a
    value = bool(plain(vt))
    if tx.ir_builder.enabled:
        tx.ir_builder.guard_branch(vt, value)
    return value


def const(tx: InstructionTranslatorBase, value: Any) -> Any:
    """The VT of a value that the slot gives for every input (None)."""
    return tx.ir_builder.literal(variables.ConstantVariable.create(value))


def expect_builtin(tx: InstructionTranslatorBase, *vts: Any) -> None:
    """The next call hashes or compares vts. If one can run user code, there is no
    recording: a replay that fails runs the call again."""
    if tx.ir_builder.enabled and not all(map(_is_builtin, vts)):
        tx.ir_builder.unsupported("a hash or a compare with user code")


def _is_builtin(vt: Any) -> bool:
    if issubclass(type(vt), variables.LazyVariableTracker):
        vt = vt.realize()
    return type(vt) in _builtin_vts()


@functools.cache
def _builtin_vts() -> frozenset[type]:
    v = variables
    containers = (v.ListVariable, v.TupleVariable, v.SizeVariable, v.SliceVariable)
    dicts = (v.ConstDictVariable, v.DictKeysVariable, v.DictValuesVariable)
    others = (v.DictItemsVariable, v.SetVariable, v.FrozensetVariable)
    constants = v.constant._CONSTANT_VT_CLASSES
    return frozenset((*containers, *dicts, *others, *constants))
