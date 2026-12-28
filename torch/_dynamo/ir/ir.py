"""What a slot uses of the Dynamo IR, under config.enable_method_specialization.
ir.call(tx, fn, args, kwargs) computes fn(*args, **kwargs) and, while
tx.ir_builder records, adds a call node.
fn is a function of CPython (int.__add__), or a leaf, a Python function of
Dynamo (leaves.py). It gets only args and kwargs: pass the tx if fn takes it."""

from __future__ import annotations

import functools
import operator
import types
from typing import Any, TYPE_CHECKING

from .. import variables
from ..exc import raise_observed_exception, TorchDynamoException
from . import leaves
from .builder import as_result, exception_args, plain, VALUES
from .node import Unboxed


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ..symbolic_convert import InstructionTranslatorBase


# ir.unbox(vt): give fn the value that vt holds, not the VT.
unbox = Unboxed
_Function = types.FunctionType


def call(
    tx: InstructionTranslatorBase,
    fn: Callable[..., Any],
    args: list[Any],
    kwargs: dict[str, Any] | None = None,
) -> Any:
    """fn(*args, **kwargs). While tx.ir_builder records, it also adds a call node."""
    kwargs = kwargs or {}
    if tx.ir_builder.enabled:
        return tx.ir_builder.call(tx, fn, args, kwargs, writes=fn in leaves.WRITES)
    # Only the call itself, with no node to make. Dynamo with the cache off runs
    # this for each step of a slot, so it is short.
    values = [a.a.unbox() if type(a) is Unboxed else a for a in args]
    if kwargs:
        kwargs = {
            k: a.a.unbox() if type(a) is Unboxed else a for k, a in kwargs.items()
        }
    if type(fn) is _Function:
        result = fn(*values, **kwargs)
        if type(result) not in VALUES:
            return result
    else:
        try:
            result = fn(*values, **kwargs)
        except TorchDynamoException:
            # A dict function runs the __eq__ of its keys, which can raise.
            raise
        except Exception as e:
            if fn is variables.hashable.HashableTracker:
                raise
            raise_observed_exception(type(e), tx, args=exception_args(e))
        if type(result) not in VALUES:
            return as_result(fn, result)
    return variables.ConstantVariable.create(result)


def _unboxed(a: Any) -> Any:
    # issubclass: isinstance would realize a lazy VT.
    return unbox(a) if issubclass(type(a), variables.VariableTracker) else a


def call_native(
    tx: InstructionTranslatorBase,
    fn: Callable[..., Any],
    args: Sequence[Any],
    kwargs: dict[str, Any] | None = None,
) -> Any:
    """call() for a function of CPython that takes only plain values: each VT in
    args and kwargs is unboxed. For one that stores a VT (the item of
    list.append), use call()."""
    kwargs = {k: _unboxed(a) for k, a in kwargs.items()} if kwargs else None
    return call(tx, fn, [_unboxed(a) for a in args], kwargs)


def opaque(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Make each call of fn one ir.call. The graph does not see the steps of
    fn: a replay runs fn again, so its loops and ifs need no nodes. fn has a
    positional parameter tx: fn(tx, ...) or a slot, fn(self, tx, ...)."""
    tx_at = fn.__code__.co_varnames[: fn.__code__.co_argcount].index("tx")

    @functools.wraps(fn)
    def run(*args: Any, **kwargs: Any) -> Any:
        return call(args[tx_at], fn, list(args), kwargs)

    return run


# a < b, a > b and a == b, as a VT. Each operand is a VT of a constant or a
# plain value (0). For an if, use ir.is_true on the result.
def lt(tx: InstructionTranslatorBase, a: Any, b: Any) -> Any:
    return call_native(tx, operator.lt, [a, b])


def gt(tx: InstructionTranslatorBase, a: Any, b: Any) -> Any:
    return call_native(tx, operator.gt, [a, b])


def eq(tx: InstructionTranslatorBase, a: Any, b: Any) -> Any:
    return call_native(tx, operator.eq, [a, b])


def ne(tx: InstructionTranslatorBase, a: Any, b: Any) -> Any:
    return call_native(tx, operator.ne, [a, b])


def is_(tx: InstructionTranslatorBase, a: Any, b: Any) -> Any:
    return call_native(tx, operator.is_, [a, b])


def is_true(tx: InstructionTranslatorBase, vt: Any) -> bool:
    """bool() of the value of vt, for an if in a slot. While tx.ir_builder
    records, it adds a guard: each way of the if has its own graph."""
    if type(vt) is Unboxed:
        vt = vt.a
    value = bool(plain(vt))
    if tx.ir_builder.enabled:
        tx.ir_builder.guard_branch(vt, value)
    return value


def is_false(tx: InstructionTranslatorBase, vt: Any) -> bool:
    """not is_true(tx, vt), with the same guard."""
    return not is_true(tx, vt)


def const(tx: InstructionTranslatorBase, value: Any) -> Any:
    """The VT of a value that the slot gives for every input (None)."""
    return tx.ir_builder.literal(variables.ConstantVariable.create(value))
