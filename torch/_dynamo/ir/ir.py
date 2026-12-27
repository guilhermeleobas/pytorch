"""What a slot uses of the Dynamo IR, under config.enable_method_specialization.
ir.call(tx, fn, args, kwargs) computes fn(*args, **kwargs) and, while
tx.ir_builder records, adds a call node.
fn is a function of CPython (int.__add__), or a leaf, a Python function of
Dynamo (leaves.py). It gets only args and kwargs: pass the tx if fn takes it."""

from __future__ import annotations

import types
from typing import Any, TYPE_CHECKING

from .. import variables
from ..exc import raise_observed_exception, TorchDynamoException
from . import leaves
from .builder import as_result, exception_args, plain, VALUES
from .node import Unboxed


if TYPE_CHECKING:
    from collections.abc import Callable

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
    b = tx.ir_builder
    if b.enabled:
        return b.call(tx, fn, args, kwargs, writes=fn in leaves.WRITES)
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
