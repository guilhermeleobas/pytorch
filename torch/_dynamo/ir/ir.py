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
from .builder import exception_args, plain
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
    box: bool = True,
) -> Any:
    """fn(*args, **kwargs). While tx.ir_builder records, it also adds a call node."""
    kwargs = kwargs or {}
    values = [a.a.unbox() if type(a) is Unboxed else a for a in args]
    kw = {k: a.a.unbox() if type(a) is Unboxed else a for k, a in kwargs.items()}
    try:
        if tx.ir_builder.enabled:
            # The graph has one node for fn, not its steps (the __eq__ of a dict key).
            with tx.ir_builder.recording_off():
                result = fn(*values, **kw)
        else:
            result = fn(*values, **kw)
    except Exception as e:
        if tx.ir_builder.enabled:
            tx.ir_builder.record_call(tx, fn, args, kwargs, None, None, True)
        # A dict function runs the __eq__ of its keys, which can raise.
        if (
            type(fn) is _Function
            or fn is variables.hashable.HashableTracker
            or isinstance(e, TorchDynamoException)
        ):
            raise
        raise_observed_exception(type(e), tx, args=exception_args(e))
    out = variables.VariableTracker.build(tx, result) if box else result
    if tx.ir_builder.enabled:
        return tx.ir_builder.record_call(tx, fn, args, kwargs, result, out, box)
    return out


def _unboxed(a: Any) -> Any:
    # issubclass: isinstance would realize a lazy VT.
    return unbox(a) if issubclass(type(a), variables.VariableTracker) else a


def call_native(
    tx: InstructionTranslatorBase,
    fn: Callable[..., Any],
    args: Sequence[Any],
    kwargs: dict[str, Any] | None = None,
    box: bool = True,
) -> Any:
    """call() for a function of CPython that takes only plain values: each VT in
    args and kwargs is unboxed. For one that stores a VT (the item of
    list.append), use call()."""
    kwargs = {k: _unboxed(a) for k, a in kwargs.items()} if kwargs else None
    return call(tx, fn, [_unboxed(a) for a in args], kwargs, box=box)


def track_object(tx: InstructionTranslatorBase, obj: Any) -> Any:
    """obj, a container of VTs that Dynamo made outside ir.call, with a node: a
    replay makes it again from its values. obj is a list, a dict with str keys or
    a TupleVariable. If an item has no node (the cells of a closure), neither has
    obj, and a call that takes it raises."""
    if not tx.ir_builder.enabled or not obj:
        return obj
    is_tuple = type(obj) is variables.TupleVariable
    if is_tuple:
        items = obj.items
    else:
        items = obj.values() if type(obj) is dict else obj
    if any(tx.ir_builder.lookup(item) is None for item in items):
        return obj
    if is_tuple:
        return call(tx, leaves.tuple_from_items, items)
    if type(obj) is dict:
        return call(tx, leaves.pack_kwargs, [], obj, box=False)
    return call(tx, leaves.pack_args, items, box=False)


def pending_attr(
    tx: InstructionTranslatorBase, obj: Any, name: str, kinds: Any = None
) -> Any:
    """leaves.pending_attr, with a guard for each of its three results."""
    result = call(tx, leaves.pending_attr, [tx, obj, name, kinds], box=False)
    if result is not None:
        tx.ir_builder.guard_identity(result, leaves.DELETED)
    return result


def opaque(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Make each call of fn one ir.call. The graph does not see the steps of
    fn: a replay runs fn again, so its loops and ifs need no nodes. fn has a
    positional parameter tx: fn(tx, ...) or a slot, fn(self, tx, ...)."""
    tx_at = fn.__code__.co_varnames[: fn.__code__.co_argcount].index("tx")

    # call() turns recording off too, but a replay runs body with no call().
    @functools.wraps(fn)
    def body(*args: Any, **kwargs: Any) -> Any:
        with args[tx_at].ir_builder.recording_off():
            return fn(*args, **kwargs)

    @functools.wraps(fn)
    def run(*args: Any, **kwargs: Any) -> Any:
        return call(args[tx_at], body, list(args), kwargs)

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
    return tx.ir_builder.register_const(variables.ConstantVariable.create(value))


def source_of(tx: InstructionTranslatorBase, vt: Any) -> Any:
    """vt.source: None for an object the trace made, which has its own graph."""
    return call(tx, leaves.source_of, [vt], box=False)


def make_source(tx: InstructionTranslatorBase, kind: Any, base: Any, *args: Any) -> Any:
    """kind(base, *args), such as AttrSource(base, name). base comes from
    source_of, make_source or another ir.call: a source names one object, so a
    graph cannot hold it."""
    return call(tx, leaves.make_source, [kind, base, *args], box=False)
