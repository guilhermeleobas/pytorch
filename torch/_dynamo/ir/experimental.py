"""ir.experimental: loops in a slot, each as one node of the graph.

    @cache.m_cached
    def is_equal(tx, x, item):
        return ir.eq(tx, x, item)

    index = ir.experimental.find(tx, is_equal, self, item)

scan         carry = body(tx, carry, x, *consts) for each item. stop ends it.
accumulate   the same, with no stop.
find         the index of the first item for which body(tx, x, *consts) is true, or -1.
map          a tuple of body(tx, x, *consts) for each item.
while_loop   carry = body(tx, carry, *consts) until stop. It has no items.

As in lax.scan, the graph has one node for any number of items, and the body has
graphs of its own. They are those of @m_cached: one for each combination of types
and path taken, since a Python tuple can mix types. The body gets all that it reads
as an argument. When the path changes, it can run again from its start for that item,
so it must not test (ir.is_true) the result of user code: find tests it after the
body, and stop takes it as when. If a body raises, a replay runs the slot again, so it
must not write to an object from outside: it can't call next() on an iterator."""

from __future__ import annotations

import itertools
from typing import Any, NamedTuple, TYPE_CHECKING

from .. import variables
from . import ir, leaves
from .instruction import Loop


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from ..symbolic_convert import InstructionTranslatorBase
    from ..variables import ListVariable, TupleVariable
    from ..variables.base import VariableTracker

    _Body = Callable[..., Any]
    _Sequence = ListVariable | TupleVariable


class _Stop(NamedTuple):
    carry: VariableTracker
    when: bool


def stop(
    tx: InstructionTranslatorBase, carry: VariableTracker, when: Any = True
) -> Any:
    """What a body returns to end the loop if when, a VT or a bool, is true. carry
    is the next carry, or the last one."""
    return ir.call(tx, _Stop, [carry, ir._unboxed(when)], box=False)


def _record(
    tx: InstructionTranslatorBase,
    fn: Callable[..., Any],
    body: _Body,
    consts: tuple[VariableTracker, ...],
    **kwargs: Any,
) -> Any:
    return ir.call(tx, fn, [body, tx, *consts], kwargs, node_type=Loop)


def scan(
    tx: InstructionTranslatorBase,
    body: _Body,
    init: VariableTracker,
    xs: _Sequence,
    *consts: VariableTracker,
) -> VariableTracker:
    return _record(tx, _scan, body, consts, init=init, xs=ir.unbox(xs))


def accumulate(
    tx: InstructionTranslatorBase,
    body: _Body,
    init: VariableTracker,
    xs: _Sequence,
    *consts: VariableTracker,
) -> VariableTracker:
    return _record(tx, _accumulate, body, consts, init=init, xs=ir.unbox(xs))


def find(
    tx: InstructionTranslatorBase,
    body: _Body,
    xs: _Sequence,
    *consts: VariableTracker,
) -> VariableTracker:
    return _record(tx, _find, body, consts, xs=ir.unbox(xs))


def map(
    tx: InstructionTranslatorBase,
    body: _Body,
    xs: _Sequence,
    *consts: VariableTracker,
) -> TupleVariable:
    return _record(tx, _map, body, consts, xs=ir.unbox(xs))


def while_loop(
    tx: InstructionTranslatorBase,
    body: _Body,
    init: VariableTracker,
    *consts: VariableTracker,
) -> VariableTracker:
    return _record(tx, _while_loop, body, consts, init=init)


# What the nodes call. _loop is the one loop: the others give it a step.
def _loop(
    step: Callable[..., Any],
    tx: InstructionTranslatorBase,
    carry: Any,
    xs: Iterable[Any],
    *consts: Any,
) -> Any:
    # A replay can run inside another recording.
    with tx.ir_builder.recording_off():
        for x in xs:
            carry = step(tx, carry, x, *consts)
            if type(carry) is _Stop:
                carry, when = carry
                if when:
                    break
    return carry


def _scan(body: _Body, tx: Any, *consts: Any, init: Any, xs: Any) -> Any:
    return _loop(body, tx, init, xs, *consts)


def _accumulate(body: _Body, tx: Any, *consts: Any, init: Any, xs: Any) -> Any:
    return _loop(body, tx, init, xs, *consts)


def _find(body: _Body, tx: Any, *consts: Any, xs: Any) -> Any:
    def step(tx: Any, i: int, x: Any) -> Any:
        found = body(tx, x, *consts).as_python_constant()
        return _Stop(i, True) if found else i + 1  # type: ignore[arg-type]

    i = _loop(step, tx, 0, xs)
    return variables.ConstantVariable.create(i if i < len(xs) else -1)


def _map(body: _Body, tx: Any, *consts: Any, xs: Any) -> Any:
    def step(tx: Any, out: list[Any], x: Any) -> Any:
        out.append(body(tx, x, *consts))
        return out

    return leaves.tuple_from_items(*_loop(step, tx, [], xs))


def _while_loop(body: _Body, tx: Any, *consts: Any, init: Any) -> Any:
    def step(tx: Any, carry: Any, x: None) -> Any:
        return body(tx, carry, *consts)

    return _loop(step, tx, init, itertools.repeat(None))
