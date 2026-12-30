"""ir.experimental: scan, a loop in a slot, as one node of the graph.

    @cache.m_cached
    def step(tx, carry, x, item):
        equal = ir.eq(tx, x, item)
        return ir.experimental.stop(tx, equal, when=equal)

    found = ir.experimental.scan(tx, step, ir.const(tx, False), self, item)

As in lax.scan, the graph has one node for any number of items, and the body has
graphs of its own. They are those of @m_cached: one for each combination of types
and path taken, since a Python tuple can mix types. When the path changes, the
body can run again from its start for that item. So it must not test (ir.is_true)
the result of user code: use when."""

from __future__ import annotations

from typing import Any, NamedTuple, TYPE_CHECKING

from . import ir
from .instruction import Scan


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ..symbolic_convert import InstructionTranslatorBase
    from ..variables import ListVariable, TupleVariable
    from ..variables.base import VariableTracker


class _Stop(NamedTuple):
    carry: VariableTracker
    when: bool


def stop(
    tx: InstructionTranslatorBase, carry: VariableTracker, when: Any = True
) -> Any:
    """What a body returns to end the loop if when, a VT or a bool, is true. carry
    is the next carry, or the last one."""
    return ir.call(tx, _Stop, [carry, ir._unboxed(when)], box=False)


def scan(
    tx: InstructionTranslatorBase,
    body: Callable[..., Any],
    carry: VariableTracker,
    xs: ListVariable | TupleVariable,
    *consts: VariableTracker,
) -> VariableTracker:
    """for x in xs: carry = body(tx, carry, x, *consts). Gives the last carry.
    body is @m_cached, and gets all that it reads as an argument. If it raises, a
    replay runs the slot again, so it must not write to an object from outside."""
    return ir.call(tx, _loop, [body, tx, carry, ir.unbox(xs), *consts], node_type=Scan)


def _loop(
    body: Callable[..., Any],
    tx: InstructionTranslatorBase,
    carry: VariableTracker,
    xs: Sequence[VariableTracker],
    *consts: VariableTracker,
) -> VariableTracker:
    # A replay can run inside another recording.
    with tx.ir_builder.recording_off():
        for x in xs:
            carry = body(tx, carry, x, *consts)
            if type(carry) is _Stop:
                carry, when = carry
                if when:
                    break
    return carry
