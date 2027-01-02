"""The leaves of ir.call that are Dynamo's own steps. A step that
CPython has is called directly (int.__add__, list.append), so it is not here."""

from __future__ import annotations

from typing import Any

from torch._C._dynamo import ir as cir

from .. import variables
from ..exc import Unsupported


def check_write(tx: Any, d: Any, key: Any, present: bool) -> None:
    """Before a call that writes to the dict d only if (key in d) is present. It
    raises if that write is not allowed here (in a HOP): after the call, a replay
    could not undo it."""
    d = d.realize()
    if not d.is_mutable():
        raise cir.GuardFailure("not mutable")
    side_effects = tx.output.side_effects
    if d in side_effects.ignore_mutation_on_these_variables:
        return
    try:
        side_effects.check_allowed_side_effect(d)
    except Unsupported:
        if (key in d.items) is present:
            raise


def record_write(tx: Any, vt: Any, removes: bool = False, when: bool = True) -> None:
    """The next calls write to vt. Harmless to run again. removes: they remove
    keys of a dict, which side effects cannot express as key updates. when: False
    if the call before this one, which can write, did not."""
    if not when:
        return
    vt = vt.realize()
    if not vt.is_mutable():
        raise cir.GuardFailure("not mutable")
    tx.output.side_effects.mutation(vt)
    if removes:
        vt.should_reconstruct_all = True


class _Deleted:
    def __repr__(self) -> str:
        return "DELETED"


# What pending_attr gives for a pending delete: each DeletedVariable is a new object.
DELETED = _Deleted()


def pending_attr(tx: Any, obj: Any, name: str, kinds: Any = None) -> Any:
    """The pending write to obj.name in side effects: its value, DELETED, or
    None if there is none of these kinds."""
    pending = tx.output.side_effects.pending_attr(obj.realize(), name, kinds)
    return DELETED if isinstance(pending, variables.DeletedVariable) else pending


def dict_from_items(tx: Any, *items: Any) -> Any:
    """{k: v, ...} for items = k, v, ..."""
    d = dict(zip(items[::2], items[1::2]))
    return variables.VariableTracker.build(tx, d)


def pack_args(*args: Any) -> list[Any]:
    """The args of a call, for ir.track_object."""
    return list(args)


def pack_kwargs(**kwargs: Any) -> dict[str, Any]:
    """The kwargs of a call, for ir.track_object."""
    return kwargs


def tuple_from_items(*items: Any) -> Any:
    """(a, b, ...) for items = a, b, ..."""
    return variables.TupleVariable(list(items))


def source_of(vt: Any) -> Any:
    """The source of the real VT if there is one, or of the lazy VT: a realize()
    can install guards. The two can differ, as a module wraps its source."""
    return vt.unwrap().source


def make_source(kind: Any, base: Any, *args: Any) -> Any:
    """kind(base, *args), for ir.make_source."""
    return kind(base, *args)
