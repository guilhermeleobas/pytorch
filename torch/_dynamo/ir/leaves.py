"""The leaves of ir.call that are Dynamo's own steps. A step that
CPython has is called directly (int.__add__, list.append), so it is not here."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any, TYPE_CHECKING

from torch._C._dynamo import ir as cir

from .. import variables
from ..exc import handle_observed_exception, ObservedAttributeError, Unsupported
from ..source import AttrSource


if TYPE_CHECKING:
    import types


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


def dict_from_items(tx: Any, *items: Any) -> Any:
    """{k: v, ...} for items = k, v, ..."""
    d = dict(zip(items[::2], items[1::2]))
    return variables.VariableTracker.build(tx, d)


# The steps of an attribute read on a user object.


def class_attr(tx: Any, obj: Any, name: str, value: Any) -> Any:
    """value, a plain attribute of the class of obj."""
    obj, source = obj.realize(), None
    if obj.cls_source is not None:
        source = obj.get_source_by_walking_mro(tx, name)
    elif obj.source is not None:
        source = AttrSource(obj.source, name)
    return variables.VariableTracker.build(tx, value, source)


def bind_method(tx: Any, obj: Any, name: str, fn: types.FunctionType) -> Any:
    obj = obj.realize()
    source = AttrSource(obj.source, name) if obj.source else None
    return obj._bind_method(tx, name, fn, source)


def member(tx: Any, obj: Any, name: str, descr: types.MemberDescriptorType) -> Any:
    """The value of a __slots__ member, or of the pending write to it. None if it
    is not set."""
    obj = obj.realize()
    result = tx.output.side_effects.pending_attr(
        obj, name, variables.base.AttrMutationKind.GENERIC_SETATTR
    )
    if result is None:
        source = AttrSource(obj.source, name) if obj.source else None
        descr_vt = variables.MemberDescriptorVariable.create(descr, source)
        # member_get does not use the owner, so do not build its VT.
        try:
            result = descr_vt.tp_descr_get_impl(tx, obj, None)
        except ObservedAttributeError:
            handle_observed_exception(tx)
    # type(), not isinstance: that would realize a lazy VT.
    return None if type(result) is variables.DeletedVariable else result


# The functions that write to a VT with no record_write before them.
WRITES = frozenset((record_write, dict.setdefault, MutableMapping.setdefault))
