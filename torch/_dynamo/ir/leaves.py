"""The leaves of ir.call that are Dynamo's own steps. A leaf is Python: it takes
the tx and the values of its operands. A step that CPython has is called
directly (int.__add__, list.append), so it is not here."""

from __future__ import annotations

import sys
from typing import Any, TYPE_CHECKING

from torch._C._dynamo import ir as cir

from .. import variables
from ..exc import raise_observed_exception, Unsupported
from ..source import AttrSource


if TYPE_CHECKING:
    import types


def record_write(tx: Any, vt: Any, removes: bool = False) -> None:
    """The next calls write to vt. Harmless to run again. removes: they remove
    keys of a dict, which side effects cannot express as key updates."""
    vt = vt.realize()
    if not vt.is_mutable():
        raise cir.GuardFailure("not mutable")
    tx.output.side_effects.mutation(vt)
    if removes:
        vt.should_reconstruct_all = True


def list_item(tx: Any, items: list[Any], i: int) -> Any:
    """list_item: i is a Py_ssize_t, not an index from the end."""
    if not 0 <= i < len(items):
        raise_observed_exception(IndexError, tx, args=["list index out of range"])
    return items[i]


def list_ass_item(tx: Any, items: list[Any], i: int, value: Any) -> Any:
    """list_ass_item: a value of None deletes the item."""
    if not 0 <= i < len(items):
        msg = "list assignment index out of range"
        raise_observed_exception(IndexError, tx, args=[msg])
    if value is None:
        del items[i]
    else:
        items[i] = value
    return variables.ConstantVariable.create(None)


def tuple_item(tx: Any, items: tuple[Any, ...], i: int) -> Any:
    if not 0 <= i < len(items):
        raise_observed_exception(IndexError, tx, args=["tuple index out of range"])
    return items[i]


def index_slice(tx: Any, s: Any) -> slice:
    return s.as_index_slice(tx)


def long_as_ssize_t(tx: Any, value: Any, item: Any, err: type[Exception] | None) -> int:
    """PyLong_AsSsize_t(value), the step of PyNumber_AsSsize_t(item) after
    _PyNumber_Index."""
    value = value.realize()
    # A symbolic int must be specialized to a concrete ssize_t (with guard) to
    # be usable as a C index.
    if isinstance(value, variables.SymNodeVariable):
        val = value.evaluate_expr(tx.output)
    else:
        val = value.as_python_constant()

    if not isinstance(val, int):
        raise AssertionError("_pynumber_index did not return an int-like value")

    # The C value: no user __int__ or comparison runs on an int subclass.
    val = int.__index__(val)
    if -sys.maxsize - 1 <= val <= sys.maxsize:
        return val
    if err is None:
        return sys.maxsize if val > 0 else -sys.maxsize - 1
    msg = f"cannot fit '{item.python_type_name()}' into an index-sized integer"
    raise_observed_exception(err, tx, args=[msg])


# The steps of a dict. d is the dict VT, items its storage, and key a
# HashableTracker.


def dict_key(tx: Any, d: Any, key: Any, site: str, reword: bool = True) -> Any:
    """Hash key. site: the code, for the guard on a NaN key. reword: an
    unhashable key gets the dict's own message, which an OrderedDict has not."""
    dicts = variables.dicts
    if key.source is None:
        site = None  # no guard
    else:
        d_name = d.source.name if d.source else "dict"
        site = site.format(d=d_name, key=key.source.name)
    if reword:
        return d._lookup_key(tx, key, site_orig=site)
    dicts._guard_nan_key(key, site_orig=site)
    return dicts.HashableTracker(key)


def dict_lookup(tx: Any, items: Any, key: Any) -> Any:
    """The value of key, or None."""
    value = items.get(key)
    # type(), not isinstance: that would realize a lazy VT.
    return None if type(value) is variables.DeletedVariable else value


def dict_has(tx: Any, items: Any, key: Any) -> bool:
    return dict_lookup(tx, items, key) is not None


def guard_key(tx: Any, d: Any, key: Any, present: bool) -> None:
    d.realize().install_dict_contains_guard(tx, key, key_present=present)


def guard_keys(tx: Any, d: Any) -> None:
    d.realize().install_dict_keys_match_guard()


def guard_order(tx: Any, d: Any) -> None:
    # Not the override of an OrderedDict.
    variables.ConstDictVariable.install_dict_order_guard(d.realize(), tx)


def dict_ass_item(tx: Any, items: Any, key: Any, key_vt: Any, value: Any) -> Any:
    """A value of None deletes the item."""
    if value is not None:
        items[key] = value
        return variables.ConstantVariable.create(None)
    if isinstance(items, variables.dicts.SideEffectsProxyDict) and key not in items:
        raise_observed_exception(KeyError, tx, args=[key_vt])
    try:
        del items[key]
    except KeyError:
        raise_observed_exception(KeyError, tx, args=[key_vt])
    return variables.ConstantVariable.create(None)


# These two look up and write in one step: the __eq__ of a key runs once, and no
# guard can fail after the write.


def dict_pop_item(tx: Any, d: Any, key: Any, key_vt: Any, default: Any) -> Any:
    d = d.realize()
    side_effects = tx.output.side_effects
    # A __dict__ deletion marker is already absent; do not record another
    # attribute mutation (which may be forbidden inside a HOP).
    is_proxy = isinstance(d.items, variables.dicts.SideEffectsProxyDict)
    if is_proxy:
        value = d.items.get(key)
    else:
        try:
            # Authorize before the single lookup removes a tracked entry.
            if d not in side_effects.ignore_mutation_on_these_variables:
                side_effects.check_allowed_side_effect(d)
        except Unsupported:
            # A missing key is a read, even when mutation is forbidden.
            value = d.items.get(key)
            if value is not None:
                raise
        else:
            value = d.items.pop(key, None)
    if value is None or type(value) is variables.DeletedVariable:
        # missing item, return the default value. Install no DICT_CONTAINS guard.
        guard_key(tx, d, key, False)
        if default is None:
            raise_observed_exception(KeyError, tx, args=[key_vt])
        return default
    side_effects.mutation(d)
    d.should_reconstruct_all = True
    if is_proxy:
        del d.items[key]
    return value


def dict_setdefault_item(tx: Any, d: Any, key: Any, x: Any) -> Any:
    # dict_setdefault looks the key up and inserts into the slot it found
    # with a single probe, so the key's __eq__ runs once per collision.
    # Checked first, as in dict_pop, so a present key stays a read.
    d = d.realize()
    side_effects = tx.output.side_effects
    side_effects.check_allowed_side_effect(d)
    size = len(d.items)
    value = d.items.setdefault(key, x)
    if len(d.items) != size:
        side_effects.mutation(d)
        return x
    if type(value) is variables.DeletedVariable:
        side_effects.mutation(d)
        d.items[key] = x
        return x
    return value


def dict_popitem(tx: Any, items: Any) -> Any:
    k, v = items.popitem()
    return variables.TupleVariable([k.vt, v])


def dict_clear(tx: Any, items: Any) -> Any:
    items.clear()
    return variables.ConstantVariable.create(None)


def dict_merge(tx: Any, items: Any, other: Any) -> Any:
    items.update(other)
    return variables.ConstantVariable.create(None)


def dict_copy(tx: Any, d: Any) -> Any:
    d = d.realize()
    return d._new_dict(d.items.copy())


def dict_from_items(tx: Any, *items: Any) -> Any:
    """{k: v, ...} for items = k, v, ..."""
    d = dict(zip(items[::2], items[1::2]))
    return variables.VariableTracker.build(tx, d)


def dict_view(tx: Any, d: Any, cls: type) -> Any:
    return cls.create(d.realize())


def view_dict(tx: Any, view: Any) -> Any:
    return view.realize().dv_dict


def view_len(tx: Any, view: Any) -> int:
    return len(view.realize().view_items)


# The steps of an attribute read on a user object.


def guard_type_version(tx: Any, obj: Any, cls: type, tag: int) -> None:
    """obj is a cls, and cls has not changed since the recording."""
    if obj.python_type() is not cls or cir.type_version(cls) != tag:
        raise cir.GuardFailure(f"not an unchanged {cls.__name__}")


def instance_attr(tx: Any, obj: Any, name: str) -> Any:
    """The value of name in the __dict__ of obj, with the pending writes to it."""
    obj = obj.realize()
    kind, side_effects = variables.base.AttrMutationKind, tx.output.side_effects
    result = side_effects.pending_attr(
        obj, name, (kind.INSTANCE_DICT, kind.GENERIC_SETATTR)
    )
    if result is not None:
        # type(), not isinstance: that would realize a lazy VT.
        return None if type(result) is variables.DeletedVariable else result

    if side_effects.has_pending_mutation_of_attr(obj, "__dict__", kind.GENERIC_SETATTR):
        dict_vt = obj.get_dict_vt(tx)
        return dict_vt.getitem(name) if dict_vt.contains(name) else None

    instance_dict = obj._live_instance_dict()
    if instance_dict is None or name not in instance_dict:
        return None
    source = AttrSource(obj.source, name) if obj.source else None
    source = obj.maybe_wrap_nn_module_source_for_instance(tx, name, source)
    return variables.VariableTracker.build(tx, instance_dict[name], source)


def python_type(tx: Any, vt: Any) -> type:
    return vt.python_type()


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
    """The value of a __slots__ member, or of the pending write to it."""
    obj = obj.realize()
    result = tx.output.side_effects.pending_attr(
        obj, name, variables.base.AttrMutationKind.GENERIC_SETATTR
    )
    if result is None:
        source = AttrSource(obj.source, name) if obj.source else None
        descr_vt = variables.MemberDescriptorVariable.create(descr, source)
        # member_get does not use the owner, so do not build its VT.
        result = descr_vt.tp_descr_get_impl(tx, obj, None)
    # type(), not isinstance: that would realize a lazy VT.
    return None if type(result) is variables.DeletedVariable else result


# The leaves that write to a VT.
WRITES = frozenset((record_write, dict_pop_item, dict_setdefault_item))
