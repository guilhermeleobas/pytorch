"""@slot_cached: the graphs of a slot, one set per tuple of VariableTracker types."""

from __future__ import annotations

import functools
import logging
import sys
from typing import Any, TYPE_CHECKING

from .. import config
from ..utils import counters
from .graph import MISS
from .path import PathUnavailable, run
from .trace import CannotTrace, Rules, trace


if TYPE_CHECKING:
    import types
    from collections.abc import Callable


log = logging.getLogger(__name__)

# trace.py knows the bytecode of these versions.
SUPPORTED = sys.version_info[:2] == (3, 13)
# An if on a value makes one graph for each way it goes.
_MAX_GRAPHS = 4
# A slot runs as usual after this many recordings with no graph.
_MAX_FAILURES = 3

_recording = False
_all_entries: list[dict[tuple[Any, ...], _Entry]] = []


def clear_all() -> None:
    for entries in _all_entries:
        entries.clear()


@functools.cache
def _cacheable() -> dict[type, type]:
    """The VariableTracker classes that can be in a key, with their Python type.
    The class fixes everything that a slot asks about the type. It does not for a
    user object, whose class can change, or for a lazy VariableTracker."""
    from ..variables import constant, lists

    return {
        **{vt: ty for ty, vt in constant._CONSTANT_VT_FOR_TYPE.items()},
        lists.ListVariable: list,
        lists.TupleVariable: tuple,
        lists.SliceVariable: slice,
    }


@functools.cache
def _rules() -> Rules:
    from .. import exc, utils
    from ..variables import base, constant, lists, object_protocol, tensor

    containers = [vt for vt, ty in _cacheable().items() if ty in (list, tuple, slice)]
    constness = ("as_python_constant", "is_python_constant")
    variables = base.__name__.rpartition(".")[0]
    raises = {
        exc.raise_observed_exception,
        exc.raise_type_error,
        exc.unimplemented,
        object_protocol.binop_type_error,
    }
    return Rules(
        inline=lambda fn: fn is utils.unpack_iterable
        or fn.__module__.startswith(variables)
        and fn.__module__ != tensor.__name__,
        writes_nothing={
            base.ValueMutationNew,
            base.VariableTracker.build,
            constant.ConstantVariable.create,
            *_cacheable(),
            *(getattr(vt, name) for vt in containers for name in constness),
        },
        raises=lambda fn: fn in raises,
        python_type=_cacheable().get,
        type_only={
            base._tp_type,
            object_protocol.type_implements_nb_slot,
            utils.istype,
            utils._unpack_fast_types,
        },
        build=base.VariableTracker.build,
        box=constant.ConstantVariable.create,
        num_items={lists.SliceVariable: 3},
    )


class _Entry:
    """The graphs of one key."""

    def __init__(self) -> None:
        self.replays: list[Callable[..., Any]] = []
        self.graphs: list[Any] = []
        self.failures = 0


def _key(args: tuple[Any, ...]) -> tuple[Any, ...] | None:
    """The types of the VariableTrackers, then the other args. None if the call
    has no graph."""
    cacheable = _cacheable()
    key: list[Any] = []
    for a in args:
        cls = type(a)
        if cls in cacheable:
            key.append(cls)
        elif a is None or cls is str or cls is type:
            key.append((a,))
        else:
            return None
    return tuple(key)


def slot_cached(fn: types.FunctionType) -> Any:
    entries: dict[tuple[Any, ...], _Entry] = {}
    _all_entries.append(entries)

    @functools.wraps(fn)
    def wrapper(tx: Any, *args: Any, **kwargs: Any) -> Any:
        if _recording or kwargs or not config.enable_slot_graphs:
            return fn(tx, *args, **kwargs)
        key = _key(args)
        if key is None:
            return fn(tx, *args)
        entry = entries.get(key)
        if entry is None:
            entry = entries[key] = _Entry()
        for replay in entry.replays:
            out = replay(tx, *args)
            if out is not MISS:
                counters["slot_graph"]["hit"] += 1
                return out
        if len(entry.replays) >= _MAX_GRAPHS or entry.failures >= _MAX_FAILURES:
            counters["slot_graph"]["no graph"] += 1
            return fn(tx, *args)
        return _record(fn, key, entry, (tx, *args))

    wrapper._is_slot_cached = True  # type: ignore[attr-defined]
    wrapper.entries = entries  # type: ignore[attr-defined]
    return wrapper


def _record(
    fn: types.FunctionType, key: tuple[Any, ...], entry: _Entry, args: tuple[Any, ...]
) -> Any:
    global _recording
    if not SUPPORTED:
        return fn(*args)
    _recording = True
    try:
        frame, result, error = run(fn, args)
    except PathUnavailable as e:
        log.debug("%s: %s", fn.__qualname__, e)
        return fn(*args)
    finally:
        _recording = False
    try:
        num_inputs = sum(isinstance(k, type) for k in key)
        graph = trace(_rules(), fn, frame, args, num_inputs, error is not None)
        entry.replays.append(graph.compile())
        entry.graphs.append(graph)
        counters["slot_graph"]["recorded"] += 1
        log.debug("%s%s\n%s", fn.__qualname__, key, graph)
    except CannotTrace as e:
        entry.failures += 1
        counters["slot_graph"]["not traced"] += 1
        counters["slot_graph_reasons"][f"{fn.__qualname__}: {e}"] += 1
        log.debug("%s%s: no graph: %s", fn.__qualname__, key, e)
    if error is not None:
        raise error
    return result
