"""@slot_cached: the graphs of a slot, one set per tuple of VariableTracker types."""

from __future__ import annotations

import collections
import functools
import sys
from typing import Any, TYPE_CHECKING

import torch._logging
from torch._C._dynamo import ir as cir

from .. import config
from ..utils import counters
from .path import PathUnavailable, run
from .trace import CannotTrace, Rules, trace


if TYPE_CHECKING:
    import types


# TORCH_LOGS=+dynamo_ir
log = torch._logging.getArtifactLogger(__name__, "dynamo_ir")

# trace.py knows the bytecode of these versions.
SUPPORTED = sys.version_info[:2] == (3, 13)
# An if on a value makes one graph for each way it goes.
_MAX_GRAPHS = 4
# A slot runs as usual after this many recordings with no graph.
_MAX_FAILURES = 3

_caches: list[dict[tuple[Any, ...], Any]] = []
# _cacheable(), for the lookup. Filled at the first frame, because the variables
# import this module.
_vt_classes: dict[type, type] = {}


def clear_all() -> None:
    for cache in _caches:
        cache.clear()


def is_enabled() -> bool:
    """The config flag, for a new frame."""
    if not SUPPORTED or not config.enable_method_specialization:
        return False
    if not _vt_classes:
        _vt_classes.update(_cacheable())
    return True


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


def _signature(fn: types.FunctionType, key: tuple[Any, ...]) -> str:
    parts = (k.__name__ if isinstance(k, type) else repr(k) for k in key)
    return f"{fn.__qualname__}({', '.join(parts)})"


def slot_cached(fn: types.FunctionType) -> Any:
    """The lookup and the replay are in C++ (torch/csrc/dynamo/ir/cache.cpp). It
    calls record for a key with no graph that applies."""
    if not SUPPORTED:
        return fn
    # key -> its programs. A last None stops more recordings.
    programs: dict[tuple[Any, ...], list[cir.Program | None]] = {}
    failures: collections.Counter[tuple[Any, ...]] = collections.Counter()
    _caches.extend((programs, failures))

    def record(key: tuple[Any, ...], *args: Any) -> Any:
        cir.set_recording(True)
        try:
            frame, result, error = run(fn, args)
        except PathUnavailable as e:
            log.debug("%s: %s", fn.__qualname__, e)
            return fn(*args)
        finally:
            cir.set_recording(False)
        stored = programs.setdefault(key, [])
        try:
            num_inputs = sum(type(a) in _cacheable() for a in args)
            graph = trace(_rules(), fn, frame, args, num_inputs, error is not None)
            stored.append(graph.ir.compile())
            counters["slot_graph"]["recorded"] += 1
            log.debug("%s\n%s\n", _signature(fn, key), graph)
        except CannotTrace as e:
            failures[key] += 1
            counters["slot_graph"]["not traced"] += 1
            counters["slot_graph_reasons"][f"{fn.__qualname__}: {e}"] += 1
            log.debug("%s\n     no graph: %s\n", _signature(fn, key), e)
        if len(stored) >= _MAX_GRAPHS or failures[key] >= _MAX_FAILURES:
            stored.append(None)
        if error is not None:
            raise error
        return result

    return functools.wraps(fn)(cir.CachedFn(fn, record, _vt_classes, programs))
