"""@slot_cached: the graphs of a slot, one set per tuple of VariableTracker types."""

from __future__ import annotations

import collections
import functools
import os
import sys
from typing import Any, TYPE_CHECKING

import torch._logging
from torch._C._dynamo import ir as cir

from .. import config
from ..exc import RestartAnalysis
from ..utils import counters
from .graph import Graph, PathMismatch
from .path import PathUnavailable, run
from .trace import CannotTrace, CONTAINERS, Rules, trace


if TYPE_CHECKING:
    import types


# TORCH_LOGS=+dynamo_ir
log = torch._logging.getArtifactLogger(__name__, "dynamo_ir")

# trace.py knows the bytecode of these versions.
SUPPORTED = sys.version_info[:2] == (3, 13)
# A key gets no more paths after this many recordings.
_MAX_RECORDINGS = 8

_caches: list[dict[tuple[Any, ...], Any]] = []
# The VariableTracker classes, as a dict for the C++ lookup. Filled at the first
# frame, because the variables import this module.
_vt_classes: dict[type, None] = {}


def clear_all() -> None:
    for cache in _caches:
        cache.clear()


def is_enabled() -> bool:
    """The config flag, for a new frame."""
    if not SUPPORTED or not config.enable_method_specialization:
        return False
    if not _vt_classes:
        from ..variables.base import VariableTrackerMeta

        _vt_classes.update(dict.fromkeys(VariableTrackerMeta.all_subclasses))
    return True


@functools.cache
def _fixed_types() -> dict[type, type]:
    """The VariableTracker classes that stand for one Python type. The checks of a
    slot on that type are constants of the graph. For any other class, such as a
    user object, a replay does them again."""
    from ..variables import constant, dicts, lists, sets

    return {
        **{vt: ty for ty, vt in constant._CONSTANT_VT_FOR_TYPE.items()},
        lists.ListVariable: list,
        lists.TupleVariable: tuple,
        lists.SliceVariable: slice,
        lists.RangeVariable: range,
        dicts.ConstDictVariable: dict,
        sets.SetVariable: set,
        sets.FrozensetVariable: frozenset,
    }


@functools.cache
def _rules() -> Rules:
    from .. import guards, utils
    from ..variables import (
        base,
        builder,
        constant,
        lazy,
        lists,
        object_protocol,
        tensor,
        user_defined,
    )

    constness = ("as_python_constant", "is_python_constant")
    containers = [vt for vt, ty in _fixed_types().items() if ty in CONTAINERS]
    variables = os.path.dirname(base.__file__)
    node_makers = (builder.__file__, tensor.__file__)
    return Rules(
        inline=lambda code: code is utils.unpack_iterable.__code__
        or code.co_filename.startswith(variables)
        and code.co_filename not in node_makers,
        writes_nothing={
            torch._C._dynamo.utils.is_instancemethod,
            base.ValueMutationNew,
            base.VariableTracker.build,
            builder.SourcelessBuilder.create,
            constant.ConstantVariable.create,
            # They write the same again: a memo, or a guard of the frame.
            guards.install_guard,
            object_protocol.mro_attr_source,
            user_defined.UserDefinedObjectVariable.lookup_class_mro_attr,
            *_fixed_types(),
            *(getattr(vt, name) for vt in containers for name in constness),
        },
        python_type=_fixed_types().get,
        type_only={
            base._tp_type,
            object_protocol.type_implements_nb_slot,
            utils.istype,
            utils._unpack_fast_types,
        },
        build=base.VariableTracker.build,
        box=constant.ConstantVariable.create,
        num_items={lists.SliceVariable: 3},
        is_lazy=lambda vt: issubclass(type(vt), lazy.LazyVariableTracker),
    )


def _signature(fn: types.FunctionType, key: tuple[Any, ...]) -> str:
    parts = (k.__name__ if isinstance(k, type) else repr(k) for k in key)
    return f"{fn.__qualname__}({', '.join(parts)})"


def slot_cached(fn: types.FunctionType) -> Any:
    """The lookup and the replay are in C++ (torch/csrc/dynamo/ir/cache.cpp). It
    calls record for a key with no graph that applies."""
    if not SUPPORTED:
        return fn
    # key -> its program, or None to run fn. C++ calls record for a key with no
    # program, or if no path of the program applies.
    programs: dict[tuple[Any, ...], cir.Program | None] = {}
    graphs: dict[tuple[Any, ...], Graph] = {}
    opaque: dict[tuple[Any, ...], set[types.CodeType]] = {}
    recordings: collections.Counter[tuple[Any, ...]] = collections.Counter()
    _caches.extend((programs, graphs, opaque, recordings))

    def add(key: tuple[Any, ...], graph: Graph) -> bool:
        """Add the path of graph to the graph of key. False if it is not new."""
        if key in graphs:
            try:
                return graphs[key].add(graph)
            except PathMismatch:
                # One of its functions is now opaque: start again.
                counters["slot_graph"]["mismatch"] += 1
        graphs[key] = graph
        return True

    def record(key: tuple[Any, ...], *args: Any) -> Any:
        if recordings[key] == _MAX_RECORDINGS:
            counters["slot_graph"]["no graph"] += 1
            return fn(*args)
        recordings[key] += 1
        cir.set_recording(True)
        try:
            frame, result, error = run(fn, args, _rules().skip)
        except PathUnavailable as e:
            log.debug("%s: %s", fn.__qualname__, e)
            return fn(*args)
        finally:
            cir.set_recording(False)
        num_inputs = sum(type(a) in _vt_classes for a in args)
        raised = error is not None
        never_inline = opaque.setdefault(key, set())
        try:
            graph = trace(_rules(), fn, frame, args, num_inputs, raised, never_inline)
        except CannotTrace as e:
            counters["slot_graph"]["not traced"] += 1
            counters["slot_graph_reasons"][f"{fn.__qualname__}: {e}"] += 1
            log.debug("%s\n     no graph: %s\n", _signature(fn, key), e)
        else:
            if add(key, graph):
                ir = graphs[key].ir
                programs[key] = ir.compile()
                counters["slot_graph"]["recorded"] += 1
                log.debug("%s\n%s\n", _signature(fn, key), ir)
        if recordings[key] == _MAX_RECORDINGS and key not in programs:
            programs[key] = None
        if error is not None:
            raise error
        return result

    def restart(key: tuple[Any, ...]) -> None:
        """A guard failed after a node that may write, so fn cannot run again on
        this state. Trace the frame from the start, and record until there is a
        path for that guard."""
        del programs[key]
        if recordings[key] == _MAX_RECORDINGS:
            programs[key] = None
        counters["slot_graph"]["restarted"] += 1
        raise RestartAnalysis(restart_reason=f"a graph of {_signature(fn, key)}")

    return functools.wraps(fn)(cir.CachedFn(fn, record, restart, _vt_classes, programs))
