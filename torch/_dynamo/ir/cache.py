"""@ir_cached: record a Dynamo function fn(tx, *vts) once per tuple of VT
types, then replay the RecordGraph in place of calling fn.

On a replay that does not apply (a guard fails, an op raises) fn runs, so it
gives Dynamo's own result or exception. Inside the recording of another
function, the graph is copied into the outer graph (IRBuilder.splice).

counters["ir_cache"] counts each call: ir_cache_hit (replayed), ir_cache_miss
(recorded and stored), ir_cache_bypass (recorded, not stored: the path raised,
has no nodes, or its output is not a node) and ir_cache_replay_error (the
replay raised, fn ran). With TORCH_LOGS=+dynamo_ir, each stored graph is
logged.
"""

from __future__ import annotations

import functools
import logging
from typing import Any, TYPE_CHECKING

import torch._logging

from .. import variables
from ..utils import counters
from . import builder
from .instruction import Output
from .node import MissingNodes, Node
from .recordgraph import RecordGraph


if TYPE_CHECKING:
    from collections.abc import Callable
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase
    from torch._dynamo.variables import VariableTracker

dynamo_ir_log = torch._logging.getArtifactLogger(__name__, "dynamo_ir")

_caches: list[dict[tuple[type, ...], RecordGraph]] = []


def clear_all() -> None:
    """torch._dynamo.reset() calls it."""
    for cache in _caches:
        cache.clear()


def _wrap(tx: Any, value: Any) -> Any:
    if type(value) is tuple:
        return variables.TupleVariable(list(value), mutation_type=variables.base.ValueMutationNew())
    if type(value) in builder._PRIMITIVES:
        return variables.VariableTracker.build(tx, value)
    return value  # a VT, e.g. the item tuple_get gives


def ir_cached(fn: Callable[..., Any]) -> Callable[..., Any]:
    cache: dict[tuple[type, ...], RecordGraph] = {}
    _caches.append(cache)

    @functools.wraps(fn)
    def wrapper(tx: InstructionTranslatorBase, *args: VariableTracker, **kwargs) -> Any:
        if not tx.ir_builder.cache_enabled:
            return fn(tx, *args, **kwargs)
        # Inside another recording, the graph is copied into the outer graph.
        key = tuple(map(type, args))
        graph = cache.get(key)
        if graph is not None:
            try:
                out = _wrap(tx, graph.replay(*args))
            except Exception:
                counters["ir_cache"]["ir_cache_replay_error"] += 1
                return fn(tx, *args)
            counters["ir_cache"]["ir_cache_hit"] += 1
            return tx.ir_builder.splice(graph, args, out) if tx.ir_builder.enabled else out
        graph = RecordGraph()
        try:
            out = builder.record(tx, list(args), lambda: fn(tx, *args), graph)
        except MissingNodes:
            counters["ir_cache"]["ir_cache_bypass"] += 1
            return fn(tx, *args)
        except BaseException:
            counters["ir_cache"]["ir_cache_bypass"] += 1
            if tx.ir_builder.enabled:
                tx.ir_builder.splice(graph, args)
            raise
        last = graph.nodes[-1] if graph.nodes else None
        if isinstance(last, Output) and isinstance(last.x, Node):
            cache[key] = graph
            counters["ir_cache"]["ir_cache_miss"] += 1
            if dynamo_ir_log.isEnabledFor(logging.DEBUG):
                types = ", ".join(t.__name__ for t in key)
                dynamo_ir_log.debug("%s (%s)\n%s\n", fn.__qualname__, types, graph)
        else:
            counters["ir_cache"]["ir_cache_bypass"] += 1
        return tx.ir_builder.splice(graph, args, out) if tx.ir_builder.enabled else out

    wrapper.cache = cache  # type: ignore[attr-defined]
    return wrapper
