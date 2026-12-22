"""@m_cached: record a Dynamo function fn(tx, *vts) once per tuple of VT
types, then replay the RecordGraph in place of calling fn.

On a replay that does not apply (a guard fails, an op raises) fn runs, so it
gives Dynamo's own result or exception. Inside the recording of another
function, the graph is copied into the outer graph (IRBuilder.splice).

counters["m_cache"] counts each call: m_cache_hit (replayed), m_cache_miss
(recorded and stored), m_cache_bypass (recorded, not
stored: the path raised,
has no nodes, or its output is not a node) and m_cache_replay_error (the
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
from .instruction import Mutated, Output
from .node import MissingNodes, Node
from .recordgraph import RecordGraph


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch._dynamo.symbolic_convert import InstructionTranslatorBase
    from torch._dynamo.variables import VariableTracker

dynamo_ir_log = torch._logging.getArtifactLogger(__name__, "dynamo_ir")

_caches: list[dict[tuple[Any, ...], Any]] = []


def clear_all() -> None:
    """torch._dynamo.reset() calls it."""
    for cache in _caches:
        cache.clear()


def _wrap(tx: Any, value: Any) -> Any:
    if type(value) is list:
        return variables.ListVariable(
            value, mutation_type=variables.base.ValueMutationNew()
        )
    if type(value) is tuple:
        # An op that makes new values (divmod) gives plain items.
        items = [
            v if isinstance(v, variables.VariableTracker) else _wrap(tx, v)
            for v in value
        ]
        return variables.TupleVariable(
            items, mutation_type=variables.base.ValueMutationNew()
        )
    if type(value) in builder._PRIMITIVES:
        # What VariableTracker.build gives for a primitive, without its lookups.
        return variables.ConstantVariable.create(value)
    return value  # a VT, e.g. the item tuple_get gives


def _effects(tx: Any) -> tuple[int, int]:
    """What a recording can change that is not a node yet: FX nodes and guards.
    A replay would skip them, so a recording that changes them is not stored.
    Side effects are not checked: a replay can drop a write."""
    output = getattr(tx, "output", None)
    if output is None:
        return (0, 0)
    return (len(output.graph.nodes), len(output.guards))


# A key whose recording was not stored this many times in a row: fn runs
# with no recording from then on.
_BYPASS_LIMIT = 3
_BYPASS: Any = object()


def m_cached(fn: Callable[..., Any] | None = None, *, store: bool = False) -> Any:
    """store: fn is a store (x[k] = v), whose result is None for every value."""
    if fn is None:
        return functools.partial(m_cached, store=store)
    # key -> its graph, or _BYPASS.
    cache: dict[tuple[Any, ...], Any] = {}
    # key -> recordings in a row that were not stored.
    bypasses: dict[tuple[Any, ...], int] = {}
    _caches.append(cache)
    _caches.append(bypasses)

    def bypass(key: tuple[Any, ...]) -> None:
        counters["m_cache"]["m_cache_bypass"] += 1
        n = bypasses.get(key, 0) + 1
        bypasses[key] = n
        if n >= _BYPASS_LIMIT:
            cache[key] = _BYPASS

    @functools.wraps(fn)
    def wrapper(tx: InstructionTranslatorBase, *args: VariableTracker, **kwargs) -> Any:
        # The cache key: the type of each VT argument, and each other
        # argument itself, since the graph has it as a constant.
        if kwargs or not tx.ir_builder.cache_enabled:
            return fn(tx, *args, **kwargs)
        # Inside another recording, the graph is copied into the outer graph.
        vt = variables.VariableTracker
        key = tuple(type(a) if isinstance(a, vt) else a for a in args)
        graph = cache.get(key)
        if graph is _BYPASS:
            counters["m_cache"]["m_cache_skip"] += 1
            return fn(tx, *args)
        if graph is not None:
            try:
                out = _wrap(tx, graph.program(*args, tx=tx))
            except Exception:
                counters["m_cache"]["m_cache_replay_error"] += 1
                return fn(tx, *args)
            counters["m_cache"]["m_cache_hit"] += 1
            return (
                tx.ir_builder.splice(graph, args, out) if tx.ir_builder.enabled else out
            )
        graph = RecordGraph()
        effects = _effects(tx)
        try:
            out = builder.record(tx, list(args), lambda: fn(tx, *args), graph, store)
        except MissingNodes:
            bypass(key)
            return fn(tx, *args)
        except BaseException:
            counters["m_cache"]["m_cache_bypass"] += 1
            if tx.ir_builder.enabled:
                tx.ir_builder.splice(graph, args)
            raise
        last = graph.nodes[-1] if graph.nodes else None
        stored = (
            isinstance(last, Output)
            and isinstance(last.x, Node)
            and _effects(tx) == effects
            # A store with no effect node wrote in code that is not recorded (a
            # user __setitem__): a replay would drop the write.
            and not (store and not any(isinstance(n, Mutated) for n in graph.nodes))
        )
        # A graph with a node that has no C++ lowering is not stored.
        if stored:
            graph.program = graph.compile()
            stored = graph.program is not None
        if stored:
            cache[key] = graph
            bypasses.pop(key, None)
            counters["m_cache"]["m_cache_miss"] += 1
            if dynamo_ir_log.isEnabledFor(logging.DEBUG):
                types = ", ".join(getattr(t, "__name__", repr(t)) for t in key)
                dynamo_ir_log.debug("%s (%s)\n%s\n", fn.__qualname__, types, graph)
        else:
            bypass(key)
        return tx.ir_builder.splice(graph, args, out) if tx.ir_builder.enabled else out

    wrapper.cache = cache  # type: ignore[attr-defined]
    return wrapper
