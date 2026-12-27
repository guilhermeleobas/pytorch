"""@m_cached: record a Dynamo function fn(tx, *vts) once per tuple of VT
types, then replay the RecordGraph in place of calling fn. The key of a user
object also has its class and the class's tp_version_tag, and can have more
than one graph (_MAX_CLASS_GRAPHS). The lookup and the replay are in C++
(cir.CachedFn, cache.cpp); this file records.

On a replay that does not apply (a guard fails, a call raises) fn runs, so it
gives Dynamo's own result or exception. Inside the recording of another
function, the graph is copied into the outer graph (IRBuilder.splice).

counters["m_cache"] counts each call: m_cache_hit (replayed), m_cache_miss
(recorded and stored), m_cache_unsupported (a class with no version tag: fn
runs, nothing is recorded), m_cache_bypass (recorded, not
stored: the path raised,
has no nodes, or its output is not a node) and m_cache_replay_error (the
replay raised, fn ran). With TORCH_LOGS=+dynamo_ir, each stored graph is
logged. config.method_specialization_mode reports a bypass, or makes it an
error.
"""

from __future__ import annotations

import functools
import logging
from typing import Any, NamedTuple, TYPE_CHECKING

import torch._logging
from torch._C._dynamo import ir as cir

from .. import config, variables
from ..exc import MethodSpecializationError
from ..utils import counters
from ..variables import constant
from ..variables.lazy import GraphResultCache
from . import builder
from .instruction import GuardFalse, GuardTrue, Output
from .node import format_literal, FX_NODE, MissingNodes, Node
from .recordgraph import RecordGraph


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch._dynamo.symbolic_convert import InstructionTranslatorBase
    from torch._dynamo.variables import VariableTracker

log = logging.getLogger(__name__)
dynamo_ir_log = torch._logging.getArtifactLogger(__name__, "dynamo_ir")

_caches: list[dict[tuple[Any, ...], Any]] = []


def clear_all() -> None:
    """torch._dynamo.reset() calls it."""
    for cache in _caches:
        cache.clear()


# The constants whose VT is made only when code other than a graph needs it. The
# others (None, True, False) have shared VTs.
_LAZY_RESULTS = {
    t: constant._CONSTANT_VT_FOR_TYPE[t] for t in (int, float, complex, str, bytes)
}


def _wrap(tx: Any, value: Any) -> Any:
    if type(value) is list:
        return variables.ListVariable(
            value, mutation_type=variables.base.ValueMutationNew()
        )
    if type(value) is tuple:
        # A call that makes new values (divmod) gives plain items.
        items = [
            v if isinstance(v, variables.VariableTracker) else _wrap(tx, v)
            for v in value
        ]
        return variables.TupleVariable(
            items, mutation_type=variables.base.ValueMutationNew()
        )
    if type(value) in builder._PRIMITIVES:
        vt_cls = _LAZY_RESULTS.get(type(value))
        # A recording finds the node of a VT by identity: give it the real VT.
        if vt_cls is None or tx.ir_builder.enabled:
            # What VariableTracker.build gives for a primitive, without its lookups.
            return variables.ConstantVariable.create(value)
        lazy = GraphResultCache(value, vt_cls)
        return variables.LazyVariableTracker(lazy)  # noqa: RVT001
    return value  # a VT, e.g. the item tuple_get gives


type_version = cir.type_version


class ClassKey(NamedTuple):
    """The part of an @m_cached key for a VT whose type does not fix the Python
    class: a user object or a lazy VT."""

    vt: type
    cls: type
    tag: int


def _has_many_graphs(key: tuple[Any, ...]) -> bool:
    dicts = (variables.ConstDictVariable, variables.DictKeysVariable)
    return any(type(k) is ClassKey or k in dicts for k in key)


def _has_branch(graph: RecordGraph | None) -> bool:
    """A slot has an if on a value (ir.is_true)."""
    return graph is not None and any(
        isinstance(n, (GuardFalse, GuardTrue)) for n in graph.nodes
    )


def _num_fx_nodes(tx: Any) -> int:
    """FX nodes are not in the graph yet: a replay would skip them, so a
    recording that adds one is not stored. Frame guards and side effects are
    not checked: a replay can drop them."""
    output = getattr(tx, "output", None)
    return 0 if output is None else len(output.graph.nodes)


# A key whose recording was not stored this many times in a row: fn runs
# with no recording from then on.
_BYPASS_LIMIT = 3
_BYPASS: Any = None
# A name is not in the instance __dict__ of a user object, or it is: as a
# constant (a graph for each type), another value or a pending write. A key is
# not in a dict, or it is: with a stored key of each type.
_MAX_CLASS_GRAPHS = 4


def _signature(fn: Callable[..., Any], key: tuple[Any, ...]) -> str:
    types = ", ".join(getattr(t, "__name__", repr(t)) for t in key)
    return f"{fn.__qualname__} ({types})"


def m_cached(fn: Callable[..., Any]) -> Any:
    # key -> its graphs, tried in order. A last _BYPASS stops more recordings.
    cache: dict[tuple[Any, ...], list[Any]] = {}
    # key -> recordings in a row that were not stored.
    bypasses: dict[tuple[Any, ...], int] = {}
    _caches.append(cache)
    _caches.append(bypasses)

    def bypass(
        tx: InstructionTranslatorBase,
        key: tuple[Any, ...],
        graph: RecordGraph,
        missing: str | None,
        fx_nodes: int,
    ) -> None:
        """The recording is not stored. missing: what has no ir.call, or None if
        that is not the reason. fx_nodes: the FX nodes before the recording."""
        counters["m_cache"]["m_cache_bypass"] += 1
        # The IR has no FX nodes yet: a recording that adds one is not a gap.
        if (
            missing is not None
            and config.method_specialization_mode != "default"
            and FX_NODE not in missing
            and _num_fx_nodes(tx) == fx_nodes
        ):
            gap = f"{_signature(fn, key)}: {missing}"
            if config.method_specialization_mode == "strict":
                raise MethodSpecializationError(f"{gap}\n{graph}")
            counters["m_cache_missing"][gap] += 1
            log.warning("%s\n%s", gap, graph)
        if tx.ir_builder.enabled:
            # The outer recording fails too and runs fn again: count it once.
            return
        n = bypasses.get(key, 0) + 1
        bypasses[key] = n
        if n >= _BYPASS_LIMIT:
            cache.setdefault(key, []).append(_BYPASS)

    def record(
        tx: InstructionTranslatorBase, key: tuple[Any, ...], *args: VariableTracker
    ) -> Any:
        """Run fn for a call that no graph of the key applies to, and store its
        graph."""
        if tx.ir_builder.inlines:
            # An inlined frame records into the graph of its caller, where the
            # nodes of the args are. fn uses the class of a user object.
            users = [
                a
                for a in args
                if issubclass(type(a), variables.UserDefinedObjectVariable)
            ]
            if tx.ir_builder.has_nodes(users):
                for a in users:
                    tx.ir_builder.guard_class(a)
            return fn(tx, *args)
        graphs = cache.get(key, ())
        if any(type(k) is ClassKey and k.tag == 0 for k in key):
            # The class has no version tag: a change to it would not be seen.
            counters["m_cache"]["m_cache_unsupported"] += 1
            return fn(tx, *args)
        if graphs:
            counters["m_cache"]["m_cache_replay_error"] += 1
            many = _has_many_graphs(key) or any(map(_has_branch, graphs))
            if len(graphs) >= (_MAX_CLASS_GRAPHS if many else 1):
                return fn(tx, *args)
        # The key has the class of the real VT, so record on the real VT.
        args = tuple(
            a.realize()
            if type(a) is variables.LazyVariableTracker and a.is_graph_result()
            else a
            for a in args
        )
        graph = RecordGraph()
        fx_nodes = _num_fx_nodes(tx)
        try:
            out = builder.record(tx, list(args), lambda: fn(tx, *args), graph)
        except MissingNodes as e:
            bypass(tx, key, graph, str(e), fx_nodes)
            return fn(tx, *args)
        except MethodSpecializationError:
            raise
        except BaseException:
            counters["m_cache"]["m_cache_bypass"] += 1
            if tx.ir_builder.enabled:
                tx.ir_builder.splice(graph, args)
            raise
        last = graph.nodes[-1] if graph.nodes else None
        stored = (
            isinstance(last, Output)
            and isinstance(last.x, Node)
            and _num_fx_nodes(tx) == fx_nodes
        )
        # A graph with a node that has no C++ lowering is not stored.
        if stored:
            graph.program = graph.compile()
            stored = graph.program is not None
        if stored:
            cache.setdefault(key, []).append(graph)
            bypasses.pop(key, None)
            counters["m_cache"]["m_cache_miss"] += 1
            if dynamo_ir_log.isEnabledFor(logging.DEBUG):
                dynamo_ir_log.debug("%s\n%s\n", _signature(fn, key), graph)
        else:
            missing = graph.missing
            if missing is None and not (
                isinstance(last, Output) and isinstance(last.x, Node)
            ):
                missing = f"the output {format_literal(out)} has no node"
            bypass(tx, key, graph, missing, fx_nodes)
        return tx.ir_builder.splice(graph, args, out) if tx.ir_builder.enabled else out

    return functools.wraps(fn)(cir.CachedFn(fn, record, cache))
