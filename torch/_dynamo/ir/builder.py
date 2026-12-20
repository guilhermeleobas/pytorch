"""IRBuilder: records the IR nodes of a bytecode instruction into a
RecordGraph (recordgraph.py) while the instruction runs."""

from __future__ import annotations

import contextlib
import weakref
from typing import Any, TYPE_CHECKING

from .. import config, variables
from ..exc import raise_observed_exception
from .instruction import Const, Guard, GuardIs, Input, Output, Raise, Unbox
from .node import MissingNodes, Node, OpNode, unsupported
from .recordgraph import RecordGraph


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from ..symbolic_convert import InstructionTranslatorBase
    from ..variables.base import VariableTracker


class IRBuilder:
    """Appends the IR nodes of one bytecode instruction to `graph`. It maps
    each value it has seen to its node. A disabled builder (no `graph`)
    records nothing: call() only computes."""

    def __init__(
        self,
        tx: InstructionTranslatorBase,
        inputs: Sequence[VariableTracker] = (),
        graph: RecordGraph | None = None,
    ) -> None:
        # Weak: the tx holds its builder.
        self.tx_ref = weakref.ref(tx)
        self.enabled = graph is not None
        # config reads are slow, and @ir_cached checks this on every call. A
        # config.patch inside a trace applies from the next frame.
        self.cache_enabled: bool = config.enable_inline_cache
        self.graph = graph if graph is not None else RecordGraph()
        # id(value) -> its node. keep holds the objects, so an id is not
        # reused while recording.
        self.ids: dict[int, Node] = {}
        self.keep: list[object] = []
        self.guards: set[tuple[Any, ...]] = set()
        # The unbox node of each boxed node, made on its first read.
        self.unboxed: dict[Node, Node] = {}
        # Lazy inputs, bound to their VT when the slot realizes them.
        self.lazy: list[tuple[VariableTracker, Node]] = []
        for i, vt in enumerate(inputs):
            source = getattr(vt, "source", None)
            self.input(source.name if source is not None else f"stack[{i}]", vt)

    def input(self, name: str, vt: VariableTracker) -> Node:
        # issubclass: isinstance would realize a lazy VT.
        node = Input(name, issubclass(type(vt), variables.VariableTracker))
        self.graph.append(node)
        first = self.lookup(vt)
        if first is not None:
            # The same object in two inputs (x + x): the ops use the first
            # node, so replay must check the aliasing.
            self.graph.append(GuardIs(node, first))
            return node
        self._bind(vt, node)
        if issubclass(type(vt), variables.LazyVariableTracker):
            if vt.is_realized():
                self._bind(vt.unwrap(), node)
            else:
                self.lazy.append((vt, node))
        return node

    def _bind(self, obj: object, node: Node) -> None:
        self.ids[id(obj)] = node
        self.keep.append(obj)

    def lookup(self, a: object) -> Node | None:
        node = self.ids.get(id(a))
        if node is None:
            # A VT made around an op result (a TupleVariable of tuple_slice's
            # tuple) has the result's node.
            storage = _storage(a)
            if storage is not None:
                node = self.ids.get(id(storage))
        if node is None and self.lazy:
            node = self._realized(a)
        return node

    def _realized(self, a: object) -> Node | None:
        for lazy, node in self.lazy:
            vt = lazy.unwrap()
            if vt is not lazy and a is vt:
                self._bind(vt, node)
                return node
        return None

    def unbox(self, a: object) -> object:
        """a itself, or the unbox node of a when a is a node of a VT."""
        if not isinstance(a, Node) or not a.boxed:
            return a
        node = self.unboxed.get(a)
        if node is None:
            node = self.unboxed[a] = Unbox(a)
            self.graph.append(node)
        return node

    def operand(self, a: object) -> object:
        """The operand of an op on a: the node of its value."""
        return self.unbox(self.source(a))

    def source(self, a: object) -> object:
        """The node of a. A primitive gets a const node; another value no node
        made is a literal."""
        node = self.lookup(a)
        if node is not None:
            return node
        # A constant VT no op made (an unmigrated slot's result): its value.
        a = plain(a)
        if type(a) in _PRIMITIVES or _is_exception_type(a):
            node = Const(a)
            self.graph.append(node)
            return node
        if type(a) in (list, tuple):
            # The items of a tensor_call argument.
            return type(a)(self.source(i) for i in a)  # type: ignore[attr-defined]
        return a

    def _node(
        self,
        op: type[OpNode],
        args: Sequence[object],
        kwargs: dict[str, object],
    ) -> OpNode:
        return op.node(
            *(self.operand(a) for a in args),
            **{k: self.operand(v) for k, v in kwargs.items()},
        )

    def _append(self, node: Node, out: Any) -> Any:
        """Append node, with out as its value unless it is None. Gives the
        value to use: a new VT in place of a shared constant VT."""
        node.has_value = out is not None
        if out is not None and type(out) not in _PRIMITIVES:
            out = _unshared(out)
            self._bind(out, node)
        self.graph.append(node)
        return out

    def emit(
        self,
        op: type[OpNode],
        args: Sequence[object],
        kwargs: dict[str, object],
        out: Any = None,
    ) -> Any:
        """Record `out = op(*args, **kwargs)` without running op: out is the
        result the slot already has. Use the value it gives, not out."""
        if not self.enabled:
            return out
        return self._append(self._node(op, args, kwargs), out)

    def splice(
        self,
        graph: RecordGraph,
        inputs: Sequence[VariableTracker],
        out: Any = None,
    ) -> Any:
        """Append a copy of graph, the recording of a call on inputs, as if the
        call had recorded here. out is the call's result: it gets the node of
        the copied output. Use the value it gives, not out. The raise node of
        a call that raised is not copied: record() appends it if the exception
        ends the outer recording."""
        mapping: dict[Node, Any] = dict(zip(graph.inputs, map(self.source, inputs)))
        for node in graph.nodes:
            if isinstance(node, Unbox):
                mapping[node] = self.unbox(mapping[node.x])
            elif isinstance(node, Output):
                target = mapping.get(node.x)  # type: ignore[arg-type]
                if out is not None and isinstance(target, Node) and self.lookup(out) is None:
                    out = _unshared(out)
                    self._bind(out, target)
            elif not isinstance(node, (Input, Raise)):
                copy = mapping[node] = node.remap(mapping)
                self.graph.append(copy)
        return out

    def call(
        self,
        op: type[OpNode],
        args: Sequence[object],
        kwargs: dict[str, object],
    ) -> Any:
        """Run op on the plain values of the VTs and record it. A primitive
        result is given as its VT (VariableTracker.build), which gets the
        node; other results are given as they are. An exception the op raises
        is raised as an observed exception, which user code can catch."""
        node = self._node(op, args, kwargs) if self.enabled else None
        try:
            result = _compute(op, args, kwargs)
        except MissingNodes:
            raise
        except Exception as e:
            if node is not None:
                # A raising op is a node too: replay must raise at the same op.
                self._append(node, None)
            raise_observed_exception(type(e), self._tx(), args=list(e.args))
        if node is None:
            return self._build(result)
        node.boxed = isinstance(result, variables.VariableTracker)
        return self._append(node, self._build(result))

    def _build(self, result: Any) -> Any:
        if result is None or type(result) not in _PRIMITIVES:
            return result
        return variables.VariableTracker.build(self._tx(), result)

    def _tx(self) -> InstructionTranslatorBase:
        tx = self.tx_ref()
        if tx is None:
            raise AssertionError("IRBuilder used after its tx was freed")
        return tx

    def guard(self, g: type[Guard], *args: object) -> None:
        if not self.enabled:
            return
        # A guard on constants only (values the trace did not make) is not a
        # decision on the input.
        nodes = [self.lookup(a) for a in args]
        if all(n is None for n in nodes):
            return
        # The value a guard checks against is fixed at compile time: it is a
        # literal, not a const node.
        operands = [self.unbox(n) if n is not None else plain(a) for a, n in zip(args, nodes)]
        key = (g, *(o if isinstance(o, Node) else repr(o) for o in operands))
        if key not in self.guards:
            self.guards.add(key)
            self.graph.append(g(*operands))

    def unsupported(self, what: str) -> None:
        if self.enabled:
            unsupported(what)

    def output(self, vt: VariableTracker) -> None:
        node = self.lookup(vt)
        self.graph.append(Output(node if node is not None else vt))


_PRIMITIVES = (type(None), bool, int, float, complex, str, bytes)


def _is_exception_type(a: object) -> bool:
    return isinstance(a, type) and issubclass(a, BaseException)


def _compute(
    op: type[OpNode], args: Sequence[object], kwargs: dict[str, object]
) -> Any:
    return op.fn(*map(plain, args), **{k: plain(v) for k, v in kwargs.items()})


def _storage(obj: object) -> object | None:
    """The plain value a VT keeps its contents in: the value the ops run on."""
    # issubclass: isinstance would realize a lazy VT.
    return obj.items if issubclass(type(obj), variables.TupleVariable) else None  # type: ignore[attr-defined]


def _unshared(out: Any) -> Any:
    """ConstantVariable.create gives shared VTs for True, False, None and
    NotImplemented; a node on one would name every later use. Give a new VT
    for those."""
    constant = variables.constant
    shared = (
        constant.CONSTANT_VARIABLE_NONE,
        constant.CONSTANT_VARIABLE_TRUE,
        constant.CONSTANT_VARIABLE_FALSE,
        constant.CONSTANT_VARIABLE_NOT_IMPLEMENTED,
    )
    if any(out is s for s in shared):
        return type(out)(out.value)
    return out


def plain(a: object) -> object:
    """The value an op computes on: a constant VT is its value, a tuple VT its
    items and a slice VT its slice. An op takes the VT in place of its value so
    the node has the VT's node as its operand."""
    # issubclass: isinstance would realize a lazy VT.
    t = type(a)
    if issubclass(t, variables.LazyVariableTracker):
        # The op reads the value, so the lazy VT is realized here.
        a = a.realize()  # type: ignore[attr-defined]
        t = type(a)
    if issubclass(t, variables.ConstantVariable):
        return a.value  # type: ignore[attr-defined]
    if issubclass(t, variables.SliceVariable):
        return slice(*map(plain, a.items))  # type: ignore[attr-defined]
    if issubclass(t, variables.TupleVariable):
        return a.items  # type: ignore[attr-defined]
    return a


@contextlib.contextmanager
def paused(tx: InstructionTranslatorBase) -> Iterator[None]:
    """No nodes while Dynamo itself makes and raises an exception for a slot."""
    outer, tx.ir_builder = tx.ir_builder, IRBuilder(tx)
    try:
        yield
    finally:
        tx.ir_builder = outer


def record(
    tx: InstructionTranslatorBase,
    inputs: list[VariableTracker],
    run: Callable[[], VariableTracker | None],
    graph: RecordGraph,
) -> VariableTracker | None:
    """Run `run` with tx.ir_builder recording into `graph`, and return its
    result. A result of None (a store) has no output node; an exception ends
    the graph with a raise node, and `graph` is filled when it propagates."""
    outer = tx.ir_builder
    builder = tx.ir_builder = IRBuilder(tx, inputs, graph)
    try:
        out = run()
        if out is not None:
            builder.output(out)
    except BaseException as e:
        graph.append(Raise(type(e)))
        raise
    finally:
        tx.ir_builder = outer
    return out
