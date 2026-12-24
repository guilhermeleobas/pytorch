"""IRBuilder: records the IR nodes of a bytecode instruction into a
RecordGraph (recordgraph.py) while the instruction runs."""

from __future__ import annotations

import contextlib
import weakref
from types import NoneType
from typing import Any, TYPE_CHECKING

from torch._C._dynamo import ir as cir

from .. import config, variables
from ..exc import raise_observed_exception
from .instruction import (
    Box,
    Const,
    Guard,
    GuardEq,
    GuardFalse,
    GuardIs,
    GuardTrue,
    GuardType,
    Input,
    Mutated,
    Output,
    Raise,
    Unbox,
)
from .node import MissingNodes, Node, operands, OpNode, Unboxed, unsupported
from .recordgraph import RecordGraph


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from ..symbolic_convert import InstructionTranslatorBase
    from ..variables.base import VariableTracker


class IRBuilder(cir.BuilderFlags):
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
        # config reads are slow, and @m_cached checks this on every call. A
        # config.patch inside a trace applies from the next frame. This and
        # enabled are C fields of BuilderFlags, which the lookup reads.
        self.cache_enabled = config.enable_method_specialization
        self.graph = graph if graph is not None else RecordGraph()
        # id(value) -> its node. keep holds the objects, so an id is not
        # reused while recording.
        self.ids: dict[int, Node] = {}
        self.keep: list[object] = []
        self.guards: set[tuple[Any, ...]] = set()
        self.guarded_classes: set[Node] = set()
        # The unbox node of each boxed node, made on its first read.
        self.unboxed: dict[Node, Node] = {}
        # Lazy inputs, bound to their VT when the slot realizes them.
        self.lazy: list[tuple[VariableTracker, Node]] = []
        # Strict: a VT with no node is not turned into a constant, because
        # code that is not an op made it from values the graph does not
        # compute. Only the VTs in literals (IRBuilder.literal) are.
        self.strict = False
        # Record in the frames that the slot inlines too (a user
        # __getattribute__): they share this builder.
        self.inlines = False
        # The last AttributeError is for a name that the nodes show is missing.
        self.missing = False
        # An op wrote to a VT: the slot cannot run again.
        self.wrote = False
        self.literals: set[int] = set()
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
        if (self.inlines and issubclass(type(obj), variables.LazyVariableTracker)) or (
            type(obj) is variables.LazyVariableTracker and obj.is_graph_result()
        ):
            self.lazy.append((obj, node))  # type: ignore[arg-type]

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
        """The operand of an op on the argument a: for unbox(vt), the node of
        its storage; for a VT, its node, or a box node on the node of its
        value."""
        if type(a) is Unboxed:
            return self.unbox(self.source(a.a))
        node = self.source(a)
        if not issubclass(type(a), variables.VariableTracker):
            return node
        if not isinstance(node, Node):
            unsupported(f"Dynamo IR: no node for the stored {type(a).__name__}")
        return self._boxed(node)

    def _boxed(self, node: Node) -> Node:
        if node.boxed:
            return node
        box = Box(node)
        box.boxed = True
        self.graph.append(box)
        return box

    def mutated(self, vt: object) -> None:
        """The effect node of a write to vt (the slot reports the write to
        SideEffects itself)."""
        if not self.enabled:
            return
        node = self.source(vt)
        if not isinstance(node, Node) or not node.boxed:
            unsupported(f"Dynamo IR: a write to a {type(vt).__name__} with no node")
        self.graph.append(Mutated(node))
        self.wrote = True

    def not_an_op(self, vt: object) -> None:
        """Code that is not an op writes to vt: a replay would drop the write."""
        self.effect(f"a write to a {type(vt).__name__}")
        if self.enabled:
            raise AssertionError(f"Dynamo IR: {type(vt).__name__} write is not an op")

    def literal(self, vt: VariableTracker) -> VariableTracker:
        """Mark vt, a constant the code makes with the same value for every
        input value (the 1 of x + 1), as a literal: its node is a const."""
        if self.enabled:
            vt = _unshared(vt)
            self.literals.add(id(vt))
            self.keep.append(vt)
        return vt

    def fold(self, args: list[VariableTracker], out: Any) -> Any:
        """The result of a compare in an inlined frame: a literal if the args
        are, since it is then the same for every input value."""
        if self.inlines and all(id(a) in self.literals for a in args):
            return self.literal(out)
        return out

    def fold_is(self, args: list[VariableTracker], out: Any) -> Any:
        """fold() for x is y. The type of x decides x is None."""
        for x, y in (args, args[::-1]):
            if self.inlines and id(y) in self.literals and y.is_constant_none():
                node = self._value_node(x)
                if node is not None:
                    self.graph.append(GuardType(node, x.python_type()))
                    return self.literal(out)
        return self.fold(args, out)

    def _value_node(self, vt: VariableTracker) -> Node | None:
        """The node of the plain value of vt, an attribute that was read."""
        from . import ir

        node = self.lookup(vt)
        if isinstance(node, (ir.vt_build, ir.lazy_constant)):
            return node.args[0]  # type: ignore[return-value]
        return None if node is None or node.boxed else node

    def pin(self, vt: VariableTracker) -> None:
        """The code uses the value of vt at compile time (an attribute name)."""
        if not self.inlines or id(vt) in self.literals:
            return
        if self.lookup(vt) is None:
            unsupported(f"a {type(vt).__name__} no op made")
        self.guard(GuardEq, vt, plain(vt))

    def branch(self, vt: VariableTracker) -> None:
        """An inlined frame jumps on vt."""
        if not self.inlines or id(vt) in self.literals:
            return
        node = self._value_node(vt)
        if node is None or type(value := plain(vt)) not in _PRIMITIVES:
            unsupported(f"a jump on a {type(vt).__name__}")
        self.graph.append((GuardTrue if value else GuardFalse)(node))

    def effect(self, what: str) -> None:
        """An inlined frame is about to do what has no node. Stop before it: fn
        runs again."""
        if self.inlines:
            unsupported(what)

    def built_from(self, vt: VariableTracker) -> Node | None:
        """The node of the plain value that vt was built from."""
        from . import ir

        node = self.lookup(vt)
        return node.args[0] if isinstance(node, ir.vt_build) else None  # type: ignore[return-value]

    def source(self, a: object) -> object:
        """The node of a. A primitive gets a const node; another value no node
        made is a literal."""
        node = self.lookup(a)
        if node is not None:
            return node
        if (
            self.strict
            and issubclass(type(a), variables.VariableTracker)
            and id(a) not in self.literals
        ):
            unsupported(f"Dynamo IR: a {type(a).__name__} no op made")
        if issubclass(type(a), variables.SliceVariable) and any(
            self.lookup(i) is not None
            for i in a.items  # type: ignore[attr-defined]
        ):
            # A slice literal would fix values the graph computes.
            unsupported("Dynamo IR: a slice of values with nodes")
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
        boxed: bool = False,
    ) -> Any:
        """Record `out = op(*args, **kwargs)` without running op: out is the
        result the slot already has. Use the value it gives, not out. boxed:
        op gives a VT, not a plain value."""
        if not self.enabled:
            return out
        node = self._node(op, args, kwargs)
        if boxed:
            node.boxed = True
        return self._append(node, out)

    def step(self, op: type[OpNode], *args: object, boxed: bool = False) -> Node:
        """Append op for a value the slot does not hold as a VT, and give its
        node, to use as an operand. Such a value cannot be found by identity:
        Python shares small ints."""
        node = self._node(op, args, {})
        node.boxed = boxed
        self.graph.append(node)
        return node

    def guard_class(self, vt: VariableTracker) -> None:
        """Guard the class of a user object the graph computes. The class of an
        input is in the @m_cached key."""
        node = self.lookup(vt)
        if node is None or isinstance(node, Input) or node in self.guarded_classes:
            return
        from . import cache, ir

        self.guarded_classes.add(node)
        cls = vt.python_type()
        args = (vt, cls, cache.type_version(cls))
        self.emit(ir.guard_type_version, args, {})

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
        self.wrote |= any(isinstance(n, Mutated) for n in graph.nodes)
        for vt in inputs:
            # The graph is for the class in its key.
            if issubclass(type(vt), variables.UserDefinedObjectVariable):
                self.guard_class(vt)
        # An input no node reads (an op name the call takes) gets no node here.
        used = {
            id(a)
            for node in graph.nodes
            if not isinstance(node, Input)
            for a in operands(node)
        }
        mapping: dict[Node, Any] = {
            n: self.source(vt) for n, vt in zip(graph.inputs, inputs) if id(n) in used
        }
        for node in graph.nodes:
            if isinstance(node, Unbox):
                mapping[node] = self.unbox(mapping[node.x])
            elif isinstance(node, Output):
                target = mapping.get(node.x)  # type: ignore[arg-type]
                # An out that is an input (a.me is a): the input's node is not
                # the result for other values.
                if (
                    out is not None
                    and isinstance(target, Node)
                    and isinstance(self.lookup(out), (Input, NoneType))
                ):
                    out = _unshared(out)
                    self._bind(out, target)
            elif not isinstance(node, (Input, Raise)):
                copy = mapping[node] = node.remap(mapping)
                if isinstance(copy, OpNode):
                    # An operand the op takes as a VT: the outer node may be a
                    # value (an op result), where the inner one was an input.
                    copy.args = tuple(
                        self._boxed(a)
                        if isinstance(a, Node) and getattr(inner, "boxed", False)
                        else a
                        for inner, a in zip(node.args, copy.args)
                    )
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
        # Not in the try: a VT with no unbox is a Dynamo error, not an exception
        # of the user's program.
        values = [_argument(a) for a in args]
        kwvalues = {k: _argument(v) for k, v in kwargs.items()}
        try:
            result = op.fn(self._tx(), *values, **kwvalues)
        except MissingNodes:
            raise
        except Exception as e:
            _log_op_error(op, args, e)  # TEMP experiment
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
        operands = [
            self.unbox(n) if n is not None else plain(a) for a, n in zip(args, nodes)
        ]
        key = (g, *(o if isinstance(o, Node) else repr(o) for o in operands))
        if key not in self.guards:
            self.guards.add(key)
            self.graph.append(g(*operands))

    def unsupported(self, what: str) -> None:
        if self.enabled:
            unsupported(what)

    def output(self, vt: VariableTracker) -> None:
        node = self.lookup(vt)
        if node is None and id(vt) in self.literals:
            node = self.source(vt)
        elif (
            node is None
            and issubclass(type(vt), variables.ConstantVariable)
            and vt.value is None
        ):  # type: ignore[attr-defined]
            # A store's None. Another constant no op made may come from a read
            # that is not an op: no node, so the graph is not stored.
            node = self.source(vt)
        self.graph.append(Output(node if node is not None else vt))


def _log_op_error(op: Any, args: Sequence[object], e: BaseException) -> None:
    """TEMP experiment: with TORCH_DYNAMO_IR_OP_ERRORS=<file>, append the op,
    its operand VT types and the exception to file."""
    import json
    import os

    path = os.environ.get("TORCH_DYNAMO_IR_OP_ERRORS")
    if path:
        with open(path, "a") as f:
            row = {
                "op": op.__name__,
                "args": [type(a).__name__ for a in args],
                "exc": type(e).__name__,
                "msg": str(e)[:160],
            }
            f.write(json.dumps(row) + "\n")


_PRIMITIVES = (type(None), bool, int, float, complex, str, bytes)


def _is_exception_type(a: object) -> bool:
    return isinstance(a, type) and issubclass(a, BaseException)


def _storage(obj: object) -> object | None:
    """The plain value a VT keeps its contents in: the value the ops run on."""
    # issubclass: isinstance would realize a lazy VT.
    t = type(obj)
    if issubclass(t, variables.TupleVariable) or t is variables.ListVariable:
        return obj.unbox()  # type: ignore[attr-defined]
    return None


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


def _argument(a: object) -> Any:
    """The value of an op argument at record time."""
    return plain(a.a) if type(a) is Unboxed else a


def plain(a: object) -> Any:
    """The value an op computes on: the storage of a VT (VariableTracker.unbox;
    a lazy VT is realized), or a itself."""
    # issubclass: isinstance would realize a lazy VT.
    if issubclass(type(a), variables.VariableTracker):
        return a.unbox()  # type: ignore[attr-defined]
    return a


@contextlib.contextmanager
def paused(tx: InstructionTranslatorBase) -> Iterator[None]:
    """No nodes while Dynamo itself makes and raises an exception for a slot."""
    outer, tx.ir_builder = tx.ir_builder, IRBuilder(tx)
    try:
        yield
    finally:
        tx.ir_builder = outer


import os as _os


_STRICT = _os.environ.get("TORCH_DYNAMO_IR_STRICT", "1") == "1"


def record(
    tx: InstructionTranslatorBase,
    inputs: list[VariableTracker],
    run: Callable[[], VariableTracker | None],
    graph: RecordGraph,
    store: bool = False,
) -> VariableTracker | None:
    """Run `run` with tx.ir_builder recording into `graph`, and return its
    result. A result of None (a store) has no output node; an exception ends
    the graph with a raise node, and `graph` is filled when it propagates."""
    outer = tx.ir_builder
    builder = tx.ir_builder = IRBuilder(tx, inputs, graph)
    builder.strict = _STRICT
    builder.inlines = outer.inlines
    try:
        out = run()
        if out is not None:
            if store and out is variables.constant.CONSTANT_VARIABLE_NONE:
                # A store's result is None for every value.
                builder.literals.add(id(out))
            builder.output(out)
            graph.sink_builds()
    except MissingNodes as e:
        # The caller runs the slot again, which would write twice.
        if builder.wrote:
            raise AssertionError("Dynamo IR: no nodes after a write") from e
        raise
    except BaseException as e:
        outer.missing = builder.missing
        graph.append(Raise(type(e)))
        raise
    finally:
        tx.ir_builder = outer
    return out
