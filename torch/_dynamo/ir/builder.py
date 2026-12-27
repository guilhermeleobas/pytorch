"""IRBuilder: records the IR nodes of a bytecode instruction into a
RecordGraph (recordgraph.py) while the instruction runs."""

from __future__ import annotations

import collections
import contextlib
import os
import types
from types import NoneType
from typing import Any, TYPE_CHECKING

from torch._C._dynamo import ir as cir

from .. import config, variables
from ..exc import raise_observed_exception, TorchDynamoException
from .instruction import (
    Box,
    Call,
    Const,
    Guard,
    GuardEq,
    GuardFalse,
    GuardIs,
    GuardIsNot,
    GuardTrue,
    GuardType,
    Input,
    leaf,
    Output,
    Raise,
    Unbox,
)
from .node import _PRIMITIVES, MissingNodes, Node, operands, raise_missing, TX, Unboxed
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
        inputs: Sequence[VariableTracker] = (),
        graph: RecordGraph | None = None,
    ) -> None:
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
        self.typed: set[Node] = set()
        # The unbox node of each boxed node, made on its first read.
        self.unboxed: dict[Node, Node] = {}
        # The box node of each node that is not boxed.
        self.boxes: dict[Node, Node] = {}
        # Lazy inputs, bound to their VT when the slot realizes them.
        self.lazy: list[tuple[VariableTracker, Node]] = []
        # Strict: a VT with no node is not turned into a constant, because
        # code with no node made it from values the graph does not
        # compute. Only the VTs in literals (IRBuilder.literal) are.
        self.strict = False
        # Record in the frames that the slot inlines too (a user
        # __getattribute__): they share this builder.
        self.inlines = False
        # The recording started at a bytecode: the whole handler runs under it,
        # with code that knows nothing of the recording. See start_at_bytecode.
        self.at_bytecode = False
        # The last AttributeError is for a name that the nodes show is missing.
        self.missing = False
        # A call reported a write. The next call is the write.
        self.writing = False
        # A call wrote to a VT: the slot cannot run again.
        self.wrote = False
        self.stopped = False
        self.literals: set[int] = set()
        for i, vt in enumerate(inputs):
            source = getattr(vt, "source", None)
            self.input(source.name if source is not None else f"stack[{i}]", vt)

    def start_at_bytecode(self) -> None:
        """The handler can change state before the recording fails (it moves an
        iterator forward), so it must not run twice: with wrote set, the
        recording stops where it would fail, and the handler goes on."""
        self.at_bytecode = self.wrote = self.enabled

    def input(self, name: str, vt: VariableTracker) -> Node:
        # issubclass: isinstance would realize a lazy VT.
        node = Input(name, issubclass(type(vt), variables.VariableTracker))
        self.graph.append(node)
        first = self.lookup(vt)
        if first is not None:
            # The same object in two inputs (x + x): the calls use the first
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
            # A VT made around the storage of another has its node.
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
        """The operand of a call on the argument a: for unbox(vt), the node of
        its storage; for a VT, its node, or a box node on the node of its
        value."""
        if type(a) is Unboxed:
            self.guard_result(a.a)
            return self.unbox(self.source(a.a))
        node = self.source(a)
        if not issubclass(type(a), variables.VariableTracker):
            return node
        if not isinstance(node, Node):
            raise_missing(f"Dynamo IR: no node for the stored {type(a).__name__}")
        return self._boxed(node)

    def _boxed(self, node: Node) -> Node:
        if node.boxed:
            return node
        box = self.boxes.get(node)
        if box is None:
            box = self.boxes[node] = Box(node)
            self.graph.append(box)
        return box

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
                if isinstance(self.lookup(x), Call):
                    self.guard_result(x)
                    return self.literal(out)
        return self.fold(args, out)

    def guard_result(self, vt: object) -> None:
        """Guard the Python type of vt, the result of a call: the next slot was
        picked by it. The type of an input is in the @m_cached key."""
        node = self.lookup(vt)
        if not isinstance(node, Call) or not node.boxed or node in self.typed:
            return
        self.typed.add(node)
        self.graph.append(GuardType(node, vt.python_type()))  # type: ignore[attr-defined]

    def pin(self, vt: VariableTracker) -> None:
        """The code uses the value of vt at compile time (an attribute name)."""
        if not (self.inlines or self.at_bytecode) or id(vt) in self.literals:
            return
        if self.lookup(vt) is None:
            return self.raise_missing(f"a {type(vt).__name__} no call made")
        self.guard(GuardEq, vt, plain(vt))

    def branch(self, vt: VariableTracker) -> None:
        """An inlined frame jumps on vt."""
        if not self.inlines or id(vt) in self.literals:
            return
        self.guard_result(vt)
        node = self.unbox(self.lookup(vt))
        if node is None or type(value := plain(vt)) not in _PRIMITIVES:
            return self.raise_missing(f"a jump on a {type(vt).__name__}")
        self.graph.append((GuardTrue if value else GuardFalse)(node))

    def guard_branch(self, vt: VariableTracker, value: bool) -> None:
        node = self.unbox(self.source(vt))
        if isinstance(node, Node):
            self.graph.append((GuardTrue if value else GuardFalse)(node))

    def effect(self, what: str) -> None:
        """An inlined frame or a bytecode handler is about to do what has no
        node. Stop recording before it."""
        if self.inlines or self.at_bytecode:
            self.raise_missing(what)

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
            raise_missing(f"Dynamo IR: a {type(a).__name__} no call made")
        if issubclass(type(a), variables.SliceVariable) and any(
            self.lookup(i) is not None
            for i in a.items  # type: ignore[attr-defined]
        ):
            # A slice literal would fix values the graph computes.
            raise_missing("Dynamo IR: a slice of values with nodes")
        # A constant VT no call made: its value.
        a = plain(a)
        if type(a) in _PRIMITIVES or _is_exception_type(a):
            node = Const(a)
            self.graph.append(node)
            return node
        if type(a) in (list, tuple):
            # The items of a tensor_call argument.
            return type(a)(self.source(i) for i in a)  # type: ignore[attr-defined]
        return a

    def _append(self, node: Node, out: Any) -> Any:
        """Append node, with out as its value unless it is None. Gives the
        value to use: a new VT in place of a shared constant VT."""
        node.has_value = out is not None
        if out is not None and type(out) not in _PRIMITIVES:
            out = _unshared(out)
            self._bind(out, node)
        self.graph.append(node)
        return out

    def has_nodes(self, inputs: Sequence[object]) -> bool:
        """Each VT that a call takes has a node or is a literal. If not, nothing
        checks its type, also when no node reads it: the recording stops."""
        for vt in inputs:
            if (
                self.strict
                and issubclass(type(vt), variables.VariableTracker)
                and self.lookup(vt) is None
                and id(vt) not in self.literals
            ):
                # Not raise_missing(): the call has run, so do not run it again.
                self.stop()
                return False
        return True

    def guard_class(self, vt: VariableTracker) -> None:
        """Guard the class of a user object the graph computes. The class of an
        input is in the @m_cached key."""
        node = self.lookup(vt)
        if node is None or isinstance(node, Input) or node in self.guarded_classes:
            return
        self.guarded_classes.add(node)
        cls = vt.python_type()
        self.graph.append(GuardType(node, cls, cir.type_version(cls)))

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
        self.wrote |= any(isinstance(n, Call) and n.writes for n in graph.nodes)
        if not self.has_nodes(inputs):
            return out
        for vt in inputs:
            # The graph is for the class in its key.
            if issubclass(type(vt), variables.UserDefinedObjectVariable):
                self.guard_class(vt)
            else:
                self.guard_result(vt)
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
            elif isinstance(node, Box):
                mapping[node] = self._boxed(mapping[node.x])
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
                if isinstance(node, Call) and isinstance(copy, Call):
                    # An operand the call takes as a VT: the outer node may be
                    # a value, where the inner one was an input.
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
        tx: InstructionTranslatorBase,
        fn: Callable[..., Any],
        args: Sequence[object],
        kwargs: dict[str, object],
        writes: bool = False,
    ) -> Any:
        """ir.call: run the leaf fn on args and record it. It can give a VT or
        None, and a Dynamo leaf raises its own exceptions. writes: fn writes to
        a VT and reports it to SideEffects."""
        from . import leaves

        args, names = (*args, *kwargs.values()), tuple(kwargs)
        node = None
        if self.enabled:
            try:
                node_args = [TX if a is tx else self.operand(a) for a in args]
                node = Call(fn, *node_args, names=names, writes=writes)
            except MissingNodes:
                if not self.wrote:
                    raise
                self.stop()
        if self.writing:
            self.wrote = self.enabled
        if writes:
            if self.inlines:
                self.effect(f"a write by {fn.__qualname__}")
            if fn is leaves.record_write:
                self.writing = True
            else:
                self.wrote = self.enabled
        values = [_argument(a) for a in args]
        try:
            result = leaf(fn, None, names)(tx, *values)
        except Exception as e:
            if node is not None:
                self._append(node, None)
            # A dict function runs the __eq__ of its keys, which can raise.
            if (
                isinstance(fn, types.FunctionType)
                or fn is variables.hashable.HashableTracker
                or isinstance(e, TorchDynamoException)
            ):
                raise
            raise_observed_exception(type(e), tx, args=exception_args(e))
        if node is not None and _returns_none(fn):
            self._append(node, None)
            return None
        finds = isinstance(fn, types.FunctionType) or fn is dict.get
        if node is not None and result is None and finds:
            # fn found nothing (a dict of VTs has no None): the slot goes another
            # way.
            self.graph.append(node)
            self.graph.append(GuardIs(node, None))
            return None
        is_vt = issubclass(type(result), variables.VariableTracker)
        out = as_result(fn, result)
        if node is None or result is NotImplemented:
            return out
        node.boxed = is_vt
        out = self._append(node, out)
        if is_vt and finds:
            self.graph.append(GuardIsNot(node, None))
        return out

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

    def raise_missing(self, what: str) -> None:
        """The slot is about to do what has no nodes. It runs again with no
        recording or, after a write, goes on with none."""
        if self.wrote:
            self.stop()
        elif self.enabled:
            raise_missing(what)

    def stop(self) -> None:
        """Record no more, and do not store the graph."""
        self.enabled = self.inlines = self.at_bytecode = False
        self.stopped = True

    def output(self, vt: VariableTracker) -> None:
        node = self.lookup(vt)
        if node is None and id(vt) in self.literals:
            node = self.source(vt)
        self.graph.append(Output(node if node is not None else vt))


def _is_exception_type(a: object) -> bool:
    return isinstance(a, type) and issubclass(a, BaseException)


def _storage(obj: object) -> object | None:
    """The plain value a VT keeps its contents in: the value the calls run on."""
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


def _returns_none(fn: Any) -> bool:
    """fn is a Dynamo leaf with no result (record_write): None is not a miss."""
    return isinstance(fn, types.FunctionType) and fn.__annotations__.get(
        "return", ""
    ) in (None, "None")


VALUES = frozenset((bool, int, float, complex, str, bytes))


def as_result(fn: Any, result: Any) -> Any:
    """What ir.call gives for the result of fn: a VT, or a storage (the items of
    a list, a slice, a hashed key) that is the operand of another call. None is no
    result for a Dynamo leaf."""
    if issubclass(type(result), variables.VariableTracker):
        return result
    if fn is variables.hashable.HashableTracker or (result is None and fn is dict.get):
        return result
    if type(result) in (list, slice, dict, collections.OrderedDict):
        return result
    if type(result) is tuple and getattr(fn, "__objclass__", None) is tuple:
        return result
    if isinstance(fn, types.FunctionType) and type(result) not in VALUES:
        return result
    return variables.ConstantVariable.create(result)


def exception_args(e: Exception) -> list[Any]:
    """The args of e, for an observed exception: a KeyError has the hashed key."""
    hashed = variables.hashable.HashableTracker
    return [a.vt if type(a) is hashed else a for a in e.args]


def _argument(a: object) -> Any:
    """The value of a call argument at record time."""
    return plain(a.a) if type(a) is Unboxed else a


def plain(a: object) -> Any:
    """The value a call computes on: the storage of a VT (VariableTracker.unbox;
    a lazy VT is realized), or a itself."""
    # issubclass: isinstance would realize a lazy VT.
    if issubclass(type(a), variables.VariableTracker):
        return a.unbox()  # type: ignore[attr-defined]
    return a


@contextlib.contextmanager
def paused(tx: InstructionTranslatorBase) -> Iterator[None]:
    """No nodes while Dynamo itself makes and raises an exception for a slot."""
    outer, tx.ir_builder = tx.ir_builder, IRBuilder()
    try:
        yield
    finally:
        tx.ir_builder = outer


_STRICT = os.environ.get("TORCH_DYNAMO_IR_STRICT", "1") == "1"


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
    builder = tx.ir_builder = IRBuilder(inputs, graph)
    builder.strict = _STRICT
    builder.inlines = outer.inlines
    try:
        out = run()
        if builder.stopped:
            # An output that no node made: the graph is not stored.
            graph.append(Output(out))
        elif out is not None:
            builder.output(out)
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
        if builder.stopped and outer.enabled:
            # The graph has not all of the writes.
            outer.stop()
    return out
