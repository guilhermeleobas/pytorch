"""Dynamo IR nodes. A node is one instruction of a RecordGraph. A node that
makes a value is the value: other nodes hold it as an operand. Each node
prints itself (format) and runs itself (run).

An operand is a node (a value of the graph), a tuple or list of operands, or a
literal: an object fixed at compile time (a type, a function, an Inline str).
"""

from __future__ import annotations

import types
from typing import Any, ClassVar, NoReturn, TYPE_CHECKING

from torch._C._dynamo import ir as cir


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


# Raised on a path that has no IR ops yet.
MissingNodes = cir.MissingNodes


def unsupported(what: str) -> NoReturn:
    raise MissingNodes(f"Dynamo IR: no nodes for {what}")


class Node:
    """One instruction. has_value is False for an instruction with no result
    (a guard, a write, a raising op, the output)."""

    has_value: bool = True
    # The value at replay is a VT: an op reads it through an unbox node.
    boxed: bool = False

    def format(self, names: dict[Node, str]) -> str:
        """The instruction text, with the operands named by names."""
        raise NotImplementedError

    def remap(self, mapping: dict[Node, Any]) -> Node:
        """A copy of this node, with each operand node n replaced by
        mapping[n]. IRBuilder.splice copies a graph with it."""
        raise NotImplementedError

    def lower(self, slots: dict[Node, int], out: int) -> Any:
        """This node as a C++ node (torch._C._dynamo.ir) that reads the values
        of its operands from slots and writes its value to slot out. None if
        it has none: the graph then has no program and is not stored."""
        raise NotImplementedError


def format_literal(a: object) -> str:
    from ..variables.base import VariableTracker

    if isinstance(a, (type, types.BuiltinFunctionType, types.FunctionType)):
        return a.__name__
    if isinstance(a, (types.MethodDescriptorType, types.WrapperDescriptorType)):
        return a.__qualname__
    if isinstance(a, types.CodeType):
        return a.co_qualname
    if issubclass(type(a), VariableTracker):
        # isinstance would realize a lazy VT.
        return type(a).__name__
    text = repr(a)
    return text if len(text) <= 40 else text[:37] + "..."


def format_operand(a: object, names: dict[Node, str]) -> str:
    if isinstance(a, Node):
        return names[a]
    if type(a) in (list, tuple):
        items = ", ".join(format_operand(i, names) for i in a)  # type: ignore[attr-defined]
        if type(a) is list:
            return f"[{items}]"
        return f"({items},)" if len(a) == 1 else f"({items})"  # type: ignore[arg-type]
    return format_literal(a)


def resolve(a: object, env: dict[Node, Any]) -> Any:
    """The run time value of an operand."""
    if isinstance(a, Node):
        return env[a]
    if type(a) in (list, tuple):
        return type(a)(resolve(i, env) for i in a)  # type: ignore[attr-defined]
    return a


def lower_operands(
    args: Sequence[object], slots: dict[Node, int]
) -> tuple[list[int], list[object]] | None:
    """The operands of a C++ node: the slot of each node operand (-1 for a
    literal), and the literals. None if an operand is a node with no slot or
    a list (the items of a tensor_call argument)."""
    indices, literals = [], []
    for a in args:
        if isinstance(a, Node):
            if a not in slots:
                return None
            indices.append(slots[a])
            literals.append(None)
        elif type(a) in (list, tuple):
            return None
        else:
            indices.append(-1)
            literals.append(a)
    return indices, literals


class Unboxed:
    """ir.unbox(a): an argument of an op, the storage of the VT a. Not the
    storage itself: the builder finds the node of a by its identity, and
    Python shares small ints. A value that is not a VT stays as it is."""

    __slots__ = ("a",)

    def __init__(self, a: object) -> None:
        self.a = a


class _OpMeta(type):
    def __call__(cls, tx: Any, *args: Any, **kwargs: Any) -> Any:
        """op(tx, *args): compute the op on the args, record it with
        tx.ir_builder and give the result (IRBuilder.call)."""
        return tx.ir_builder.call(cls, args, kwargs)

    def node(cls, *args: object, **kwargs: object) -> Any:
        """A node of this op on the operands: no compute, no record."""
        return super().__call__(*args, **kwargs)


class OpNode(Node, metaclass=_OpMeta):
    """`fn(tx, *args, **kwargs)` on the values of the operands. @op makes a
    subclass for each op, with fn and name. ir.tuple_len(tx, t) computes and
    records; ir.tuple_len.node(t) only makes the node."""

    fn: ClassVar[Callable[..., Any]]
    name: ClassVar[str]
    # Only makes a source or a VT: RecordGraph.sink_builds moves it to the end.
    build: ClassVar[bool]

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.args = args
        self.kwargs = kwargs
        self.has_value = True

    def format(self, names: dict[Node, str]) -> str:
        args = [format_operand(a, names) for a in self.args]
        args += [f"{k}={format_operand(v, names)}" for k, v in self.kwargs.items()]
        return f"{self.name}({', '.join(args)})"

    def lower(self, slots: dict[Node, int], out: int) -> Any:
        operands = lower_operands(self.args, slots)
        if self.kwargs or operands is None:
            return None
        node = cir.CallOp if isinstance(self.fn, cir.COp) else cir.PyOp
        return node(out, *operands, self.fn)

    def remap(self, mapping: dict[Node, Any]) -> Node:
        kwargs = {k: resolve(v, mapping) for k, v in self.kwargs.items()}
        node = type(self).node(*resolve(self.args, mapping), **kwargs)
        node.has_value = self.has_value
        node.boxed = self.boxed
        return node


def op(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    build: bool = False,
) -> Any:
    """@op or @op(name=...): make fn an OpNode subclass. fn takes the tx first,
    and gives a value, or None for a write. ir.tuple_len(tx, ir.unbox(t))
    computes and records it; ir.tuple_len.fn(tx, t) only computes. An op gets
    each argument as the call gives it: ir.unbox(vt) is the storage of vt, and
    vt is the VT itself (the value a write stores in a list). fn can be a C op
    (cir.COp): record time calls it, and replay runs it in a CallOp node."""

    def make(f: Callable[..., Any]) -> type[OpNode]:
        n = name or (f.name if isinstance(f, cir.COp) else f.__name__)
        cls_name = "".join(p.capitalize() for p in n.split("_"))
        ns = {
            "fn": staticmethod(f),
            "name": n,
            "build": build,
            "__doc__": f.__doc__,
        }
        return _OpMeta(cls_name, (OpNode,), ns)

    return make if fn is None else make(fn)


def operands(node: Node) -> list[Node]:
    found: list[Node] = []

    def visit(a: Any) -> None:
        if isinstance(a, Node):
            found.append(a)
        elif type(a) in (list, tuple):
            for i in a:
                visit(i)

    for attr in ("args", "nodes"):
        for a in getattr(node, attr, ()):
            visit(a)
    for attr in ("x", "y"):
        visit(getattr(node, attr, None))
    for v in getattr(node, "kwargs", {}).values():
        visit(v)
    return found
