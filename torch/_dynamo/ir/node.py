"""Dynamo IR nodes. A node is one instruction of a RecordGraph. A node that
makes a value is the value: other nodes hold it as an operand. Each node
prints itself (format) and runs itself (run).

An operand is a node (a value of the graph), a tuple or list of operands, or a
literal: an object fixed at compile time (a type, a function, an Inline str).
"""

from __future__ import annotations

import types
from typing import Any, ClassVar, NoReturn, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable


class MissingNodes(AssertionError):
    """Raised on a path that has no IR ops yet."""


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

    def run(self, env: dict[Node, Any]) -> Any:
        """Compute this node from the values of its operands in env."""
        raise NotImplementedError

    def remap(self, mapping: dict[Node, Any]) -> Node:
        """A copy of this node, with each operand node n replaced by
        mapping[n]. IRBuilder.splice copies a graph with it."""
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


class _OpMeta(type):
    def __call__(cls, tx: Any, *args: Any, **kwargs: Any) -> Any:
        """op(tx, *args): compute the op on the args, record it with
        tx.ir_builder and give the result (IRBuilder.call)."""
        return tx.ir_builder.call(cls, args, kwargs)

    def node(cls, *args: object, **kwargs: object) -> Any:
        """A node of this op on the operands: no compute, no record."""
        return super().__call__(*args, **kwargs)


class OpNode(Node, metaclass=_OpMeta):
    """`fn(*args, **kwargs)` on the values of the operands. @op makes a
    subclass for each op, with fn and name. ir.tuple_len(tx, t) computes and
    records; ir.tuple_len.node(t) only makes the node."""

    fn: ClassVar[Callable[..., Any]]
    name: ClassVar[str]

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.args = args
        self.kwargs = kwargs
        self.has_value = True

    def format(self, names: dict[Node, str]) -> str:
        args = [format_operand(a, names) for a in self.args]
        args += [f"{k}={format_operand(v, names)}" for k, v in self.kwargs.items()]
        return f"{self.name}({', '.join(args)})"

    def run(self, env: dict[Node, Any]) -> Any:
        kwargs = {k: resolve(v, env) for k, v in self.kwargs.items()}
        return self.fn(*resolve(self.args, env), **kwargs)

    def remap(self, mapping: dict[Node, Any]) -> Node:
        kwargs = {k: resolve(v, mapping) for k, v in self.kwargs.items()}
        node = type(self).node(*resolve(self.args, mapping), **kwargs)
        node.has_value = self.has_value
        node.boxed = self.boxed
        return node


def op(fn: Callable[..., Any] | None = None, *, name: str | None = None) -> Any:
    """@op or @op(name=...): make fn an OpNode subclass. fn gives a value, or
    None for a write. ir.tuple_len(tx, t) computes and records it;
    ir.tuple_len.fn(t) only computes."""

    def make(f: Callable[..., Any]) -> type[OpNode]:
        n = name or f.__name__
        cls_name = "".join(p.capitalize() for p in n.split("_"))
        return _OpMeta(
            cls_name,
            (OpNode,),
            {"fn": staticmethod(f), "name": n, "__doc__": f.__doc__},
        )

    return make if fn is None else make(fn)
