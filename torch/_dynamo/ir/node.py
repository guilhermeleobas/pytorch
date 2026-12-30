"""Dynamo IR nodes. A node is one instruction of a RecordGraph. A node that
makes a value is the value: other nodes hold it as an operand. Each node
prints itself (format) and runs itself (run).

An operand is a node (a value of the graph) or a literal: an object fixed at
compile time (a type, a function, an Inline str).
"""

from __future__ import annotations

import types
from typing import Any, NoReturn, TYPE_CHECKING

from torch._C._dynamo import ir as cir


if TYPE_CHECKING:
    from collections.abc import Sequence


_PRIMITIVES = (type(None), bool, int, float, complex, str, bytes)


class MissingNodes(AssertionError):
    """Raised on a path that has no nodes."""


def raise_missing(what: str) -> NoReturn:
    raise MissingNodes(f"Dynamo IR: no nodes for {what}")


class Node:
    """One instruction. has_value is False for an instruction with no result
    (a guard, a raising call, the output)."""

    has_value: bool = True
    # The value at replay is a VT: a call gets its value through an unbox node.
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

    functions = (types.BuiltinFunctionType, types.FunctionType, cir.CachedFn)
    if isinstance(a, (type, *functions)):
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
    return format_literal(a)


def resolve(a: object, env: dict[Node, Any]) -> Any:
    """The run time value of an operand."""
    return env[a] if isinstance(a, Node) else a


def lower_operands(
    args: Sequence[object], slots: dict[Node, int]
) -> tuple[list[int], list[object]] | None:
    """The operands of a C++ node: the slot of each node operand (-1 for a
    literal), and the literals. None if an operand is a node with no slot."""
    indices, literals = [], []
    for a in args:
        if isinstance(a, Node):
            if a not in slots:
                return None
            indices.append(slots[a])
            literals.append(None)
        else:
            indices.append(-1)
            literals.append(a)
    return indices, literals


class _Tx:
    def __repr__(self) -> str:
        return "tx"


# The operand for the tx: each replay has its own.
TX = _Tx()


class Unboxed:
    """ir.unbox(a): an argument of ir.call, the storage of the VT a. Not the
    storage itself: the builder finds the node of a by its identity, and
    Python shares small ints. A value that is not a VT stays as it is."""

    __slots__ = ("a",)

    def __init__(self, a: object) -> None:
        self.a = a


def operands(node: Node) -> list[Node]:
    args = (*getattr(node, "args", ()), getattr(node, "x", None))
    return [a for a in args if isinstance(a, Node)]
