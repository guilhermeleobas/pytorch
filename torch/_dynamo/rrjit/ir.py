"""The Dynamo IR: the nodes of a graph, and their C++ version.

    v0 = input(tx)
    v1 = input(a0)
    v2 = input(a1)
    v3 = unbox(v1)
    v4 = unbox(v2)
    v5 = call(add, v3, v4)
    v6 = box(v5)
         guard_type(v5, int)
         output(v6)

A node that makes a value is the value: other nodes hold it as an operand. An
operand is a node, or a literal: an object fixed when the graph was recorded.
RecordGraph.compile() gives the C++ Program (torch/csrc/dynamo/ir), which runs the
nodes in order.
"""

from __future__ import annotations

import types
from typing import Any, ClassVar, TYPE_CHECKING

from torch._C._dynamo import ir as cir


if TYPE_CHECKING:
    from collections.abc import Callable


# A replay raises it if the graph does not apply. It has written nothing then.
GuardFailure = cir.GuardFailure
# The same, after a node that may write: the slot cannot run again.
LateGuardFailure = cir.LateGuardFailure


def _format(a: object, names: dict[Node, str]) -> str:
    if isinstance(a, Node):
        return names[a]
    if isinstance(a, (types.MethodDescriptorType, types.WrapperDescriptorType)):
        return a.__qualname__
    if isinstance(a, (type, types.BuiltinFunctionType, types.FunctionType)):
        return a.__name__
    text = repr(a)
    return text if len(text) <= 40 else text[:37] + "..."


class Node:
    """One instruction. A guard and the output have no value."""

    has_value: ClassVar[bool] = True
    # The slot catches an exception of this node: the graph does not apply then.
    in_try: bool = False
    # This node, or one before it, may write.
    written: bool = False
    # Where a guard that fails goes on: the first node of another path.
    on_fail: Node | None = None

    def __init__(self, *args: object) -> None:
        self.args = args

    def format(self, names: dict[Node, str]) -> str:
        raise NotImplementedError

    def operands(self, names: dict[Node, str]) -> str:
        return ", ".join(_format(a, names) for a in self.args)

    def lower(self, slots: dict[Node, int], out: int) -> cir.Node:
        """This node in C++. It reads the values of its operands from slots, and
        writes its value to slot out."""
        raise NotImplementedError

    def lower_operands(self, slots: dict[Node, int]) -> tuple[list[int], list[object]]:
        """The slot of each operand, -1 for a literal, and the literals."""
        indices = [slots[a] if isinstance(a, Node) else -1 for a in self.args]
        return indices, [None if isinstance(a, Node) else a for a in self.args]


class Input(Node):
    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name

    def format(self, names: dict[Node, str]) -> str:
        return f"input({self.name})"


class Const(Node):
    def format(self, names: dict[Node, str]) -> str:
        return f"const({self.operands(names)})"

    def lower(self, slots: dict[Node, int], out: int) -> cir.Node:
        return cir.Const(out, *self.args)


class Unbox(Node):
    """x.unbox(): the value that the VariableTracker x holds."""

    def format(self, names: dict[Node, str]) -> str:
        return f"unbox({self.operands(names)})"

    def lower(self, slots: dict[Node, int], out: int) -> cir.Node:
        from ..variables.base import VariableTracker

        (x,), _ = self.lower_operands(slots)
        return cir.Unbox(out, x, VariableTracker)


class Call(Node):
    """fn(*args), the instruction that computes. names: the last args are keyword
    arguments with these names."""

    def __init__(
        self, fn: Callable[..., Any], *args: object, names: tuple[str, ...] = ()
    ) -> None:
        super().__init__(*args)
        self.fn = fn
        self.names = names

    def format(self, names: dict[Node, str]) -> str:
        args = [_format(a, names) for a in self.args]
        for i, name in enumerate(self.names, len(args) - len(self.names)):
            args[i] = f"{name}={args[i]}"
        return f"call({', '.join([_format(self.fn, names), *args])})"

    def lower(self, slots: dict[Node, int], out: int) -> cir.Node:
        return cir.Call(out, *self.lower_operands(slots), self.fn, self.names)


class Box(Call):
    """The constant VariableTracker of a value. fn is ConstantVariable.create."""

    def format(self, names: dict[Node, str]) -> str:
        return f"box({self.operands(names)})"


class BuildSequence(Node):
    """A new tuple or list."""

    def __init__(self, kind: type, *args: object) -> None:
        super().__init__(*args)
        self.kind = kind

    def format(self, names: dict[Node, str]) -> str:
        return f"{self.kind.__name__}({self.operands(names)})"

    def lower(self, slots: dict[Node, int], out: int) -> cir.Node:
        return cir.BuildSequence(out, *self.lower_operands(slots), self.kind is list)


class Guard(Node):
    """A decision that the slot made on a value."""

    has_value = False
    name: ClassVar[str]

    def format(self, names: dict[Node, str]) -> str:
        return f"{self.name}({self.operands(names)})"

    def lower(self, slots: dict[Node, int], out: int) -> cir.Node:
        return getattr(cir, type(self).__name__)(out, *self.lower_operands(slots))


class GuardTrue(Guard):
    name = "guard_true"


class GuardFalse(Guard):
    name = "guard_false"


class GuardIs(Guard):
    name = "guard_is"


class GuardIsNot(Guard):
    name = "guard_is_not"


class GuardType(Guard):
    """type(x) is cls."""

    name = "guard_type"


class Output(Node):
    has_value = False

    def format(self, names: dict[Node, str]) -> str:
        return f"output({self.operands(names)})"

    def lower(self, slots: dict[Node, int], out: int) -> cir.Node:
        return cir.End(slots[self.args[0]])  # type: ignore[index]


class Raised(Node):
    """The end of a path whose last node raises. A replay that gets here does not
    follow the path."""

    has_value = False

    def format(self, names: dict[Node, str]) -> str:
        return "raised"

    def lower(self, slots: dict[Node, int], out: int) -> cir.Node:
        return cir.End(-1)


class RecordGraph:
    """The nodes of a slot. They run in order up to an output, and a guard that
    fails goes to its on_fail."""

    def __init__(self) -> None:
        self.nodes: list[Node] = []

    def append(self, node: Node) -> Node:
        self.nodes.append(node)
        return node

    def compile(self) -> cir.Program:
        """program(*inputs) runs the nodes."""
        slots: dict[Node, int] = {}
        nodes = [n for n in self.nodes if not isinstance(n, Input)]
        index = {node: i for i, node in enumerate(nodes)}
        for node in self.nodes:
            if node.has_value:
                slots[node] = len(slots)
        lowered = []
        for node in nodes:
            cpp = node.lower(slots, slots.get(node, -1))
            cpp.in_try = node.in_try
            cpp.written = node.written
            cpp.on_fail = -1 if node.on_fail is None else index[node.on_fail]
            lowered.append(cpp)
        return cir.Program(len(self.nodes) - len(nodes), len(slots), lowered)

    def __str__(self) -> str:
        names: dict[Node, str] = {}
        targets = [n.on_fail for n in self.nodes if n.on_fail is not None]
        labels = {node: f"L{i}" for i, node in enumerate(targets, 1)}
        lines = []
        for node in self.nodes:
            text = node.format(names) + (" in try" if node.in_try else "")
            if node.on_fail is not None:
                text += f" else {labels[node.on_fail]}"
            if node in labels:
                lines.append(f"{labels[node]}:")
            if node.has_value:
                names[node] = f"v{len(names)}"
                lines.append(f"{names[node]} = {text}")
            else:
                lines.append(f"     {text}")
        return "\n".join(lines)
