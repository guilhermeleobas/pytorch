"""The Dynamo IR instructions that are not ops: input, unbox, const, the
guards, output and raise."""

from __future__ import annotations

from typing import Any, ClassVar

from torch._C._dynamo import ir as cir

from .. import variables
from .node import (
    format_literal,
    format_operand,
    lower_operands,
    MissingNodes,
    Node,
    resolve,
)


class Input(Node):
    """An input of the graph, bound before the program runs. A VT input is
    boxed; another argument (an exception type) is not."""

    def __init__(self, name: str, boxed: bool = True) -> None:
        self.name = name
        self.boxed = boxed

    def format(self, names: dict[Node, str]) -> str:
        return f"input({self.name})"


class Unbox(Node):
    """The value a VT holds, the value the ops compute on."""

    def __init__(self, x: Node) -> None:
        self.x = x

    def format(self, names: dict[Node, str]) -> str:
        return f"unbox({names[self.x]})"

    def remap(self, mapping: dict[Node, Any]) -> Node:
        return Unbox(mapping[self.x])

    def lower(self, slots: dict[Node, int], out: int) -> Any:
        return cir.Unbox(out, slots[self.x], variables.VariableTracker)


class Box(Node):
    """The constant VT of a value: an op that takes a VT on a
    value an op made."""

    def __init__(self, x: Node) -> None:
        self.x = x

    def format(self, names: dict[Node, str]) -> str:
        return f"box({names[self.x]})"

    def remap(self, mapping: dict[Node, Any]) -> Node:
        return Box(mapping[self.x])

    def lower(self, slots: dict[Node, int], out: int) -> Any:
        return cir.PyOp(out, [slots[self.x]], [None], _box)


def _box(tx: Any, value: Any) -> Any:
    from .builder import _PRIMITIVES

    if type(value) not in _PRIMITIVES:
        # A list or a tuple an op made: its VT is not a constant.
        raise MissingNodes(f"Dynamo IR: no box for a {type(value).__name__}")
    return variables.ConstantVariable.create(value)


class Mutated(Node):
    """An effect: the VT of x was written. Replay reports it to the tx's side
    effects (SideEffects.mutation), as the slot did while recording."""

    has_value = False

    def __init__(self, x: Node) -> None:
        self.x = x

    def format(self, names: dict[Node, str]) -> str:
        return f"mutated({names[self.x]})"

    def remap(self, mapping: dict[Node, Any]) -> Node:
        return Mutated(mapping[self.x])

    def lower(self, slots: dict[Node, int], out: int) -> Any:
        return cir.Mutated(slots[self.x])


class Const(Node):
    """A primitive or an exception type used as an operand. They are not
    tracked by identity, so each use is a new Const."""

    def __init__(self, value: Any) -> None:
        self.value = value

    def format(self, names: dict[Node, str]) -> str:
        return f"const({format_literal(self.value)})"

    def remap(self, mapping: dict[Node, Any]) -> Node:
        return Const(self.value)

    def lower(self, slots: dict[Node, int], out: int) -> Any:
        return cir.Const(out, self.value)


# A guard does not hold at run time: the graph does not apply.
GuardFailure = cir.GuardFailure


class Guard(Node):
    """A decision a slot made on a traced value. The first operand is a node;
    the others are nodes or literals fixed at compile time."""

    has_value = False
    name: ClassVar[str]

    def __init__(self, *args: object) -> None:
        self.args = args

    def format(self, names: dict[Node, str]) -> str:
        return f"{self.name}({', '.join(format_operand(a, names) for a in self.args)})"

    def remap(self, mapping: dict[Node, Any]) -> Node:
        return type(self)(*resolve(self.args, mapping))

    def lower(self, slots: dict[Node, int], out: int) -> Any:
        operands = lower_operands(self.args, slots)
        if operands is None:
            return None
        return getattr(cir, type(self).__name__)(out, *operands)


class GuardType(Guard):
    name = "guard_type"


class GuardTrue(Guard):
    name = "guard_true"


class GuardFalse(Guard):
    name = "guard_false"


class GuardEq(Guard):
    name = "guard_eq"


class GuardIs(Guard):
    name = "guard_is"


class GuardIsNot(Guard):
    name = "guard_is_not"


class Output(Node):
    """The graph's result. x is a VT when no node made the result (a slot that
    folded it): then the graph cannot be replayed."""

    has_value = False

    def __init__(self, x: object) -> None:
        self.x = x

    def format(self, names: dict[Node, str]) -> str:
        return f"output({format_operand(self.x, names)})"


class Raise(Node):
    """The graph raised exc_type. An op that raises at replay raises before
    this node; a slot that raised itself (a TypeError from dispatch) raises
    here."""

    has_value = False

    def __init__(self, exc_type: type[BaseException]) -> None:
        self.exc_type = exc_type

    def format(self, names: dict[Node, str]) -> str:
        return f"raise {self.exc_type.__name__}()"

    def python_type(self) -> type[BaseException]:
        """The Python exception type: TypeError for ObservedTypeError."""
        from ..exc import observed_exception_map

        for py, observed in observed_exception_map.items():
            if observed is self.exc_type:
                return py
        return self.exc_type

    def lower(self, slots: dict[Node, int], out: int) -> Any:
        return cir.Raise(self.python_type())
