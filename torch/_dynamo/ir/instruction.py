"""The Dynamo IR instructions: input, const, unbox, box, call, the guards,
output and raise."""

from __future__ import annotations

import functools
import types
from typing import Any, ClassVar, TYPE_CHECKING

from torch._C._dynamo import ir as cir

from .. import variables
from .node import (
    _PRIMITIVES,
    format_literal,
    format_operand,
    lower_operands,
    MissingNodes,
    Node,
    resolve,
)


if TYPE_CHECKING:
    from collections.abc import Callable


class Input(Node):
    """An input of the graph, bound before the program runs. A VT input is
    boxed; another argument (an exception type) is not."""

    def __init__(self, name: str, boxed: bool = True) -> None:
        self.name = name
        self.boxed = boxed

    def format(self, names: dict[Node, str]) -> str:
        return f"input({self.name})"


class Call(Node):
    """fn(*args), the one instruction that computes. fn is a function of
    CPython (int.__add__), or a Python function of Dynamo, which gets the tx
    first. writes: fn writes to a VT."""

    def __init__(
        self, fn: Callable[..., Any], *args: object, writes: bool = False
    ) -> None:
        self.fn = fn
        self.args = args
        self.writes = writes

    def format(self, names: dict[Node, str]) -> str:
        args = [format_operand(a, names) for a in self.args]
        return f"call({', '.join([self.fn.__qualname__, *args])})"

    def remap(self, mapping: dict[Node, Any]) -> Node:
        node = Call(self.fn, *resolve(self.args, mapping), writes=self.writes)
        node.boxed, node.has_value = self.boxed, self.has_value
        return node

    def lower(self, slots: dict[Node, int], out: int) -> Any:
        operands = lower_operands(self.args, slots)
        return operands and cir.Call(out, *operands, leaf(self.fn))


@functools.cache
def leaf(fn: Callable[..., Any]) -> Callable[..., Any]:
    """fn as a function of (tx, *args) that records no nodes: a dict calls the
    __eq__ of its keys, which run slots."""
    from .builder import paused

    of_dynamo = isinstance(fn, types.FunctionType)

    @functools.wraps(fn)
    def run(tx: Any, *args: Any) -> Any:
        if of_dynamo:
            args = (tx, *args)
        if tx is None or not tx.ir_builder.enabled:
            return fn(*args)
        with paused(tx):
            return fn(*args)

    return run


class Unbox(Node):
    """The value a VT holds, the value a call computes on."""

    def __init__(self, x: Node) -> None:
        self.x = x

    def format(self, names: dict[Node, str]) -> str:
        return f"unbox({names[self.x]})"

    def remap(self, mapping: dict[Node, Any]) -> Node:
        return Unbox(mapping[self.x])

    def lower(self, slots: dict[Node, int], out: int) -> Any:
        return cir.Unbox(out, slots[self.x], variables.VariableTracker)


class Box(Node):
    """The constant VT of a value: a call that takes a VT on
    a value a call made."""

    boxed = True

    def __init__(self, x: Node) -> None:
        self.x = x

    def format(self, names: dict[Node, str]) -> str:
        return f"box({names[self.x]})"

    def remap(self, mapping: dict[Node, Any]) -> Node:
        return Box(mapping[self.x])

    def lower(self, slots: dict[Node, int], out: int) -> Any:
        return cir.Call(out, [slots[self.x]], [None], _box)


def _box(tx: Any, value: Any) -> Any:
    if type(value) not in _PRIMITIVES:
        # A list or a tuple a call made: its VT is not a constant.
        raise MissingNodes(f"Dynamo IR: no box for a {type(value).__name__}")
    return variables.ConstantVariable.create(value)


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
    """The graph raised exc_type. A call that raises at replay raises before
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
