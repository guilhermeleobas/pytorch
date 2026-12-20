"""The Dynamo IR instructions that are not ops: input, unbox, const, the
guards, output and raise."""

from __future__ import annotations

from typing import Any, ClassVar

from .. import variables
from ..utils import istype
from .node import format_literal, format_operand, MissingNodes, Node, resolve


class Input(Node):
    """An input of the graph. replay binds it before the graph runs. A VT
    input is boxed; another argument (an exception type) is not."""

    def __init__(self, name: str, boxed: bool = True) -> None:
        self.name = name
        self.boxed = boxed

    def format(self, names: dict[Node, str]) -> str:
        return f"input({self.name})"

    def run(self, env: dict[Node, Any]) -> Any:
        return env[self]


class Unbox(Node):
    """The value a VT holds, the value the ops compute on."""

    def __init__(self, x: Node) -> None:
        self.x = x

    def format(self, names: dict[Node, str]) -> str:
        return f"unbox({names[self.x]})"

    def run(self, env: dict[Node, Any]) -> Any:
        vt = env[self.x]
        if istype(vt, variables.LazyVariableTracker):
            # The op reads the value, so the lazy VT is realized here.
            vt = vt.realize()
        if istype(vt, variables.TupleVariable):
            return vt.items
        # Every constant VT class keeps its value in .value. issubclass:
        # isinstance would realize a lazy VT.
        if issubclass(type(vt), variables.ConstantVariable):
            return vt.value
        raise MissingNodes(f"Dynamo IR: no unbox for {type(vt).__name__}")

    def remap(self, mapping: dict[Node, Any]) -> Node:
        return Unbox(mapping[self.x])


class Const(Node):
    """A primitive or an exception type used as an operand. They are not
    tracked by identity, so each use is a new Const."""

    def __init__(self, value: Any) -> None:
        self.value = value

    def format(self, names: dict[Node, str]) -> str:
        return f"const({format_literal(self.value)})"

    def run(self, env: dict[Node, Any]) -> Any:
        return self.value

    def remap(self, mapping: dict[Node, Any]) -> Node:
        return Const(self.value)



class GuardFailure(Exception):
    """A guard does not hold at run time: the graph does not apply."""


class Guard(Node):
    """A decision a slot made on a traced value. The first operand is a node;
    the others are nodes or literals fixed at compile time."""

    has_value = False
    name: ClassVar[str]

    def __init__(self, *args: object) -> None:
        self.args = args

    def format(self, names: dict[Node, str]) -> str:
        return f"{self.name}({', '.join(format_operand(a, names) for a in self.args)})"

    def check(self, *values: Any) -> bool:
        raise NotImplementedError

    def run(self, env: dict[Node, Any]) -> None:
        values = resolve(self.args, env)
        if not self.check(*values):
            raise GuardFailure(f"{self.name}{values!r}")

    def remap(self, mapping: dict[Node, Any]) -> Node:
        return type(self)(*resolve(self.args, mapping))



class GuardType(Guard):
    name = "guard_type"

    def check(self, x: Any, t: type) -> bool:
        return type(x) is t


class GuardTrue(Guard):
    name = "guard_true"

    def check(self, x: Any) -> bool:
        return bool(x)


class GuardFalse(Guard):
    name = "guard_false"

    def check(self, x: Any) -> bool:
        return not x


class GuardEq(Guard):
    name = "guard_eq"

    def check(self, x: Any, v: Any) -> bool:
        return type(x) is type(v) and x == v


class GuardIs(Guard):
    name = "guard_is"

    def check(self, x: Any, y: Any) -> bool:
        return x is y


class Output(Node):
    """The graph's result. x is a VT when no node made the result (a slot that
    folded it): then the graph cannot be replayed."""

    has_value = False

    def __init__(self, x: object) -> None:
        self.x = x

    def format(self, names: dict[Node, str]) -> str:
        return f"output({format_operand(self.x, names)})"

    def run(self, env: dict[Node, Any]) -> Any:
        if not isinstance(self.x, Node):
            raise MissingNodes(
                f"Dynamo IR: no node for the output {type(self.x).__name__}"
            )
        return env[self.x]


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

    def run(self, env: dict[Node, Any]) -> None:
        t = self.python_type()
        try:
            exc = t()
        except TypeError:
            exc = t.__new__(t)
        raise exc
