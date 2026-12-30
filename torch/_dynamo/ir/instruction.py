"""The Dynamo IR instructions: input, const, unbox, box, call, scan, the
guards, output and raise."""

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
    TX,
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
    """fn(*args), the one instruction that computes. names: the last args are
    keyword arguments with these names."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *args: object,
        names: tuple[str, ...] = (),
    ) -> None:
        self.fn = fn
        self.args = args
        self.names = names

    def format(self, names: dict[Node, str]) -> str:
        args = [format_operand(a, names) for a in self.args]
        for i, name in enumerate(self.names, len(args) - len(self.names)):
            args[i] = f"{name}={args[i]}"
        return f"call({', '.join([self.fn.__qualname__, *args])})"

    def remap(self, mapping: dict[Node, Any]) -> Node:
        args = [resolve(a, mapping) for a in self.args]
        node = type(self)(self.fn, *args, names=self.names)
        node.boxed, node.has_value = self.boxed, self.has_value
        return node

    def lower(self, slots: dict[Node, int], out: int) -> Any:
        operands = lower_operands(self.args, slots)
        tx_at = next((i for i, a in enumerate(self.args) if a is TX), None)
        return operands and cir.Call(out, *operands, leaf(self.fn, tx_at, self.names))


@functools.cache
def leaf(
    fn: Callable[..., Any], tx_at: int | None = None, names: tuple[str, ...] = ()
) -> Callable[..., Any]:
    """fn as a function of (tx, *args). tx_at: the index of TX in args. names:
    see Call. A method of a VT gets its VT realized, as in a slot."""
    params = getattr(getattr(fn, "__code__", None), "co_varnames", ())
    is_method = isinstance(fn, types.MethodType) or params[:1] == ("self",)

    @functools.wraps(fn)
    def run(tx: Any, *args: Any) -> Any:
        if tx_at is not None:
            args = (*args[:tx_at], tx, *args[tx_at + 1 :])
        if is_method and issubclass(type(args[0]), variables.VariableTracker):
            args = (args[0].realize(), *args[1:])
        kwargs = {}
        if names:
            kwargs = dict(zip(names, args[-len(names) :]))
            args = args[: -len(names)]
        return fn(*args, **kwargs)

    return run


class Scan(Call):
    """ir.experimental.scan. args: the body, the tx, the first carry, the items and
    what else the body reads. It is a call of the loop, and prints the graphs of the
    body, which are those that its @m_cached has so far."""

    _printing: ClassVar[set[Any]] = set()

    def format(self, names: dict[Node, str]) -> str:
        body: Any = self.args[0]
        init, xs, *consts = (format_operand(a, names) for a in self.args[2:])
        args = [format_literal(body), f"init={init}", f"xs={xs}", *consts]
        text = f"scan({', '.join(args)})"
        if body in self._printing:
            # The body has the same loop in it.
            return text
        self._printing.add(body)
        try:
            lines: list[str] = []
            for key, graphs in body.cache.items():
                types = ", ".join(getattr(t, "__name__", repr(t)) for t in key)
                for graph in filter(None, graphs):
                    lines.append(f"  ({types}):")
                    lines += [f"    {line}" for line in str(graph).splitlines()]
            return "\n".join([f"{text} {{", *lines, "}"])
        finally:
            self._printing.remove(body)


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
    """A primitive, an exception type or a VT that is the same for every input
    value."""

    def __init__(self, value: Any) -> None:
        self.value = value
        # issubclass: isinstance would realize a lazy VT.
        self.boxed = issubclass(type(value), variables.VariableTracker)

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
        return type(self)(*(resolve(a, mapping) for a in self.args))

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


class GuardType(Guard):
    """guard_type(vt, cls): the Python type of vt is cls. With a third operand,
    its type_version: cls has not changed since the recording."""

    name = "guard_type"

    def lower(self, slots: dict[Node, int], out: int) -> Any:
        operands = lower_operands(self.args, slots)
        return operands and cir.Call(out, *operands, _guard_type)


def _guard_type(tx: Any, vt: Any, cls: type, version: int | None = None) -> None:
    if vt.python_type() is not cls:
        raise GuardFailure(f"not a {cls.__name__}")
    if version is not None and cir.type_version(cls) != version:
        raise GuardFailure(f"{cls.__name__} changed")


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
