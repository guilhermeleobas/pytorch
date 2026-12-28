"""The symbols of trace.py, and their Dynamo IR (ir.py)."""

from __future__ import annotations

import inspect
import operator
import types
from typing import Any, TYPE_CHECKING

from torch._C._dynamo.ir import UnboxField

from . import ir


if TYPE_CHECKING:
    from collections.abc import Callable


class Const:
    """A constant of the slot. A frozen one is never changed, such as an
    UPPER_CASE global."""

    def __init__(self, value: Any, frozen: bool = False) -> None:
        self.value = value
        self.frozen = frozen


class Ref:
    """The value of node i. vt is a VariableTracker of the class that the value is
    known to have: from the key for an input, else from a guard. value_type is the
    type of a value that is not a VariableTracker, if a guard fixes it. boxed is
    the symbol that this constant VariableTracker was made from."""

    def __init__(self, i: int, vt: Any = None, value_type: type | None = None) -> None:
        self.i = i
        self.vt = vt
        self.value_type = value_type
        self.boxed: Any = None


class Build:
    """A tuple, list or dict that the slot builds. The items of a dict are
    (key, symbol)."""

    def __init__(self, items: Any, kind: type = tuple) -> None:
        self.items = list(items)
        self.kind = kind


class BoundMethod:
    def __init__(self, func: Any, receiver: Any) -> None:
        self.func = func
        self.receiver = receiver


class Node:
    """A call fn(*args), or a guard if fn is a str: "true", "false", "none",
    "not none" or "type"."""

    def __init__(
        self, fn: Callable[..., Any] | str, args: tuple[Any, ...], in_try: bool = False
    ) -> None:
        self.fn = fn
        self.args = args
        self.in_try = in_try

    @property
    def is_guard(self) -> bool:
        return isinstance(self.fn, str)


def contains(x: Any, items: Any) -> bool:
    return x in items


def not_contains(x: Any, items: Any) -> bool:
    return x not in items


def make_dict(keys: tuple[Any, ...], *values: Any) -> dict[Any, Any]:
    return dict(zip(keys, values))


def call_ex(fn: Any, args: Any, kwargs: Any) -> Any:
    return fn(*args, **kwargs)


BINARY = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "//": operator.floordiv,
    "%": operator.mod,
    "&": operator.and_,
    "|": operator.or_,
    "^": operator.xor,
    "<<": operator.lshift,
    ">>": operator.rshift,
    "**": operator.pow,
}
COMPARE = {
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    ">=": operator.ge,
}
_GUARD: dict[Any, tuple[type[ir.Guard], tuple[Any, ...]]] = {
    "true": (ir.GuardTrue, ()),
    "false": (ir.GuardFalse, ()),
    "none": (ir.GuardIs, (None,)),
    "not none": (ir.GuardIsNot, (None,)),
    "type": (ir.GuardType, ()),
}
# With no effect if the result is not used.
_REMOVABLE: set[Any] = {
    *BINARY.values(),
    *COMPARE.values(),
    operator.is_,
    operator.is_not,
    contains,
    not_contains,
    getattr,
    type,
    bool,
    isinstance,
    issubclass,
    len,
    operator.not_,
}


class Graph:
    def __init__(
        self, inputs: list[str], nodes: list[Node], output: Any, box: Any
    ) -> None:
        """box is the function that makes a constant VariableTracker. output is None for a slot that raises in its last node. The values
        of the inputs come first: node i is value len(inputs) + i."""
        self.inputs = inputs
        self.nodes = nodes
        self.output = output
        self.box = box
        self.removable = _REMOVABLE | {box}
        self._remove_unused()
        self.ir = self._lower()

    def _remove_unused(self) -> None:
        used: set[int] = set()

        def use(x: Any) -> None:
            if isinstance(x, Ref):
                used.add(x.i)
            elif isinstance(x, BoundMethod):
                use(x.receiver)
            elif isinstance(x, Build):
                for item in x.items:
                    use(item[1] if x.kind is dict else item)

        use(self.output)
        first = len(self.inputs)
        self.kept = []
        last = len(self.nodes) - 1
        for i in range(last, -1, -1):
            node = self.nodes[i]
            raises = self.output is None and i == last
            if raises or first + i in used or node.fn not in self.removable:
                self.kept.append(i)
                for a in node.args:
                    use(a)
        self.kept.reverse()

    def _lower(self) -> ir.RecordGraph:
        graph = ir.RecordGraph()
        values: dict[int, ir.Node] = {
            i: graph.append(ir.Input(name)) for i, name in enumerate(self.inputs)
        }

        def operand(x: Any) -> Any:
            if isinstance(x, Const):
                return x.value
            if isinstance(x, Ref):
                return values[x.i]
            if isinstance(x, BoundMethod):
                receiver = operand(x.receiver)
                return graph.append(ir.Call(types.MethodType, x.func, receiver))
            if x.kind is dict:
                keys = tuple(k for k, _ in x.items)
                items = [operand(v) for _, v in x.items]
                return graph.append(ir.Call(make_dict, keys, *items))
            return graph.append(ir.BuildSequence(x.kind, *map(operand, x.items)))

        def lower(node: Node) -> ir.Node:
            fn, args = node.fn, node.args
            if node.is_guard:
                guard, literals = _GUARD[fn]
                return guard(*map(operand, args), *literals)
            if fn is getattr and _is_unbox(args):
                return ir.Unbox(operand(args[0]))
            if fn is self.box and len(args) == 1:
                return ir.Box(self.box, operand(args[0]))
            if fn is contains:
                x, items = map(operand, args)
                return ir.Call(operator.contains, items, x)
            if fn is call_ex and isinstance(args[0], Const):
                _, a, k = args
                if isinstance(a, Build) and isinstance(k, Build):
                    names = tuple(name for name, _ in k.items)
                    operands = map(operand, (*a.items, *(v for _, v in k.items)))
                    return ir.Call(args[0].value, *operands, names=names)
            return ir.Call(fn, *map(operand, args))  # type: ignore[arg-type]

        for i in self.kept:
            node = lower(self.nodes[i])
            node.in_try = self.nodes[i].in_try
            graph.append(node)
            values[len(self.inputs) + i] = node
        if self.output is not None:
            output = operand(self.output)
            if not isinstance(output, ir.Node):
                output = graph.append(ir.Const(output))
            graph.append(ir.Output(output))
        return graph

    def __str__(self) -> str:
        return str(self.ir)


def _is_unbox(args: tuple[Any, ...]) -> bool:
    """getattr(x, name) reads what x.unbox() gives."""
    x, name = args[0], args[1].value if len(args) == 2 else None
    if not isinstance(x, Ref) or x.vt is None:
        return False
    unbox = inspect.getattr_static(type(x.vt), "unbox", None)
    return type(unbox) is UnboxField and unbox.name == name
