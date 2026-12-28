"""The graph of a slot, and the Python function that replays it."""

from __future__ import annotations

import operator
import types
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable


# A replay gives MISS if a guard fails. It has written nothing then.
MISS = object()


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
    def __init__(self, func: types.FunctionType, receiver: Any) -> None:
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
_SYMBOL = {fn: s for table in (BINARY, COMPARE) for s, fn in table.items()} | {
    operator.is_: "is",
    operator.is_not: "is not",
    contains: "in",
    not_contains: "not in",
}
# Each line leaves the replay if the guard fails.
_GUARD = {
    "true": "if not {0}: return MISS",
    "false": "if {0}: return MISS",
    "none": "if {0} is not None: return MISS",
    "not none": "if {0} is None: return MISS",
    "type": "if type({0}) is not {1}: return MISS",
}
# With no effect if the result is not used.
_REMOVABLE: set[Any] = {
    *_SYMBOL,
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
        self, inputs: list[str], nodes: list[Node], output: Any, removable: set[Any]
    ) -> None:
        """output is None for a slot that raises in its last node. The values
        of the inputs come first: node i is value len(inputs) + i."""
        self.inputs = inputs
        self.nodes = nodes
        self.output = output
        self.removable = _REMOVABLE | removable
        self._remove_unused()
        self.source, self._constants = self._lower()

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

    def _lower(self) -> tuple[str, dict[str, Any]]:
        constants: dict[str, Any] = {"MISS": MISS}
        names: dict[int, str] = {}

        def constant(value: Any) -> str:
            if type(value) in (int, str, bool, type(None)):
                return repr(value)
            if id(value) not in names:
                base = getattr(value, "__name__", type(value).__name__).strip("_")
                base = base if base.isidentifier() else "const"
                name = f"{base}_{len(names)}"
                names[id(value)] = name
                constants[name] = value
            return names[id(value)]

        def text(x: Any) -> str:
            if isinstance(x, Const):
                return constant(x.value)
            if isinstance(x, Ref):
                return self.inputs[x.i] if x.i < len(self.inputs) else f"v{x.i}"
            if isinstance(x, BoundMethod):
                return f"{constant(types.MethodType)}({constant(x.func)}, {text(x.receiver)})"
            if x.kind is dict:
                return "{" + ", ".join(f"{k!r}: {text(v)}" for k, v in x.items) + "}"
            items = ", ".join(map(text, x.items))
            if x.kind is list:
                return f"[{items}]"
            return f"({items},)" if items else "()"

        def call(node: Node) -> str:
            fn, args = node.fn, node.args
            if fn is getattr and len(args) == 2 and isinstance(args[1], Const):
                return f"{text(args[0])}.{args[1].value}"
            if fn in _SYMBOL:
                return f"{text(args[0])} {_SYMBOL[fn]} {text(args[1])}"
            if fn is operator.getitem:
                return f"{text(args[0])}[{text(args[1])}]"
            if fn is operator.not_:
                return f"not {text(args[0])}"
            if (
                fn is call_ex
                and isinstance(args[1], Build)
                and isinstance(args[2], Build)
            ):
                parts = [
                    *map(text, args[1].items),
                    *(f"{k}={text(v)}" for k, v in args[2].items),
                ]
                return f"{text(args[0])}({', '.join(parts)})"
            return f"{constant(fn)}({', '.join(map(text, args))})"

        lines = [f"def replay({', '.join(self.inputs)}):"]
        in_try = False
        for i in self.kept:
            node = self.nodes[i]
            if node.in_try != in_try:
                # The slot has a handler for this exception. The graph does not.
                lines.append(
                    "    try:" if node.in_try else "    except Exception: return MISS"
                )
                in_try = node.in_try
            indent = " " * (8 if in_try else 4)
            if node.is_guard:
                lines.append(indent + _GUARD[node.fn].format(*map(text, node.args)))
            else:
                lines.append(f"{indent}v{len(self.inputs) + i} = {call(node)}")
        if in_try:
            lines.append("    except Exception: return MISS")
        lines.append(
            f"    return {'MISS' if self.output is None else text(self.output)}"
        )
        return "\n".join(lines), constants

    def compile(self) -> Callable[..., Any]:
        namespace = dict(self._constants)
        exec(compile(self.source, "<slot graph>", "exec"), namespace)
        return namespace["replay"]

    def __str__(self) -> str:
        return self.source
