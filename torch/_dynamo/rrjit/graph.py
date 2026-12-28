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
        # The class of vt in a finished graph, which does not keep vt alive.
        self.vt_class: type | None = None
        self.value_type = value_type
        # The user's class of this value, or of the value that vt stands for. The key
        # has it, with its version.
        self.user_class: type | None = None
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
        self,
        fn: Callable[..., Any] | str,
        args: tuple[Any, ...],
        in_try: bool = False,
        written: bool = False,
    ) -> None:
        self.fn = fn
        self.args = args
        self.in_try = in_try
        # This node, or one before it, may write.
        self.written = written

    @property
    def is_guard(self) -> bool:
        return isinstance(self.fn, str)

    def same(self, other: Node) -> bool:
        return (
            self.fn == other.fn
            and self.in_try == other.in_try
            and len(self.args) == len(other.args)
            and all(map(_same, self.args, other.args))
        )


def _same(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, Ref):
        return a.i == b.i
    if isinstance(a, Const):
        return a.value is b.value or (
            type(a.value) is type(b.value)
            and isinstance(a.value, (int, float, str, tuple, types.MethodType))
            and a.value == b.value
        )
    if isinstance(a, BoundMethod):
        return a.func is b.func and _same(a.receiver, b.receiver)
    if isinstance(a, Build):
        return (
            a.kind is b.kind
            and len(a.items) == len(b.items)
            and all(map(_same, a.items, b.items))
        )
    # An item of a dict: (key, symbol).
    return a[0] == b[0] and _same(a[1], b[1])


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


class Branch:
    """The nodes of a path from node start on. output is None for a path that ends
    in an exception of its last node. sides has the branches of other paths: one of
    sides[i] starts where the guard i fails, with the guard that it has instead."""

    def __init__(self, start: int, nodes: list[Node], output: Any) -> None:
        self.start = start
        self.nodes = nodes
        self.output = output
        self.sides: dict[int, list[Branch]] = {}

    def add(self, nodes: list[Node], output: Any) -> bool:
        """Add another path. False if it is a path of this branch."""
        for i, (old, new) in enumerate(zip(self.nodes, nodes)):
            if old.same(new):
                continue
            if not (old.is_guard and new.is_guard and _same(old.args[0], new.args[0])):
                raise PathMismatch(f"{old.fn} and {new.fn} after the same path")
            sides = self.sides.setdefault(i, [])
            for side in sides:
                if side.nodes[0].same(new):
                    return side.add(nodes[i:], output)
            sides.append(Branch(self.start + i, nodes[i:], output))
            return True
        # A path that ends in an exception goes on if the last node does not raise.
        if self.output is not None or len(nodes) <= len(self.nodes):
            return False
        self.nodes, self.output = nodes, output
        return True


class PathMismatch(Exception):
    pass


class Graph:
    """The paths of a slot, as a tree. The values of the inputs come first: node i
    of a path is value len(inputs) + i."""

    def __init__(
        self, inputs: list[str], nodes: list[Node], output: Any, box: Any
    ) -> None:
        """box is the function that makes a constant VariableTracker."""
        self.inputs = inputs
        self.root = Branch(0, nodes, output)
        self.box = box
        self.removable = _REMOVABLE | {box}

    def add(self, other: Graph) -> bool:
        """Add the path of other. False if this graph has it."""
        return self.root.add(other.root.nodes, other.root.output)

    @property
    def ir(self) -> ir.RecordGraph:
        graph = ir.RecordGraph()
        values: dict[int, ir.Node] = {
            i: graph.append(ir.Input(name)) for i, name in enumerate(self.inputs)
        }
        kept: set[Node] = set()
        self._find_used(self.root, kept)
        self._lower(self.root, values, kept, graph)
        return graph

    def _find_used(self, branch: Branch, kept: set[Node]) -> set[int]:
        """Add the nodes that branch needs to kept. Gives the values that it uses."""
        used: set[int] = set()

        def use(x: Any) -> None:
            if isinstance(x, Ref):
                used.add(x.i)
            elif isinstance(x, BoundMethod):
                use(x.receiver)
            elif isinstance(x, Build):
                for item in x.items:
                    use(item[1] if x.kind is dict else item)

        use(branch.output)
        first = len(self.inputs) + branch.start
        last = len(branch.nodes) - 1
        for i in range(last, -1, -1):
            node = branch.nodes[i]
            for side in branch.sides.get(i, ()):
                used |= {v for v in self._find_used(side, kept) if v < first + i}
            raises = branch.output is None and i == last
            if raises or first + i in used or node.fn not in self.removable:
                kept.add(node)
                for a in node.args:
                    use(a)
        return used

    def _lower(
        self,
        branch: Branch,
        values: dict[int, ir.Node],
        kept: set[Node],
        graph: ir.RecordGraph,
    ) -> None:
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
            if fn is getattr and len(args) == 2 and _is_unbox(args):
                return ir.Unbox(operand(args[0]))
            if fn is self.box and len(args) == 1:
                return ir.Box(self.box, operand(args[0]))
            if fn is contains:
                x, items = map(operand, args)
                return ir.Call(operator.contains, items, x)
            if fn is call_ex and all(isinstance(a, Build) for a in args[1:]):
                f, a, k = args
                names = tuple(name for name, _ in k.items)
                operands = map(operand, (*a.items, *(value for _, value in k.items)))
                if isinstance(f, Const):
                    return ir.Call(f.value, *operands, names=names)
                return ir.Call(operator.call, operand(f), *operands, names=names)
            return ir.Call(fn, *map(operand, args))  # type: ignore[arg-type]

        first = len(self.inputs) + branch.start
        sides = []
        for i, node in enumerate(branch.nodes):
            if node not in kept:
                continue
            lowered = lower(node)
            lowered.in_try = node.in_try
            lowered.written = node.written
            graph.append(lowered)
            guard = lowered
            for side in branch.sides.get(i, ()):
                sides.append((guard, side, dict(values)))
            values[first + i] = lowered
        output = None if branch.output is None else operand(branch.output)
        if branch.output is not None and not isinstance(output, ir.Node):
            output = graph.append(ir.Const(output))
        end = ir.Raised() if output is None else ir.Output(output)
        end.written = branch.nodes[-1].written if branch.nodes else False
        graph.append(end)
        for guard, side, side_values in sides:
            while guard.on_fail is not None:
                guard = guard.on_fail
            position = len(graph.nodes)
            self._lower(side, side_values, kept, graph)
            guard.on_fail = graph.nodes[position]

    def __str__(self) -> str:
        return str(self.ir)


def _is_unbox(args: tuple[Any, ...]) -> bool:
    """getattr(x, name) reads what x.unbox() gives."""
    x, name = args[0], args[1]
    if not isinstance(x, Ref) or x.vt_class is None or not isinstance(name, Const):
        return False
    unbox = inspect.getattr_static(x.vt_class, "unbox", None)
    return type(unbox) is UnboxField and unbox.name == name.value
