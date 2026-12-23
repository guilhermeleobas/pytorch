"""Dynamo IR: the graph of IR nodes recorded while a bytecode instruction runs.

With TORCH_LOGS=+dynamo_ir, @m_cached (cache.py) logs each graph it records
and stores, as in the Dynamo IR design doc:

    v0 = input(L['t'])
    v1 = input(L['i'])
         guard_type(v0, tuple)
         guard_type(v1, int)
    v2 = const(IndexError)
    v3 = pynumber_as_ssize_t(v1, v2)
    v4 = tuple_get(v0, v3)
         output(v4)

The nodes are in node.py (Node, OpNode, @op) and instruction.py (input, const,
guards, output, raise); the ops are in ir.py. A node that makes a value is the
value; the names v0, v1, ... are given only when the graph is printed. A value
is tracked by its identity, so a primitive (an int, a str) is not tracked: it
is a const node each time it is an operand.

- An op (an OpNode subclass) names a Python operation on plain values:
  tuple_get(t, i) is t[i]. ir.tuple_get.fn(tx, t, i) only computes;
  ir.tuple_get(tx, unbox(t), unbox(i)) computes and records.
- tx.ir_builder (builder.py) records. It is a disabled IRBuilder, which records nothing,
  except while record() runs a bytecode instruction:
  - call(op, args, kwargs) computes the op and appends its node.
  - emit(op, args, kwargs, out=vt) appends the node of a result the slot
    already has.
  - guard(g, *args) appends a guard node: a decision the slot made on a
    traced value.
- RecordGraph.compile() gives the Program of the graph: program(*values)
  runs the nodes on the given inputs, and the same inputs must give the
  same output. A cache hit runs it.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from .instruction import Input, Output


if TYPE_CHECKING:
    from torch._C._dynamo import ir as cir

    from .node import Node


class Program:
    """The replay of a graph: runs its C++ nodes in order. slots has the inputs
    and then the value of each node; output is the slot of the result, or -1."""

    def __init__(
        self, num_inputs: int, num_slots: int, output: int, nodes: list[cir.Node]
    ) -> None:
        self.num_inputs = num_inputs
        self.num_slots = num_slots
        self.output = output
        self.nodes = nodes

    def __call__(self, *args: Any, tx: Any = None) -> Any:
        if len(args) != self.num_inputs:
            raise TypeError("Dynamo IR: wrong number of inputs")
        slots = [*args, *[None] * (self.num_slots - self.num_inputs)]
        for node in self.nodes:
            node.run(slots, tx)
        return slots[self.output] if self.output >= 0 else None


class RecordGraph:
    """The nodes of one bytecode instruction, in the order they run."""

    def __init__(self) -> None:
        self.nodes: list[Node] = []
        # The program of the graph (compile()), set when a cache stores it.
        self.program: Program | None = None

    def append(self, node: Node) -> None:
        self.nodes.append(node)

    @property
    def inputs(self) -> list[Input]:
        return [n for n in self.nodes if isinstance(n, Input)]

    def compile(self) -> Program | None:
        """The graph as a Program: program(*values) runs the nodes on values,
        one for each input. None if a node has no C++ node."""
        inputs = self.inputs
        slots: dict[Node, int] = {n: i for i, n in enumerate(inputs)}
        nodes = []
        for node in self.nodes:
            if isinstance(node, Input):
                continue
            if isinstance(node, Output):
                if node.x not in slots:
                    return None
                return Program(len(inputs), len(slots), slots[node.x], nodes)
            out = len(slots) if node.has_value else -1
            cpp = node.lower(slots, out)
            if cpp is None:
                return None
            nodes.append(cpp)
            if node.has_value:
                slots[node] = out
        # No output: the graph gives None (or raises at its raise node).
        return Program(len(inputs), len(slots), -1, nodes)

    def __str__(self) -> str:
        names: dict[Node, str] = {}
        lines = []
        for node in self.nodes:
            text = node.format(names)
            if node.has_value:
                names[node] = f"v{len(names)}"
                lines.append(f"{names[node]} = {text}")
            else:
                lines.append(f"     {text}")
        return "\n".join(lines)
