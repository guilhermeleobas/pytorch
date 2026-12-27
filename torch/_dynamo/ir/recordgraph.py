"""Dynamo IR: the graph of IR nodes recorded while a bytecode instruction runs.

With TORCH_LOGS=+dynamo_ir, @m_cached (cache.py) logs each graph it records
and stores, as in the Dynamo IR design doc:

    v0 = input(stack[0])
    v1 = input(stack[1])
    v2 = unbox(v0)
    v3 = unbox(v1)
    v4 = call(int.__add__, v2, v3)
         output(v4)

The nodes are in instruction.py: input, const, unbox, box, call, the guards,
output and raise. A new slot or type adds a Python function to call, not an
instruction. A node that makes a value is the value; the names v0, v1, ... are
given only when the graph is printed. A value is tracked by its identity, so a
primitive (an int, a str) is not tracked: it is a const node each time it is an
operand.

- tx.ir_builder (builder.py) records. It is a disabled IRBuilder, which records
  nothing, except while record() runs a function:
  - call(fn, args) computes fn and appends its node.
  - guard(g, *args) appends a guard node: a decision the slot made on a
    traced value.
- RecordGraph.compile() gives the Program of the graph: program(tx, *values)
  runs the nodes on the given inputs, and the same inputs must give the
  same output. A cache hit runs it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch._C._dynamo import ir as cir

from .instruction import Input, Output


if TYPE_CHECKING:
    from .node import Node


class RecordGraph:
    """The nodes of one bytecode instruction, in the order they run."""

    def __init__(self) -> None:
        self.nodes: list[Node] = []
        # The program of the graph (compile()), set when a cache stores it.
        self.program: cir.Program | None = None
        # Why the recording stopped before the end (IRBuilder.stop).
        self.missing: str | None = None

    def append(self, node: Node) -> None:
        self.nodes.append(node)

    @property
    def inputs(self) -> list[Input]:
        return [n for n in self.nodes if isinstance(n, Input)]

    def compile(self) -> cir.Program | None:
        """The graph as a Program: program(tx, *values) runs the nodes on values,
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
                return cir.Program(len(inputs), len(slots), slots[node.x], nodes)
            out = len(slots) if node.has_value else -1
            cpp = node.lower(slots, out)
            if cpp is None:
                return None
            nodes.append(cpp)
            if node.has_value:
                slots[node] = out
        # No output: the graph gives None (or raises at its raise node).
        return cir.Program(len(inputs), len(slots), -1, nodes)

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
