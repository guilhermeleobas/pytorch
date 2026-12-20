"""Dynamo IR: the graph of IR nodes recorded while a bytecode instruction runs.

With TORCH_LOGS=+dynamo_ir, @ir_cached (cache.py) logs each graph it records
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
  tuple_get(t, i) is t[i]. ir.tuple_get.fn(t, i) only computes;
  ir.tuple_get(tx, t, i) is tx.ir_builder.call(ir.tuple_get, [t, i], {}).
- tx.ir_builder (builder.py) records. It is a disabled IRBuilder, which records nothing,
  except while record() runs a bytecode instruction:
  - call(op, args, kwargs) computes the op and appends its node.
  - emit(op, args, kwargs, out=vt) appends the node of a result the slot
    already has.
  - guard(g, *args) appends a guard node: a decision the slot made on a
    traced value.
- RecordGraph.replay(*values) runs the nodes on the given inputs: the same
  inputs must give the same output.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from .instruction import Input, Output


if TYPE_CHECKING:
    from .node import Node


class RecordGraph:
    """The nodes of one bytecode instruction, in the order they run."""

    def __init__(self) -> None:
        self.nodes: list[Node] = []

    def append(self, node: Node) -> None:
        self.nodes.append(node)

    @property
    def inputs(self) -> list[Input]:
        return [n for n in self.nodes if isinstance(n, Input)]

    def replay(self, *values: Any) -> Any:
        """Run the graph on values, one for each input. Gives the output's
        value, or raises what the graph raises (GuardFailure when a guard does
        not hold)."""
        inputs = self.inputs
        if len(values) != len(inputs):
            raise TypeError(f"replay takes {len(inputs)} inputs, got {len(values)}")
        env: dict[Node, Any] = dict(zip(inputs, values))
        for node in self.nodes:
            if isinstance(node, Output):
                return node.run(env)
            if not isinstance(node, Input):
                value = node.run(env)
                if node.has_value:
                    env[node] = value
        return None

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
