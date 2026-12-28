"""Record a slot as a graph the first time it runs, and replay the graph later.

A slot is a function such as object_protocol.binary_op. It is plain Python:
nothing in it says how to record it.

- path.py runs the slot once under sys.monitoring, which reports the branches,
  calls and exceptions of the path that ran.
- trace.py walks the bytecode of that path (dis) with a stack of node names, so
  it knows how values flow. No value on the interpreter's stack is read.
- graph.py holds the symbols of trace.py and lowers them to the Dynamo IR.
- ir.py has the Dynamo IR: input, const, unbox, call, box, the guards and output.
  A graph compiles to a C++ Program (torch/csrc/dynamo/ir), which replays it.
- cache.py has the @slot_cached decorator: one set of graphs per tuple of
  VariableTracker types. Its lookup is in C++ too.

A graph checks each decision that the slot made on a value (a guard). If a guard
fails, the slot runs as usual. What trace.py does not know is an error, and the
slot then has no graph.
"""

from .cache import clear_all, is_enabled, slot_cached


__all__ = ["clear_all", "is_enabled", "slot_cached"]
