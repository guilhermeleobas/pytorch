"""Start a graph at a bytecode. The instruction handler runs under @m_cached:
the inputs of the graph are the operands on the stack, and its output is the
value the handler pushes. Every slot below the handler records into this graph,
so a slot that uses ir.call needs no @m_cached of its own.

The key is the instruction (its handler and argval), the callable of a CALL and
the types of the operands. An instruction inside a recording starts no graph:
its nodes go to the outer graph."""

from __future__ import annotations

import functools
from typing import NamedTuple, TYPE_CHECKING

from .. import config, variables
from . import cache, ir
from .instruction import Input


if TYPE_CHECKING:
    from collections.abc import Callable

    from ..bytecode_transformation import Instruction
    from ..symbolic_convert import InstructionTranslatorBase
    from ..variables.base import VariableTracker

    Handler = Callable[[InstructionTranslatorBase, Instruction], None]


def _callee(fn: VariableTracker) -> tuple[object, list[VariableTracker]] | None:
    """What a CALL of fn does, as a constant for the key, and the VTs that fn
    holds (the self of a bound method). None if a type and a constant do not
    describe fn: then the CALL starts no graph."""
    v, d, t = variables, variables.descriptors, type(fn)
    if issubclass(t, v.builtin.TypeVariable):
        return (t, fn.as_python_constant()), []
    if t in (d.WrapperDescriptorVariable, d.MethodDescriptorVariable):
        return (t, fn.descriptor), []  # type: ignore[attr-defined]
    if t is v.CallMethodVariable:
        return (t, fn.method_name), [fn.obj]  # type: ignore[attr-defined]
    if t in (d.MethodWrapperVariable, d.BoundBuiltinMethodVariable):
        return (t, fn.descriptor), [fn.obj]  # type: ignore[attr-defined]
    return None


def _class_of(vt: VariableTracker) -> object:
    """The class or function that vt is: the type of its VT does not say which."""
    vt = vt.unwrap()
    if type(vt) is variables.LazyVariableTracker:
        value = vt.original_value()
        return value if isinstance(value, type) else None
    if issubclass(type(vt), variables.builtin.TypeVariable):
        return vt.as_python_constant()
    return None


# What these run depends on a name, their second argument.
_NAMED = (getattr, hasattr, setattr, delattr)


class Entry(NamedTuple):
    """Where the operands of the running instruction are."""

    # The length of the stack below the operands.
    base: int
    # The callable of a CALL, which is on the stack but is not an operand.
    fn: VariableTracker | None
    # The number of operands on the stack. The others are the VTs fn holds.
    on_stack: int


@cache.m_cached
def _run(
    tx: InstructionTranslatorBase,
    handler: Handler,
    argval: object,
    constants: tuple[object, ...],
    push: bool,
    *operands: VariableTracker,
) -> VariableTracker:
    entry, stack = tx.bytecode_entry, tx.stack
    stack[entry.base :] = operands[: entry.on_stack]
    if entry.fn is not None:
        stack.insert(entry.base, entry.fn)
    tx.ir_builder.start_at_bytecode()
    if config.bytecode_graph_inlines:
        tx.ir_builder.inlines = tx.ir_builder.enabled
    handler(tx, tx.current_instruction)
    if not push:
        return ir.const(tx, None)
    result = stack.pop()
    if isinstance(tx.ir_builder.lookup(result), Input):
        # The handler picked an operand (max(a, b), getattr(x, name, default)).
        # Often no node says why.
        tx.ir_builder.raise_missing("a result that is an operand")
    return result


def starts_graph(
    operands: int | None = None, push: bool = True
) -> Callable[[Handler], Handler]:
    """Start a graph at each instruction of a handler that pops `operands`
    values (None: a CALL) and pushes one if push. It goes under
    break_graph_if_unsupported: a hit must make the same speculation log."""

    def decorator(handler: Handler) -> Handler:
        @functools.wraps(handler)
        def run(tx: InstructionTranslatorBase, inst: Instruction) -> None:
            builder = tx.ir_builder
            if (
                not builder.cache_enabled
                or builder.enabled
                or not config.bytecode_graphs
                or tx.kw_names
            ):
                return handler(tx, inst)
            stack, fn, held = tx.stack, None, []
            constants: tuple[object, ...] = ()
            base = len(stack) - (inst.arg + 2 if operands is None else operands)  # type: ignore[operator]
            args = stack[base:]
            if operands is None:
                fn = args.pop(0)
                callee = _callee(fn.realize())
                if callee is None:
                    return handler(tx, inst)
                constants, held = (callee[0],), callee[1]
            on_stack = len(args)
            args += held
            if constants and constants[0][1] in _NAMED:  # type: ignore[index]
                constants += tuple(
                    a.as_python_constant()
                    for a in args[2:3]
                    if a.python_type() is str and a.is_python_constant()
                )
            constants += tuple(c for a in args if (c := _class_of(a)) is not None)
            tx.bytecode_entry = Entry(base, fn, on_stack)
            result = _run(tx, handler, inst.argval, constants, push, *args)
            del stack[base:]
            if push:
                tx.push(result)

        return run

    return decorator
