"""Dynamo IR: the rows recorded while an instruction runs.

With TORCH_LOGS=+dynamo_ir, the inline cache (inline_cache.py) records each
instruction it runs and logs the rows, as in the Dynamo IR design doc:

    v0 = input(L['t'])
    v1 = input(L['i'])
         guard_type(v0, tuple)
         guard_type(v1, int)
    v2 = as_ssize_t(v1)
    v3 = tuple_get(v0, v2)
         output(v3)

Each value a row makes gets an SSA name (v3). A value is tracked by its
identity, so a primitive (an int, a str) is not tracked: it is a const row
each time it is an argument.

- An op is a function decorated with @op (the ops are in ir.py). Each op is the Python operation it names on plain values:
  list_append(lst, x) is lst.append(x). Calling it runs it; while a recording is active,
  the call also appends its row, with its arguments and result as SSA values.
- guard() appends a guard row: a decision the slot made on a traced value.
  A decision known at compile time is not a row: guard_type on the result of
  an op whose result type follows from its input types (all ops but the
  varying_type ones).

Without a recording, @op and guard() cost one check.
"""

from __future__ import annotations

import functools
import types
from typing import Any, ClassVar, NoReturn, Self, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

    from ..variables.base import VariableTracker


class MissingNodes(AssertionError):
    """Raised on a path that has no IR ops yet."""


def unsupported(what: str) -> NoReturn:
    raise MissingNodes(f"Dynamo IR: no nodes for {what}")


class Ref:
    """An SSA value. Each new Ref takes the next id; record() starts the
    count at 0 for each recording."""

    __slots__ = ("id",)

    next_id: ClassVar[int] = 0

    def __init__(self) -> None:
        self.id = Ref.next_id
        Ref.next_id += 1

    def __repr__(self) -> str:
        return f"v{self.id}"


class Row:
    """One row: `out = name(args)`, or `name(args)` for a row with no result
    (a guard, a write, the output)."""

    __slots__ = ("name", "args", "out")

    def __init__(self, name: str, args: tuple[str, ...], out: Ref | None) -> None:
        self.name = name
        self.args = args
        self.out = out

    def __str__(self) -> str:
        row = f"{self.name}({', '.join(self.args)})"
        return f"     {row}" if self.out is None else f"{self.out} = {row}"


def _format(a: object) -> str:
    from ..variables.base import VariableTracker

    if isinstance(a, (type, types.BuiltinFunctionType, types.FunctionType)):
        return a.__name__
    if isinstance(a, (types.MethodDescriptorType, types.WrapperDescriptorType)):
        return a.__qualname__
    if isinstance(a, types.CodeType):
        return a.co_qualname
    if issubclass(type(a), VariableTracker):
        # isinstance would realize a lazy VT.
        return type(a).__name__
    text = repr(a)
    return text if len(text) <= 40 else text[:37] + "..."


class Recorder:
    """Collects the rows while an instruction runs. It maps each value it has
    seen to its SSA value."""

    def __init__(self, inputs: list[VariableTracker], rows: list[Row]) -> None:
        from ..variables.lazy import LazyVariableTracker

        self.rows = rows
        # id(value) -> its SSA value. keep holds the objects, so an id is not
        # reused while recording.
        self.ids: dict[int, Ref] = {}
        self.keep: list[object] = []
        self.guards: set[tuple[object, ...]] = set()
        # Results of ops whose type follows from the input types.
        self.typed: set[Ref] = set()
        # > 0 while an op runs: the ops it calls are part of it, not rows.
        self.depth = 0
        # Lazy inputs, bound to their VT when the slot realizes them.
        self.lazy: list[tuple[VariableTracker, Ref]] = []
        # The args of the raise row, set by raising() for a raised value that
        # has an SSA value.
        self.raised: tuple[str, ...] = ()
        for i, vt in enumerate(inputs):
            ssa = Ref()
            source = getattr(vt, "source", None)
            name = source.name if source is not None else f"stack[{i}]"
            self.rows.append(Row("input", (name,), ssa))
            first = self.ids.get(id(vt))
            if first is not None:
                # The same object in two input slots (x + x): the ops use the
                # first value, so replay must check the aliasing.
                self.rows.append(Row("guard_is", (repr(ssa), repr(first)), None))
                continue
            self.bind(vt, ssa)
            if issubclass(type(vt), LazyVariableTracker):
                if vt.is_realized():
                    self.bind(vt.unwrap(), ssa)
                else:
                    self.lazy.append((vt, ssa))

    def bind(self, obj: object, ssa: Ref) -> None:
        self.ids[id(obj)] = ssa
        self.keep.append(obj)
        storage = _storage(obj)
        if storage is not None:
            self.ids[id(storage)] = ssa
            self.keep.append(storage)

    def lookup(self, a: object) -> Ref | None:
        ssa = self.ids.get(id(a))
        if ssa is None:
            # A VT made from an op result: its storage is the result.
            storage = _storage(a)
            if storage is not None:
                ssa = self.ids.get(id(storage))
        if ssa is None and self.lazy:
            ssa = self._realized(a)
        return ssa

    def _realized(self, a: object) -> Ref | None:
        for lazy, ssa in self.lazy:
            vt = lazy.unwrap()
            if vt is not lazy and a is vt:
                self.bind(vt, ssa)
                return ssa
        return None

    def arg(self, a: object) -> str:
        ssa = self.lookup(a)
        if ssa is not None:
            return repr(ssa)
        if type(a) in _PRIMITIVES:
            ssa = Ref()
            self.rows.append(Row("const", (_format(a),), ssa))
            return repr(ssa)
        if type(a) in (list, tuple):
            # The items of a tensor_call argument.
            items = [self.arg(i) for i in a]  # type: ignore[attr-defined]
            text = ", ".join(items) + ("," if type(a) is tuple and len(a) == 1 else "")
            return f"[{text}]" if type(a) is list else f"({text})"
        return _format(a)

    def op(
        self,
        name: str,
        fn: Callable[..., Any],
        args: tuple[object, ...],
        varying_type: bool,
        kwargs: dict[str, object],
    ) -> Any:
        texts = tuple(self.arg(a) for a in args)
        texts += tuple(f"{k}={self.arg(v)}" for k, v in kwargs.items())
        self.depth += 1
        try:
            result = fn(*args, **kwargs)
        except BaseException:
            # A raising op is a row too: replay must raise at the same op.
            self.rows.append(Row(name, texts, None))
            raise
        finally:
            self.depth -= 1
        out = None if result is None else Ref()
        if out is not None:
            if type(result) not in _PRIMITIVES:
                self.bind(result, out)
            if not varying_type:
                self.typed.add(out)
        self.rows.append(Row(name, texts, out))
        return result

    def guard(self, name: str, args: tuple[object, ...]) -> None:
        # A guard on constants only (values the trace did not make) is not a
        # decision on the input.
        if not any(self.lookup(a) is not None for a in args):
            return
        if name == "guard_type" and self.lookup(args[0]) in self.typed:
            return
        texts = tuple(self.arg(a) for a in args)
        if (name, texts) not in self.guards:
            self.guards.add((name, texts))
            self.rows.append(Row(name, texts, None))


_PRIMITIVES = (type(None), bool, int, float, complex, str, bytes)


def _storage(obj: object) -> object | None:
    """The plain value a VT keeps its contents in: the value the ops run on,
    which has the VT's SSA value."""
    from ..variables.lists import TupleVariable

    # issubclass: isinstance would realize a lazy VT.
    return obj.items if issubclass(type(obj), TupleVariable) else None  # type: ignore[attr-defined]


_recorder: Recorder | None = None


def _active() -> Recorder | None:
    r = _recorder
    return r if r is not None and r.depth == 0 else None


def op(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    varying_type: bool = False,
    symbolic: bool = False,
) -> Any:
    """Make fn an op: a function that gives a value, or None for a write.
    The row name is `name`, or fn's name. varying_type: the result type
    depends on the input values (an item read, int ** int), not only on the
    input types, so a guard_type on the result is a runtime decision.
    symbolic: fn takes symbolic operands (a SymInt, SymFloat or SymBool); any
    other op raises MissingNodes for one."""

    def wrap(f: Callable[..., Any]) -> Callable[..., Any]:
        row = name or f.__name__

        @functools.wraps(f)
        def call(*args: Any, **kwargs: Any) -> Any:
            if not symbolic and _any_symbolic((*args, *kwargs.values())):
                unsupported(f"{row} with a symbolic operand")
            r = _active()
            if r is None:
                return f(*args, **kwargs)
            return r.op(row, f, args, varying_type, kwargs)

        call.row_name = row  # type: ignore[attr-defined]
        return call

    return wrap(fn) if fn is not None else wrap


def _any_symbolic(args: tuple[object, ...]) -> bool:
    from .ir import is_sym

    return any(map(is_sym, args))


def recording() -> bool:
    return _active() is not None


def same_value(new: object, old: object) -> None:
    """new is old realized (the value of a lazy VT): the same SSA value."""
    r = _active()
    ssa = r.lookup(old) if r is not None else None
    if ssa is not None:
        r.bind(new, ssa)  # type: ignore[union-attr]


def guard(name: str, *args: object) -> None:
    """Append a guard row: the slot made a decision on these values."""
    r = _active()
    if r is not None:
        r.guard(name, args)


class Frame:
    """The caller's side of a call that Dynamo inlines. Like CPython's
    _PUSH_FRAME, the callee is a new frame: its bytecodes record their own
    blocks, and the caller's block gets one frame row whose value is the
    callee's return value."""

    def __init__(self, fn: VariableTracker, args: list[VariableTracker]) -> None:
        self.recorder = r = _active()
        self.texts = () if r is None else tuple(self._text(r, a) for a in (fn, *args))

    @staticmethod
    def _text(r: Recorder, a: object) -> str:
        from ..variables.lazy import LazyVariableTracker

        ssa = r.lookup(a)
        if ssa is not None:
            return repr(ssa)
        if issubclass(type(a), LazyVariableTracker):
            # getattr would realize it.
            if not a.is_realized():  # type: ignore[attr-defined]
                return type(a).__name__
            a = a.unwrap()  # type: ignore[attr-defined]
            ssa = r.lookup(a)
            if ssa is not None:
                return repr(ssa)
        # A function the call picked at compile time (Module.forward).
        fn = getattr(a, "fn", None)
        if isinstance(fn, types.FunctionType):
            return fn.__qualname__
        return type(a).__name__

    def __enter__(self) -> Self:
        global _recorder
        if self.recorder is not None:
            _recorder = None
        return self

    def __exit__(self, exc_type: object, *exc: object) -> None:
        global _recorder
        if self.recorder is not None:
            _recorder = self.recorder
            if exc_type is not None:
                # Like a raising op: the frame row, then the raise row.
                self.recorder.rows.append(Row("frame", self.texts, None))

    def result(self, out: VariableTracker) -> VariableTracker:
        r = self.recorder
        if r is not None:
            ssa = Ref()
            r.rows.append(Row("frame", self.texts, ssa))
            r.bind(out, ssa)
        return out


# ---- Exceptions ----
#
# A raised exception is a runtime value: the old exception VT gets an SSA value
# like any input (exception_new, or an input row), and the raise row names it:
# `raise ObservedValueError(v1, cause=v2, context=v3)`. An exception that a
# slot raises (raise_observed_exception) has no row of its own: the raise row
# of its block names only its type, like a raising op.


def frame_input(name: str, vt: VariableTracker) -> None:
    """An input that is frame state, not a stack value (the handled exception,
    exc_info). The same object as an input is a guard_is, as in Recorder."""
    r = _active()
    if r is None:
        return
    ssa = Ref()
    r.rows.append(Row("input", (name,), ssa))
    first = r.lookup(vt)
    if first is not None:
        r.rows.append(Row("guard_is", (repr(ssa), repr(first)), None))
    else:
        r.bind(vt, ssa)


def new_value(name: str, out: VariableTracker, *args: object) -> None:
    """A row `vN = name(args)` for a new object that is an old VT (an
    exception instance), recorded after the slot made it, like Frame.result.
    An arg is a VT, or a type the slot picked at compile time."""
    r = _active()
    if r is None:
        return
    texts = tuple(r.arg(a) for a in args)
    ssa = Ref()
    r.rows.append(Row(name, texts, ssa))
    r.bind(out, ssa)


def raising(
    exc: VariableTracker,
    cause: VariableTracker | None = None,
    context: VariableTracker | None = None,
) -> None:
    """exc is about to be raised: the raise row names it, its cause and its
    __context__ (the handled exception) when they have SSA values."""
    r = _active()
    ssa = r.lookup(exc) if r is not None else None
    if ssa is None:
        return
    texts = [repr(ssa)]
    for key, vt in (("cause", cause), ("context", context)):
        v = r.lookup(vt) if vt is not None else None  # type: ignore[union-attr]
        if v is not None:
            texts.append(f"{key}={v}")
    r.raised = tuple(texts)  # type: ignore[union-attr]


class paused:
    """No rows while Dynamo itself makes and raises an exception for a slot."""

    def __enter__(self) -> None:
        self.recorder = _recorder
        if self.recorder is not None:
            self.recorder.depth += 1

    def __exit__(self, *exc: object) -> None:
        if self.recorder is not None:
            self.recorder.depth -= 1


def record(
    inputs: list[VariableTracker],
    run: Callable[[], VariableTracker | None],
    rows: list[Row],
) -> VariableTracker | None:
    """Run `run` while recording into `rows`, and return its result. A result
    of None (a store) has no output row; an exception ends the rows with a
    `raise` row, and `rows` is filled when it propagates."""
    global _recorder
    outer, outer_next_id = _recorder, Ref.next_id
    Ref.next_id = 0
    r = _recorder = Recorder(inputs, rows)
    try:
        out = run()
        # Inside the try: a const row for the output takes this recording's
        # next SSA id, not the outer one.
        if out is not None:
            rows.append(Row("output", (_value_text(r, out),), None))
    except BaseException as e:
        rows.append(Row(f"raise {type(e).__name__}", r.raised, None))
        raise
    finally:
        _recorder, Ref.next_id = outer, outer_next_id
    return out


def _value_text(r: Recorder, out: VariableTracker) -> str:
    ssa = r.lookup(out)
    return repr(ssa) if ssa is not None else type(out).__name__


# ---- Frame returns ----


def ret(value: VariableTracker) -> None:
    """RETURN_VALUE / RETURN_CONST: the row `return(vN)` ends the frame's
    block in place of output. A replay of an inlined callee runs its blocks
    until a return row; the value it names is the value of the caller's
    `frame` row (Frame.result)."""
    r = _active()
    if r is not None:
        r.rows.append(Row("return", (_value_text(r, value),), None))


def only_return(rows: list[Row]) -> bool:
    """A return block with no op or guard: which value the frame returns
    follows from the bytecode, so the block is not logged."""
    if not rows or rows[-1].name != "return":
        return False
    return all(r.name in ("input", "const") for r in rows[:-1])


def format_rows(rows: list[Row]) -> str:
    return "\n".join(map(str, rows))
