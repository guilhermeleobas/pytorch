"""The path that a call takes, from the events of sys.monitoring."""

from __future__ import annotations

import sys
import threading
import types
from typing import Any, NamedTuple, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable


class Event(NamedTuple):
    # "call" (function, first argument), "branch" (target offset), "raise" and
    # "handled" (exception), or "frame" (the Frame that the instruction started).
    kind: str
    offset: int
    data: Any


class Frame:
    def __init__(self, code: types.CodeType | None) -> None:
        self.code = code
        self.events: list[Event] = []


class PathUnavailable(Exception):
    pass


def run(
    fn: types.FunctionType,
    args: tuple[Any, ...],
    skip: Callable[[types.CodeType], bool],
) -> tuple[Frame, Any, Exception | None]:
    """Run fn(*args). Gives its frame, and its result or its exception. A frame of
    a code that skip accepts has no events."""
    monitoring = sys.monitoring
    events = monitoring.events
    # 0, 1, 2 and 5 are for debuggers, coverage, profilers and optimizers.
    tool = next((i for i in (3, 4) if monitoring.get_tool(i) is None), None)
    if tool is None:
        raise PathUnavailable("no free sys.monitoring tool id")

    thread = threading.get_ident()
    root = Frame(None)
    stack = [root]
    # The number of frames that run in the skipped frame at the top of the stack.
    skipped = 0

    def start(code: types.CodeType, offset: int, *_: Any) -> None:
        nonlocal skipped
        if threading.get_ident() != thread:
            return
        if skipped:
            skipped += 1
            return
        caller = sys._getframe(1).f_back
        frame = Frame(code)
        lasti = -1 if caller is None else caller.f_lasti
        stack[-1].events.append(Event("frame", lasti, frame))
        stack.append(frame)
        skipped = int(skip(code))

    def end(code: types.CodeType, offset: int, _: Any) -> None:
        nonlocal skipped
        if skipped and threading.get_ident() == thread:
            skipped -= 1
            if skipped:
                return
        if threading.get_ident() == thread and stack[-1].code is code:
            stack.pop()

    def call(code: types.CodeType, offset: int, func: Any, arg0: Any) -> None:
        if skipped:
            return
        if threading.get_ident() == thread and stack[-1].code is code:
            if isinstance(func, types.MethodType):
                func, arg0 = func.__func__, func.__self__
            stack[-1].events.append(Event("call", offset, (func, arg0)))

    def on(kind: str) -> Callable[[types.CodeType, int, Any], None]:
        def callback(code: types.CodeType, offset: int, data: Any) -> None:
            if skipped:
                return
            if threading.get_ident() == thread and stack[-1].code is code:
                stack[-1].events.append(Event(kind, offset, data))

        return callback

    callbacks = {
        events.PY_START: start,
        events.PY_RESUME: start,
        events.PY_THROW: start,
        events.PY_RETURN: end,
        events.PY_YIELD: end,
        events.PY_UNWIND: end,
        events.CALL: call,
        events.BRANCH: on("branch"),
        events.RAISE: on("raise"),
        events.EXCEPTION_HANDLED: on("handled"),
    }
    monitoring.use_tool_id(tool, "dynamo slot graph")
    result, error = None, None
    try:
        for event, callback in callbacks.items():
            monitoring.register_callback(tool, event, callback)
        monitoring.set_events(tool, sum(callbacks))
        try:
            result = fn(*args)
        except Exception as e:
            error = e
    finally:
        monitoring.set_events(tool, 0)
        for event in callbacks:
            monitoring.register_callback(tool, event, None)
        monitoring.free_tool_id(tool)
    frame = next(
        (
            e.data
            for e in root.events
            if e.kind == "frame" and e.data.code is fn.__code__
        ),
        None,
    )
    if frame is None:
        raise PathUnavailable(f"{fn.__qualname__} has no frame")
    return frame, result, error
