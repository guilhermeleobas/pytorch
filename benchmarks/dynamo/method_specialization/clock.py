"""Timing helpers shared by the workers."""

import contextlib
import gc
import os
import time


def pin(cpu: int) -> None:
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})


def _counter():
    """PyTorch's instruction counter, or None if the kernel does not permit it
    (kernel.perf_event_paranoid must be 2 or less)."""
    try:
        with open("/proc/sys/kernel/perf_event_paranoid") as f:
            if int(f.read()) > 2:
                return None
        from torch._C import _instruction_counter as c
    except (OSError, ImportError):
        return None
    fd = c.start()
    return c if fd >= 0 and 0 < c.end(fd) < 2**62 else None


COUNTER = _counter()


@contextlib.contextmanager
def no_gc():
    """A collection in a timed region is noise: collect before, not during."""
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


def sample(fn) -> tuple[float, int | None]:
    """Seconds and instructions of one call."""
    fd = COUNTER.start() if COUNTER else -1
    t = time.perf_counter()
    fn()
    dt = time.perf_counter() - t
    return dt, COUNTER.end(fd) if COUNTER else None


class TracingClock:
    """Time in InstructionTranslator.run without compile_subgraph: symbolic
    execution only, no graph compile, codegen or guard build."""

    def __init__(self) -> None:
        from torch._dynamo.output_graph import OutputGraph
        from torch._dynamo.symbolic_convert import InstructionTranslator

        self.seconds = 0.0
        self._wrap(InstructionTranslator, "run", 1)
        self._wrap(OutputGraph, "compile_subgraph", -1)

    def _wrap(self, cls: type, name: str, sign: int) -> None:
        orig = getattr(cls, name)

        def timed(*args, **kwargs):
            t = time.perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                self.seconds += sign * (time.perf_counter() - t)

        setattr(cls, name, timed)


def summary(samples: list[tuple[float, int | None]], scale: int = 1) -> dict:
    """The minimum is the main number: other programs on the machine can only
    make a run slower. The median shows how noisy the run was."""
    times = sorted(s[0] / scale for s in samples)
    out = {"min": times[0], "median": times[len(times) // 2], "reps": len(times)}
    if samples[0][1] is not None:
        out["instructions"] = min(s[1] for s in samples) / scale
    return out


def error(e: BaseException) -> str:
    text = (str(e).strip().splitlines() or [""])[0]
    return f"{type(e).__name__}: {text[:200]}"
