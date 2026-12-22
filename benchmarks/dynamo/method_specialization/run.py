"""Runs the cases of cases.py (time_bytecode) with torch.utils.benchmark, the
method specialization off and on, and prints the time per repeated line, grouped
by opcode (polyfill cases in their own group) and sorted by speedup in each group.

    python benchmarks/dynamo/method_specialization/run.py [--filter REGEX] [--min-run-time S]
"""

import argparse
import collections
import contextlib
import dis
import os
import re
import sys
import time

import torch
from torch._dynamo.symbolic_convert import (
    InliningInstructionTranslator,
    InstructionTranslatorBase,
)
from torch._dynamo.utils import counters
from torch.utils.benchmark import Timer


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cases


def label(inst) -> str:
    if inst.opname == "BINARY_OP":
        return f"BINARY_OP({dis._nb_ops[inst.arg][1]})"
    arg = inst.argval
    if (
        inst.opcode not in dis.hasjump
        and isinstance(arg, (str, int))
        and not isinstance(arg, bool)
        and len(str(arg)) < 30
    ):
        return f"{inst.opname}({arg})"
    return inst.opname


@contextlib.contextmanager
def profile_inlined_steps():
    """Self time (nested steps left out) and m_cache counter changes of each
    bytecode traced in an inlined frame, keyed by label(inst)."""
    stats = collections.defaultdict(
        lambda: {"us": 0.0, "count": 0, "m_cache": collections.Counter()}
    )
    stack = []  # per running step: [time of nested steps, counters of nested steps]
    step = InstructionTranslatorBase.step

    def timed_step(self):
        ip = self.instruction_pointer
        if ip is None or not isinstance(self, InliningInstructionTranslator):
            return step(self)
        inst = self.instructions[ip]
        before = collections.Counter(counters["m_cache"])
        stack.append([0.0, collections.Counter()])
        t0 = time.perf_counter()
        try:
            return step(self)
        finally:
            dt = time.perf_counter() - t0
            nested_t, nested_c = stack.pop()
            delta = collections.Counter(counters["m_cache"])
            delta.subtract(before)
            s = stats[label(inst)]
            s["us"] += (dt - nested_t) * 1e6
            s["count"] += 1
            s["m_cache"].update(
                {k: v - nested_c[k] for k, v in delta.items() if v - nested_c[k]}
            )
            if stack:
                stack[-1][0] += dt
                stack[-1][1].update(+delta)

    InstructionTranslatorBase.step = timed_step
    try:
        yield stats
    finally:
        InstructionTranslatorBase.step = step


def polyfill_breakdown(name: str, repeat: int = 5) -> dict[str, dict]:
    """Per bytecode in the inlined frames, per repeated line: us off and on, count, m_cache."""
    out, div = {}, repeat * cases.BY_NAME[name].n
    for cache in ("off", "on"):
        with profile_inlined_steps() as stats:
            for _ in range(repeat):
                cases.time_bytecode(name, cache)
        for k, v in stats.items():
            row = out.setdefault(
                k, {"off": 0.0, "on": 0.0, "count": v["count"] / div, "m_cache": {}}
            )
            row[cache] = v["us"] / div
            if cache == "on":
                row["m_cache"] = {
                    c.removeprefix("m_cache_"): round(n / div, 1)
                    for c, n in v["m_cache"].items()
                    if n
                }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--filter", default=".", help="regex on the case names (default: all)"
    )
    p.add_argument(
        "--min-run-time",
        type=float,
        default=0.5,
        help="seconds per case and cache value",
    )
    p.add_argument(
        "--polyfill-rows",
        type=int,
        default=8,
        help="bytecodes shown under each polyfill case",
    )
    a = p.parse_args()
    floors = ("floor", "floor small")
    names = [
        n
        for n in cases.time_bytecode.params[0]
        if n in floors or re.search(a.filter, n)
    ]
    results, hits, errors = {}, {}, {}
    for name in list(names):
        for cache in cases.time_bytecode.params[1]:
            try:
                cases.setup(name, cache)
            except Exception as e:
                errors[name] = (
                    f"cache {cache}: {type(e).__name__}: {str(e).strip().splitlines()[0][:120]}"
                )
                torch._dynamo.reset()  # a failed frame must not keep its cache entries
                names.remove(name)
                break
            before = dict(counters["m_cache"])
            cases.time_bytecode(name, cache)
            if cache == "on":
                hits[name] = {
                    k.removeprefix("m_cache_"): v - before.get(k, 0)
                    for k, v in counters["m_cache"].items()
                    if v != before.get(k, 0)
                }
            timer = Timer(
                "time_bytecode(case, cache)",
                globals={
                    "time_bytecode": cases.time_bytecode,
                    "case": name,
                    "cache": cache,
                },
                label="ms per compile",
                sub_label=name,
                description=f"cache {cache}",
                num_threads=torch.get_num_threads(),
            )
            results[name, cache] = timer.blocked_autorange(min_run_time=a.min_run_time)

    # The floor case at two sizes gives the fixed cost of a compile and the
    # cost of one floor line (a LOAD_FAST + POP_TOP step). Per line is then the
    # compile time minus the fixed cost, over the lines, minus a floor line.
    big, small = (cases.BY_NAME[f] for f in floors)
    fixed, floor_line = {}, {}
    for c in ("off", "on"):
        tb, ts = results[big.name, c].median, results[small.name, c].median
        floor_line[c] = (tb - ts) / (big.n - small.n)
        fixed[c] = ts - small.n * floor_line[c]

    def per_line(name: str, cache: str) -> float:
        n = cases.BY_NAME[name].n
        return (
            (results[name, cache].median - fixed[cache]) / n - floor_line[cache]
        ) * 1e6

    def speedup(name: str) -> float:
        on = per_line(name, "on")
        return per_line(name, "off") / on if on > 0 else 1.0

    def group(name: str) -> str:
        return "polyfill" if name.endswith("[polyfill]") else name.split("(")[0]

    groups: dict[str, list[str]] = {}
    for n in sorted((n for n in names if n not in floors), key=speedup, reverse=True):
        groups.setdefault(group(n), []).append(n)
    groups = dict(sorted(groups.items(), key=lambda kv: (kv[0] == "polyfill", kv[0])))
    print(
        f"fixed compile cost: {fixed['off'] * 1e3:.1f} ms off, {fixed['on'] * 1e3:.1f} ms on; floor line: {floor_line['off'] * 1e6:.1f} us off, {floor_line['on'] * 1e6:.1f} us on"
    )
    print(
        "per line = (compile - fixed cost) / repeated lines - floor line; speedup = off / on per line"
    )
    print(
        "m_cache: counters of one compile with the cache on (hit = replayed a stored graph, skip = never stored,"
    )
    print(
        "          replay_error = replay failed, unsupported = no cache key, - = no cached function reached)"
    )
    print(
        "polyfill rows: bytecodes traced inside the polyfill, slowest first, per repeated line: 'xN' = times traced,"
    )
    print(
        "               us = self time (nested frames left out; the profiler adds some time), m_cache counters\n"
    )
    w = max(len(n) for n in [*names, *errors]) + 2
    print(
        f"{'case':{w}s} {'us/line off':>12s} {'us/line on':>11s} {'speedup':>8s}  m_cache"
    )
    for g, ns in groups.items():
        print(f"\n{g}")
        for n in ns:
            print(
                f"  {n:{w - 2}s} {per_line(n, 'off'):12.1f} {per_line(n, 'on'):11.1f} {speedup(n):7.2f}x  {hits[n] or '-'}"
            )
            if g != "polyfill":
                continue
            rows = polyfill_breakdown(n)
            for k, r in sorted(rows.items(), key=lambda kv: -kv[1]["off"])[
                : a.polyfill_rows
            ]:
                sp = r["off"] / r["on"] if r["on"] > 0 else 1.0
                row = f"{k} x{r['count']:g}"
                print(
                    f"      {row:{w - 6}s} {r['off']:12.1f} {r['on']:11.1f} {sp:7.2f}x  {r['m_cache'] or '-'}"
                )
    if errors:
        print("\nerrors")
    for n, err in errors.items():
        print(f"  {n:{w - 2}s} ERROR with {err}")


if __name__ == "__main__":
    main()
