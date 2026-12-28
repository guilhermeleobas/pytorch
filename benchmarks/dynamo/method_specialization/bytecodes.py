"""Worker: time each case of cases.py, in Dynamo (flag off and on) or in plain
CPython. Writes one JSON line when a case starts and one when it ends, so that
measure.py knows which case crashed the process.

    python bytecodes.py OUT.jsonl {dynamo,cpython} CPU [CASE...]
"""

import json
import sys
import time
import types

import cases
import clock

import torch


def dynamo(name: str) -> dict:
    from torch._dynamo.utils import counters

    modes = ("off", "on")
    for mode in modes:
        cases.setup(name, mode)  # records the graphs: the timed compiles replay them
    before = dict(counters["slot_graph"])
    cases.time_bytecode(name, "on")
    slot_graph = {
        k: v - before.get(k, 0)
        for k, v in counters["slot_graph"].items()
        if v != before.get(k, 0)
    }
    samples: dict[str, list] = {m: [] for m in modes}
    end = time.perf_counter() + 0.6
    with clock.no_gc():
        # Off and on alternate, so a slow period of the machine affects both.
        while len(samples["on"]) < 7 or (
            time.perf_counter() < end and len(samples["on"]) < 40
        ):
            for m in modes:
                samples[m].append(
                    clock.sample(lambda m=m: cases.time_bytecode(name, m))
                )
    return {
        **{m: clock.summary(s) for m, s in samples.items()},
        "slot_graph": slot_graph,
    }


def cpython(name: str) -> dict:
    case = cases.BY_NAME[name]
    fn = types.FunctionType(case.code(), {"__builtins__": __builtins__, **case.globals})
    args = case.inputs(torch.ones(3))

    def loop(k: int) -> None:
        for _ in range(k):
            fn(*args)

    loop(50)  # lets the adaptive interpreter specialize the bytecode
    k = max(1, int(0.004 / (clock.sample(lambda: loop(20))[0] / 20)))
    with clock.no_gc():
        samples = [clock.sample(lambda: loop(k)) for _ in range(15)]
    return {"cpython": clock.summary(samples, k)}


def main() -> None:
    out, mode, cpu, *names = sys.argv[1:]
    clock.pin(int(cpu))
    torch.set_num_threads(1)
    run = {"dynamo": dynamo, "cpython": cpython}[mode]
    with open(out, "a", buffering=1) as f:
        for name in names or list(cases.BY_NAME):
            f.write(json.dumps({"start": name}) + "\n")
            try:
                r = run(name)
            except Exception as e:
                r = {"error": clock.error(e)}
                torch._dynamo.reset()
            f.write(json.dumps({"name": name, **r}) + "\n")


if __name__ == "__main__":
    main()
