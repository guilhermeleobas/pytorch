# Slot graph microbenchmarks

How long Dynamo takes to trace one bytecode, with the slot graphs
(`torch._dynamo.config.enable_method_specialization`) off and on, and how that compares
with CPython.

```bash
python benchmarks/dynamo/method_specialization/run.py                               # every case
python benchmarks/dynamo/method_specialization/run.py --filter 'COMPARE_OP|tuple'   # cases whose name matches
```

- `cases.py`: the cases, named `OPCODE(operands)` ("input" marks a graph
  input with a source; the other operands are locals). Each is a function that
  repeats one line N times, so Dynamo traces that bytecode N times in one
  frame. They are an asv-style benchmark, `time_bytecode(case, cache)` with
  `params` and `setup`, so asv or pyperf can run them too.
- `run.py`: times each case with `Timer.blocked_autorange`, then prints the time
  per repeated line (compile time minus the fixed cost and the `floor` line, over
  N) and the `slot_graph` counters of one compile with the flag on.
- `measure.py`: measures a commit in a checkout that is already built, with
  `bytecodes.py`, `models.py` and the tests of `config.toml`. The results go to
  `slot-graph-bench/` in the main `.git` folder.
- `page.py`: writes those results to `dashboard/data.js`. Open
  `dashboard/index.html` to see them; it needs no server.

| | |
|---|---|
| Bytecodes | The cases of `cases.py`: Dynamo with the flag off and on, and CPython. Time for one repeated line, without the fixed cost of a compile. It includes the step of the simple bytecodes in the line, which `run.py` subtracts. |
| Models | GPT-2, BERT, Llama, Qwen2 and T5 with small configs. Symbolic execution only. CPython runs `forward` with fake tensors. |
| Tests | The slot graph tests, and some Dynamo tests with the flag on. |

Each time is the minimum of at least 7 runs, on one core, with no garbage
collection. A measurement waits until the machine is quiet.
