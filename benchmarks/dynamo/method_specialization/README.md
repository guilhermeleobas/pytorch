# Method specialization bytecode microbenchmarks

How long Dynamo takes to trace one bytecode, with the method specialization
(`torch._dynamo.config.enable_method_specialization`) off and on, timed with
`torch.utils.benchmark`. The table is printed to the terminal; nothing is saved.

```bash
benchmarks/dynamo/method_specialization/run.sh                               # every case
benchmarks/dynamo/method_specialization/run.sh --filter 'COMPARE_OP|tuple'   # cases whose name matches
```

- `cases.py`: the cases, named `OPCODE(operands)` ("input" marks a graph
  input with a source; the other operands are locals). Each is a function that
  repeats one line N times, so Dynamo traces that bytecode N times in one
  frame. They are an asv-style benchmark, `time_bytecode(case, cache)` with
  `params` and `setup`, so asv or pyperf can run them too. Each compile uses a
  new code object (`code.replace()`), so the IR cache stays warm:
  `torch._dynamo.reset()` would clear it.
- `run.py`: times one compile of each case with `Timer.blocked_autorange`,
  then prints the time per repeated line (compile time minus the fixed cost
  and the `floor` line, over N), grouped by opcode, and the `m_cache`
  counters of one compile with the cache on.

## Call stack viewer

```bash
pip install textual
benchmarks/dynamo/method_specialization/view.sh
```

For each case of `coverage_trace.py`, the call stack of the Dynamo frames that
run while Dynamo steps one bytecode, in a terminal viewer. A frame labeled
`@m_cached <fn>` is a function with the decorator; the color of the other
frames tells if they run inside one: green (graph stored), orange (recorded,
not stored), grey (decorated, no recording), red (outside any `@m_cached`
call; bold `[w]` = work no decorated function covers). The JSON goes to a
temporary file that is deleted on exit.

- `coverage_trace.py`: traces the cases with `sys.setprofile`, writes JSON.
- `coverage_view.py`: the textual viewer (`q` quit, `e` expand all, `c`
  collapse, `w` open only the path to cached calls and red work, `m` hide
  step machinery).
