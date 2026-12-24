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

## Numbers for each commit, compared with CPython

How slow is Dynamo's symbolic execution compared with CPython, with method
specialization (`enable_method_specialization`) off and on? Each new commit on
the branch in `config.toml` carries its own numbers.

1. Commit. The post-commit hook starts `worker.py` in the background. It builds
   and measures every new commit that has no numbers, oldest first, in the
   worktree of `config.toml`, and updates the page, `dashboard/index.html`. Each
   commit takes about 8 minutes, plus the build.
2. Before a push, write the numbers in the commits:

   ```bash
   python3 benchmarks/dynamo/method_specialization/stamp.py
   ```

   It adds a short line to each message, and the data of the page
   (`dashboard/data.js`) to the newest commit. So a clone of the branch shows the
   numbers: open `dashboard/index.html`. The commits get new hashes: do not run it
   while another session commits to the branch.
3. Push. The pre-push hook (`check.py`) refuses a commit with no numbers, and a
   newest commit whose code changed after the measurement. `--no-verify` skips it.

The full results are in `m-cache-bench/` in the main `.git` folder, with the log
of the worker: all worktrees share them, and no commit has them. They stay valid
if you change the message of a commit or a file in `benchmarks/`. After any other
change, such as a rebase, the worker measures the commit again at the next commit.
A commit whose build or measurement fails is not tried again: to retry, delete
its file in `m-cache-bench/failed/`.

`measure.py` measures HEAD of a checkout that is already built.

### The hooks

Save these as executable files in `hooks/` in the main `.git` folder.

`post-commit`:

```sh
#!/bin/sh
# Measure each new commit on dynamo-ir-inline-cache in the background, for the
# numbers that pre-push requires. Log: .git/m-cache-bench/worker.log
branch=$(git symbolic-ref --quiet HEAD) || exit 0
case $(git rev-parse --abbrev-ref '@{upstream}' 2>/dev/null) in */dynamo-ir-inline-cache) ;; *) exit 0 ;; esac
worker="$(git rev-parse --show-toplevel)/benchmarks/dynamo/method_specialization/worker.py"
log="$(git rev-parse --git-common-dir)/m-cache-bench/worker.log"
[ -f "$worker" ] || exit 0
unset $(git rev-parse --local-env-vars)
mkdir -p "$(dirname "$log")"
setsid nohup python3 "$worker" "$branch" >>"$log" 2>&1 </dev/null &
```

`pre-push`:

```sh
#!/bin/sh
check="$(git rev-parse --show-toplevel)/benchmarks/dynamo/method_specialization/check.py"
[ ! -f "$check" ] || exec python3 "$check"
```

### What is measured

| | |
|---|---|
| Bytecodes | The cases of `cases.py`: Dynamo with the flag off and on, and CPython. Time for one repeated line, without the fixed cost of a compile. It includes the step of the simple bytecodes in the line, which `run.py` subtracts. |
| Models | GPT-2, BERT, Llama, Qwen2 and T5 with small configs. Symbolic execution only. CPython runs `forward` with fake tensors. |
| CPython tests | The files of `test/cpython/v3_13`: symbolic execution only, flag off and on. Each time is a first compile, so with the flag on it includes the time to record the graphs. |
| Tests | The method specialization tests, and some Dynamo tests with the flag on. |

- Each other time is the minimum of at least 7 runs, on one core, with no garbage
  collection. A measurement waits until the machine is quiet.
- The CPython number is the geometric mean, over the files, of flag off / flag on.
  A file counts only the tests that pass in both modes, so a fix that makes more
  tests pass can also move the number. The page shows how many pass, and the ratio
  of the total times, which a few slow tests decide.
- The CPython tests run with pytest-xdist, each worker on its own core. All runs of
  a test, off and on in turn, are on the same worker. Each time is the minimum of
  `cpython_reps` runs, or of 2 for a test that takes more than 2 seconds.
- A result from before the CPython tests were added has no number for them. To add
  it, run `measure.py` on a build of that commit: it measures only what is missing.
- If the cases change, the main numbers of old and new commits are not comparable:
  see `case_set` in the results.
- If `kernel.perf_event_paranoid` is 2 or less, the results also hold instruction
  counts. The page does not show them yet.
- Results from different machines stay apart. Set `machine` in `config.toml`.
