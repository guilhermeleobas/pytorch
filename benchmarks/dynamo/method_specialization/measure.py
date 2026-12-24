"""Measure the commit at HEAD of a built PyTorch checkout, and save the result.
Does nothing if that code already has a result.

    python measure.py [--repo DIR] [--force] [--skip-tests]
"""

import argparse
import datetime
import fcntl
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import common
from common import CONFIG, git, ROOT


WORK = ROOT / "work"
FLAG = "TORCH_DYNAMO_ENABLE_METHOD_SPECIALIZATION"


def python_of(repo: pathlib.Path) -> str:
    for p in (repo / ".pixi/envs/pytorch313/bin/python", repo / ".venv/bin/python"):
        if p.exists():
            return str(p)
    raise SystemExit(f"No Python environment in {repo}. Use --python.")


def check_build(repo: pathlib.Path, python: str, file_times: bool) -> dict:
    code = (
        "import json, sys, torch, torch._C as c\n"
        "try: import transformers; t = transformers.__version__\n"
        "except ImportError: t = None\n"
        "print(json.dumps([torch.__file__, c.__file__, sys.version.split()[0], t]))"
    )
    r = subprocess.run([python, "-c", code], capture_output=True, text=True, cwd=WORK)
    if r.returncode:
        raise SystemExit(f"Cannot import torch:\n{r.stderr[-2000:]}")
    torch_file, lib, py, transformers = json.loads(r.stdout.splitlines()[-1])
    if not pathlib.Path(torch_file).resolve().is_relative_to(repo):
        raise SystemExit(
            f"This Python imports torch from {torch_file}, not from {repo}."
        )
    if transformers != CONFIG["transformers"]:
        raise SystemExit(
            f"transformers is {transformers}, but config.toml needs {CONFIG['transformers']}:\n"
            f"{python} -m pip install transformers=={CONFIG['transformers']}"
        )
    env = {"python": py, "transformers": transformers}
    if not file_times:
        return env
    built = os.path.getmtime(lib)
    files = git(
        repo, "ls-files", "torch/csrc", "c10", "build_variables.bzl"
    ).splitlines()
    newer = [f for f in files if os.path.getmtime(repo / f) > built]
    if newer:
        raise SystemExit(
            f"The build is older than {len(newer)} C++ files (for example {newer[0]}).\n"
            "Build PyTorch again, or use --no-build-check if only the file times changed."
        )
    return env


def wait_until_quiet(minutes: int = 20) -> float:
    """Other programs share the caches and the clock speed, also when the timed
    code has its own core."""
    for _ in range(minutes * 6):
        if (load := os.getloadavg()[0]) < CONFIG["max_load"]:
            return load
        print(
            f"The load is {load:.1f}: waiting for less than {CONFIG['max_load']}",
            flush=True,
        )
        time.sleep(10)
    raise SystemExit("The machine is too busy to measure.")


def run_bytecodes(python: str, mode: str) -> dict[str, dict]:
    """A case that crashes the process is recorded, and the rest continue."""
    names = subprocess.run(
        [python, "-c", "import cases; print('\\n'.join(cases.BY_NAME))"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    ).stdout.splitlines()
    out, done = WORK / f"{mode}.jsonl", {}
    while todo := [n for n in names if n not in done]:
        out.unlink(missing_ok=True)
        r = subprocess.run(
            [python, "bytecodes.py", str(out), mode, str(CONFIG["cpu"]), *todo],
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        started = None
        for row in map(
            json.loads, out.read_text().splitlines() if out.exists() else []
        ):
            if "start" in row:
                started = row["start"]
            else:
                done[row.pop("name")] = row
        if r.returncode:
            if started is None or started in done:
                raise SystemExit(f"bytecodes.py failed:\n{r.stderr[-2000:]}")
            done[started] = {"error": f"the process crashed (exit code {r.returncode})"}
    return done


def run_models(python: str) -> list[dict]:
    names = ("GPT-2", "BERT", "Llama", "Qwen2", "T5")
    rows, out = [], WORK / "model.json"
    for name in names:
        out.unlink(missing_ok=True)
        r = subprocess.run(
            [python, "models.py", str(out), name, str(CONFIG["cpu"])],
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        if r.returncode:
            last = (r.stderr.strip().splitlines() or ["no output"])[-1]
            rows.append(
                {"name": name, "error": f"exit code {r.returncode}: {last[:200]}"}
            )
        else:
            rows.append(json.loads(out.read_text()))
    return rows


def run_tests(repo: pathlib.Path, python: str, paths: list[str], flag: bool) -> dict:
    report = WORK / "junit.xml"
    report.unlink(missing_ok=True)
    paths = [p for p in paths if (repo / p).exists()]
    r = subprocess.run(
        [
            python,
            "-m",
            "pytest",
            "-q",
            "-n",
            str(CONFIG["test_workers"]),
            f"--junitxml={report}",
            "-p",
            "no:cacheprovider",
            *paths,
        ],
        capture_output=True,
        text=True,
        cwd=repo,
        env={**os.environ, FLAG: "1" if flag else "0"},
    )
    if not report.exists():
        raise SystemExit(f"pytest wrote no report:\n{(r.stdout + r.stderr)[-2000:]}")
    passed, failed = 0, []
    for t in ET.parse(report).iter("testcase"):
        if t.find("failure") is not None or t.find("error") is not None:
            failed.append(f"{t.get('classname')}.{t.get('name')}")
        elif t.find("skipped") is None:
            passed += 1
    return {"passed": passed, "failed": len(failed), "failures": sorted(failed)}


def run_cpython_tests(repo: pathlib.Path, python: str) -> dict[str, dict]:
    """Tracing time of each file, flag off and on, over the tests that pass in both."""
    out = WORK / "cpython.json"
    out.unlink(missing_ok=True)
    folder = repo / CONFIG["cpython_tests"]
    files = sorted(str(p.relative_to(repo)) for p in folder.rglob("test_*.py"))
    workers = ["-n", str(CONFIG["cpython_workers"]), "--dist", "worksteal"]
    plugins = ["-p", "cpython_tests", "-p", "no:cacheprovider"]
    r = subprocess.run(
        [python, "-bb", "-m", "pytest", "-q", *workers, *plugins, *files],
        capture_output=True,
        text=True,
        errors="replace",
        cwd=repo,
        env={
            **os.environ,
            "PYTORCH_TEST_WITH_DYNAMO": "1",
            "PYTHONPATH": str(ROOT),
            "M_CACHE_BENCH_OUT": str(out),
            "M_CACHE_BENCH_CPU": str(CONFIG["cpu"]),
            "M_CACHE_BENCH_REPS": str(CONFIG["cpython_reps"]),
        },
    )
    # 0: all tests passed, 1: some failed. Any other code is an incomplete run.
    if r.returncode not in (0, 1) or not out.exists():
        raise SystemExit(f"The CPython tests failed:\n{(r.stdout + r.stderr)[-2000:]}")
    results = {
        f: {"passed_off": 0, "passed_both": 0, "off": 0.0, "on": 0.0} for f in files
    }
    for test, rows in json.loads(out.read_text()).items():
        if not rows:
            print(f"Crashed or did not end: {test}", flush=True)
            continue
        f = results[test.split("::")[0]]
        off = [r for r in rows if not r[0]]
        on = [r for r in rows if r[0]]
        if not all(ok for _, ok, _ in off):
            continue
        f["passed_off"] += 1
        if all(ok for _, ok, _ in on):
            f["passed_both"] += 1
            f["off"] += min(s for _, _, s in off)
            f["on"] += min(s for _, _, s in on)
    return {pathlib.Path(f).stem: r for f, r in results.items()}


def measure(
    repo: pathlib.Path,
    python: str | None = None,
    *,
    force: bool = False,
    tests: bool = True,
    build_check: bool = True,
) -> dict:
    repo = pathlib.Path(git(repo, "rev-parse", "--show-toplevel")).resolve()
    key = common.code_key(repo)
    old = None if force else common.load(key)
    if old and "cpython_tests" in old:
        print(f"This code already has numbers: {common.result_path(key)}")
        return old
    if git(
        repo,
        "status",
        "--porcelain",
        "--untracked-files=no",
        "--ignore-submodules",
        "--",
        ":/",
        ":(top,exclude)benchmarks",
    ):
        raise SystemExit(
            "The checkout has changes that are not committed, so the numbers would\n"
            "not belong to the commit. Commit them, or measure in a clean worktree."
        )
    WORK.mkdir(exist_ok=True)
    with open(WORK / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # two runs at once would disturb each other
        python = python or python_of(repo)
        env = check_build(repo, python, build_check)
        load = wait_until_quiet()

        def step(text: str) -> None:
            print(f"[{datetime.datetime.now():%H:%M:%S}] {text}", flush=True)

        step("CPython tests")
        cpython_tests = run_cpython_tests(repo, python)
        if old:  # measured before the CPython tests were part of the results
            if common.code_key(repo) != key:
                raise SystemExit(
                    "HEAD changed during the measurement. Nothing was saved."
                )
            common.save(
                common.result_path(key), {**old, "cpython_tests": cpython_tests}
            )
            return common.load(key)
        wait_until_quiet()
        step("bytecodes in Dynamo")
        cases = run_bytecodes(python, "dynamo")
        step("bytecodes in CPython")
        for name, r in run_bytecodes(python, "cpython").items():
            err = r.pop("error", None)
            cases[name].update(r, **({"cpython_error": err} if err else {}))
        sizes = subprocess.run(
            [
                python,
                "-c",
                "import cases, json; print(json.dumps({c.name: c.n for c in cases.CASES}))",
            ],
            capture_output=True,
            text=True,
            cwd=ROOT,
            check=True,
        ).stdout
        for name, n in json.loads(sizes).items():
            cases[name]["n"] = n
        step("models")
        models = run_models(python)
        results = {}
        if tests:
            step("tests")
            results["own"] = run_tests(repo, python, CONFIG["own_tests"], False)
            results["flag_on"] = run_tests(repo, python, CONFIG["flag_on_tests"], True)
        step("done")
    if common.code_key(repo) != key:
        raise SystemExit("HEAD changed during the measurement. Nothing was saved.")
    result = {
        "key": key,
        "commit": git(repo, "rev-parse", "HEAD"),
        "subject": git(repo, "log", "-1", "--format=%s"),
        "committed": git(repo, "log", "-1", "--format=%aI"),
        "measured": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "machine": CONFIG["machine"],
        "load": round(load, 1),
        "case_set": hashlib.sha256((ROOT / "cases.py").read_bytes()).hexdigest()[:8],
        **env,
        "cases": cases,
        "models": models,
        "tests": results,
        "cpython_tests": cpython_tests,
        "summary": common.summarize(cases, models),
    }
    common.save(common.result_path(key), result)
    print(f"Saved {common.result_path(key)}")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--repo", default=".", help="the PyTorch checkout (default: this folder)"
    )
    p.add_argument("--python", help="default: the environment in the checkout")
    p.add_argument("--force", action="store_true", help="measure again")
    p.add_argument("--skip-tests", action="store_true")
    p.add_argument("--no-build-check", action="store_true")
    a = p.parse_args()
    r = measure(
        pathlib.Path(a.repo),
        a.python,
        force=a.force,
        tests=not a.skip_tests,
        build_check=not a.no_build_check,
    )
    print(common.trailer(r))


if __name__ == "__main__":
    sys.exit(main())
