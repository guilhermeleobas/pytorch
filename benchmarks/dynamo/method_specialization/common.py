"""Paths, git helpers, and the summary numbers that the commit trailer and the
page both use."""

import datetime
import hashlib
import json
import math
import pathlib
import subprocess
import tomllib


ROOT = pathlib.Path(__file__).resolve().parent
CONFIG = tomllib.loads((ROOT / "config.toml").read_text())
TRAILER = "M-Cache-Bench"


def git(repo, *args: str, stdin: str | None = None, env: dict | None = None) -> str:
    r = subprocess.run(
        ["git", "-C", str(repo), *args],
        input=stdin,
        env=env,
        capture_output=True,
        text=True,
    )
    if r.returncode:
        raise SystemExit(f"git {' '.join(args)} failed:\n{r.stderr.strip()}")
    return r.stdout.strip()


# In the main .git folder: all worktrees share the results, and no commit has them.
RESULTS = (
    pathlib.Path(git(ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir"))
    / "m-cache-bench"
)


def code_key(repo, commit: str = "HEAD") -> str:
    """Identifies the code of a commit. A new message or author, or a change in
    benchmarks/, keeps the numbers. Any other change makes them old."""
    entries = git(repo, "ls-tree", "--full-tree", commit).splitlines()
    code = [e for e in entries if e.split("\t")[1] != "benchmarks"]
    return hashlib.sha256("\n".join(code).encode()).hexdigest()[:12]


def new_commits(repo, ref: str = "HEAD") -> list[str]:
    """The commits that must carry numbers, oldest first."""
    start = datetime.datetime.fromisoformat(CONFIG["enforce_after"])
    # Commits of PyTorch itself, which a rebase brings in, are on another remote.
    remotes = [f"--remotes={r}" for r in CONFIG["upstream_remotes"]]
    log = git(
        repo,
        "log",
        "--reverse",
        "--topo-order",
        "--format=%H %aI",
        ref,
        "--not",
        *remotes,
    )
    rows = [line.split() for line in log.splitlines()]
    return [c for c, date in rows if datetime.datetime.fromisoformat(date) >= start]


def result_path(key: str) -> pathlib.Path:
    return RESULTS / CONFIG["machine"] / f"{key}.json"


def load(key: str) -> dict | None:
    p = result_path(key)
    return json.loads(p.read_text()) if p.exists() else None


def save(path: pathlib.Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1))
    tmp.replace(path)


def geomean(xs: list[float]) -> float | None:
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


def summarize(cases: dict[str, dict], models: list[dict]) -> dict:
    """Per-line times of the bytecode cases, and the main numbers.

    A compile has a fixed cost. The floor case at two sizes gives it, and it is
    removed from each case. CPython has the same treatment: there it is the
    cost of the call and of the last line, x + 1."""
    lines: dict[str, dict] = {}
    big, small = cases.get("floor", {}), cases.get("floor small", {})
    for key in ("off", "on", "cpython"):
        if key not in big or key not in small:
            continue
        per = (big[key]["min"] - small[key]["min"]) / (big["n"] - small["n"])
        fixed = small[key]["min"] - small["n"] * per
        for name, c in cases.items():
            if key in c and not name.startswith("floor"):
                lines.setdefault(name, {})[key] = (c[key]["min"] - fixed) / c["n"]
    good = [
        v
        for v in lines.values()
        if all(v.get(k, 0) > 0 for k in ("off", "on", "cpython"))
    ]
    ok = [
        m
        for m in models
        if all("min" in m.get(k, {}) for k in ("off", "on_first", "on_warm"))
    ]
    vs = [m for m in ok if "min" in m["cpython"]]

    def ratio(rows, a, b, get=lambda x: x):
        return geomean([get(r[a]) / get(r[b]) for r in rows])

    t = lambda x: x["min"]  # noqa: E731
    return {
        "lines": lines,
        "cases_ok": len(good),
        "cases_total": len([n for n in cases if not n.startswith("floor")]),
        "on_vs_cpython": ratio(good, "on", "cpython"),
        "off_vs_cpython": ratio(good, "off", "cpython"),
        "speedup": ratio(good, "off", "on"),
        "models_ok": len(ok),
        "models_total": len(models),
        "models_first": ratio(ok, "off", "on_first", t),
        "models_warm": ratio(ok, "off", "on_warm", t),
        "models_on_vs_cpython": ratio(vs, "on_first", "cpython", t),
    }


def summarize_cpython_tests(files: dict[str, dict]) -> dict:
    """The geometric mean gives each file the same weight. The total does not: the
    few slowest tests decide it."""
    ok = [f for f in files.values() if f["on"] > 0 and f["off"] > 0]
    off, on = sum(f["off"] for f in ok), sum(f["on"] for f in ok)
    return {
        "speedup": geomean([f["off"] / f["on"] for f in ok]),
        "total_speedup": off / on if ok else None,
        "off": off,
        "on": on,
        "files_ok": len(ok),
        "files_total": len(files),
        "passed_off": sum(f["passed_off"] for f in files.values()),
        "passed_both": sum(f["passed_both"] for f in files.values()),
    }


def trailer(r: dict) -> str:
    s = r["summary"]

    def x(v: float | None) -> str:
        return "-" if v is None else f"{v:.0f}x" if v >= 100 else f"{v:.2f}x"

    tests = r.get("tests") or {}
    failed = {k: v["failed"] for k, v in tests.items()}
    return (
        f"code={r['key']} machine={r['machine']}"
        f" slower-than-cpython={x(s['on_vs_cpython'])} (flag off {x(s['off_vs_cpython'])})"
        f" bytecode-speedup={x(s['speedup'])}"
        f" model-speedup={x(s['models_first'])} ({s['models_ok']}/{s['models_total']} models)"
        f" failed-tests={failed.get('own', '-')}+{failed.get('flag_on', '-')}"
    )
