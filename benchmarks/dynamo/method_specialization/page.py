"""The data of the page. dashboard/data.js is in git: stamp.py updates it before
a push, so a clone shows the numbers. dashboard/live.js is not: the worker
updates it all the time, and on this machine the page uses it instead.

    python page.py    # update live.js
"""

import json

import common
from common import git, ROOT


DATA = ROOT / "dashboard/data.js"


def runs() -> list[dict]:
    newest: dict[tuple[str, str], dict] = {}
    for p in common.RESULTS.glob("*/*.json"):
        r = json.loads(p.read_text())
        # An amend or a rebase keeps the author date: only the last version counts.
        old = newest.get(k := (r["machine"], r["committed"]))
        if old is None or old["measured"] < r["measured"]:
            newest[k] = r
    rows = [newest[k] for k in sorted(newest)]
    before: dict[str, dict] = {}
    for r in rows:
        r.pop("commit", None)  # it changes with the message: the page shows the key
        # Computed again, so that a change in summarize() applies to old results.
        r["summary"] = common.summarize(r["cases"], r["models"])
        if "cpython_tests" in r:
            files = r["cpython_tests"]
            r["summary"]["cpython_tests"] = common.summarize_cpython_tests(files)
        for c in r["cases"].values():
            for k in ("off", "on", "cpython"):
                c.pop(k, None)
        last = before.get(r["machine"], {})
        failures = {k: t.pop("failures") for k, t in r["tests"].items()}
        for k, names in failures.items():
            r["tests"][k]["new"] = sorted(set(names) - set(last.get(k, names)))
        before[r["machine"]] = failures
    return rows


def data() -> str:
    """One line for each result, for small diffs."""
    lines = ",\n".join(json.dumps(r, separators=(",", ":")) for r in runs())
    return f"window.RUNS=[\n{lines}\n];\n".replace("</", "<\\/")


def build(todo: list[str] = ()) -> None:
    """todo: the commits that still wait for a measurement."""
    status = {
        "waiting": [git(ROOT, "log", "-1", "--format=%h %s", c) for c in todo],
        "failed": [
            p.read_text().splitlines()[0]
            for p in sorted(common.RESULTS.glob("failed/*.txt"))
        ],
    }
    text = data() + f"window.STATUS={json.dumps(status)};\n".replace("</", "<\\/")
    (ROOT / "dashboard/live.js").write_text(text)


if __name__ == "__main__":
    build()
    print(ROOT / "dashboard/index.html")
