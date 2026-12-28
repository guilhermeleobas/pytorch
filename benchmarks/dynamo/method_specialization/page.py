"""Write dashboard/data.js, the data of the page, from the saved results.
Open dashboard/index.html to see it.

    python page.py
"""

import json

import common
from common import ROOT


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
        for c in r["cases"].values():
            for k in ("off", "on", "cpython"):
                c.pop(k, None)
        last = before.get(r["machine"], {})
        failures = {k: t.pop("failures") for k, t in r["tests"].items()}
        for k, names in failures.items():
            r["tests"][k]["new"] = sorted(set(names) - set(last.get(k, names)))
        before[r["machine"]] = failures
    return rows


def main() -> None:
    # One line for each result, for small diffs.
    lines = ",\n".join(json.dumps(r, separators=(",", ":")) for r in runs())
    DATA.write_text(f"window.RUNS=[\n{lines}\n];\n".replace("</", "<\\/"))
    print(ROOT / "dashboard/index.html")


if __name__ == "__main__":
    main()
