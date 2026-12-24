"""Write dashboard/data.js from the saved results. The page then opens as a local file."""

import json

import common
from common import git


def build(todo: list[str] = ()) -> None:
    """todo: the commits that still wait for a measurement."""
    rows = []
    for p in sorted(common.RESULTS.glob("*/*.json")):
        r = json.loads(p.read_text())
        # Computed again, so that a change in summarize() applies to old results.
        r["summary"] = common.summarize(r["cases"], r["models"])
        for c in r["cases"].values():
            for k in ("off", "on", "cpython"):
                c.pop(k, None)
        rows.append(r)
    rows.sort(key=lambda r: r["committed"])
    status = {
        "waiting": [git(common.ROOT, "log", "-1", "--format=%h %s", c) for c in todo],
        "failed": [
            p.read_text()[:300] for p in sorted(common.RESULTS.glob("failed/*.txt"))
        ],
    }
    text = "".join(
        f"window.{name}={json.dumps(v, separators=(',', ':'))};\n".replace("</", "<\\/")
        for name, v in (("RUNS", rows), ("STATUS", status))
    )
    (common.ROOT / "dashboard/data.js").write_text(text)
    print(f"{len(rows)} results -> {common.ROOT / 'dashboard/index.html'}")


if __name__ == "__main__":
    build()
