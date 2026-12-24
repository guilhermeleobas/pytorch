"""Write the numbers of every new commit on the current branch in its message,
as a trailer. Does not measure: worker.py does. Only the messages change: the
files, the index, the authors and the dates stay the same.

    python stamp.py [--repo DIR]
"""

import argparse
import os
import pathlib

import common
import page
from common import git


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--repo", default=".")
    repo = pathlib.Path(p.parse_args().repo)
    head = git(repo, "rev-parse", "HEAD")
    new = common.new_commits(repo)
    results = {c: common.load(common.code_key(repo, c)) for c in new}
    if missing := [c for c in new if results[c] is None]:
        titles = [git(repo, "log", "-1", "--format=  %h %s", c) for c in missing]
        raise SystemExit(
            "\n".join(
                [
                    "These commits are not measured yet:",
                    *titles,
                    "",
                    f"Progress: {common.RESULTS}/worker.log",
                ]
            )
        )
    if not new:
        raise SystemExit("There are no new commits.")
    moved: dict[str, str] = {}  # old commit -> new commit
    for c in git(
        repo, "rev-list", "--reverse", "--topo-order", f"{new[0]}^..HEAD"
    ).splitlines():
        old = message = git(repo, "log", "-1", "--format=%B", c)
        if r := results.get(c):
            message = git(
                repo,
                "interpret-trailers",
                "--if-exists",
                "replace",
                "--trailer",
                f"{common.TRAILER}: {common.trailer(r)}",
                stdin=message + "\n",
            )
        parents = git(repo, "log", "-1", "--format=%P", c).split()
        if message == old and not any(q in moved for q in parents):
            continue
        fields = git(
            repo, "log", "-1", "--format=%an%n%ae%n%aI%n%cn%n%ce%n%cI", c
        ).splitlines()
        names = [
            f"GIT_{who}_{what}"
            for who in ("AUTHOR", "COMMITTER")
            for what in ("NAME", "EMAIL", "DATE")
        ]
        moved[c] = git(
            repo,
            "commit-tree",
            c + "^{tree}",
            *(x for q in parents for x in ("-p", moved.get(q, q))),
            "-F",
            "-",
            stdin=message + "\n",
            env={**os.environ, **dict(zip(names, fields))},
        )
        if r:
            r["commit"] = moved[c]
    if not moved:
        print("All new commits already carry their numbers.")
        return
    # Fails if another process moved HEAD in the meantime.
    git(repo, "update-ref", "-m", "m-cache-bench: stamp", "HEAD", moved[head], head)
    for r in results.values():
        common.save(common.result_path(r["key"]), r)
    page.build()
    print(
        git(
            repo,
            "log",
            "--reverse",
            "--format=%h %s%n    %(trailers:key=M-Cache-Bench)",
            f"-{len(moved)}",
        )
    )


if __name__ == "__main__":
    main()
