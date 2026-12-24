"""Write the numbers of every new commit on the current branch in its message,
as a trailer, and the data of the page in the newest commit. Does not measure:
worker.py does. No other file changes, and authors and dates stay the same.

    python stamp.py
"""

import os
import tempfile

import common
import page
from common import git, ROOT


IDENTITY = [
    f"GIT_{who}_{what}"
    for who in ("AUTHOR", "COMMITTER")
    for what in ("NAME", "EMAIL", "DATE")
]


def message(commit: str, result: dict | None) -> str:
    text = git(ROOT, "log", "-1", "--format=%B", commit)
    if result is None:
        return text
    line = f"{common.TRAILER}: {common.trailer(result)}"
    return git(
        ROOT,
        "interpret-trailers",
        "--if-exists",
        "replace",
        "--trailer",
        line,
        stdin=text + "\n",
    )


def tree_with(commit: str, entry: str) -> str:
    """The tree of commit with one file replaced."""
    with tempfile.TemporaryDirectory() as d:
        env = {**os.environ, "GIT_INDEX_FILE": f"{d}/index"}
        git(ROOT, "read-tree", commit, env=env)
        git(ROOT, "update-index", "--add", "--cacheinfo", entry, env=env)
        return git(ROOT, "write-tree", env=env)


def main() -> None:
    head = git(ROOT, "rev-parse", "HEAD")
    new = common.new_commits(ROOT)
    if not new:
        raise SystemExit("There are no new commits.")
    results = {c: common.load(common.code_key(ROOT, c)) for c in new}
    if missing := [c for c in new if results[c] is None]:
        titles = [git(ROOT, "log", "-1", "--format=  %h %s", c) for c in missing]
        log = f"Progress: {common.RESULTS}/worker.log"
        raise SystemExit(
            "\n".join(["These commits are not measured yet:", *titles, "", log])
        )

    page.build()
    page.DATA.write_text(page.data())
    path = page.DATA.relative_to(git(ROOT, "rev-parse", "--show-toplevel"))
    entry = f"100644,{git(ROOT, 'hash-object', '-w', str(page.DATA))},{path}"

    moved: dict[str, str] = {}  # old commit -> new commit
    for c in git(
        ROOT, "rev-list", "--reverse", "--topo-order", f"{new[0]}^..HEAD"
    ).splitlines():
        text = message(c, results.get(c))
        old_tree = git(ROOT, "rev-parse", c + "^{tree}")
        tree = tree_with(c, entry) if c == head else old_tree
        parents = git(ROOT, "log", "-1", "--format=%P", c).split()
        same = tree == old_tree and text == git(ROOT, "log", "-1", "--format=%B", c)
        if same and not any(q in moved for q in parents):
            continue
        fields = git(ROOT, "log", "-1", "--format=%an%n%ae%n%aI%n%cn%n%ce%n%cI", c)
        env = {**os.environ, **dict(zip(IDENTITY, fields.splitlines()))}
        args = [x for q in parents for x in ("-p", moved.get(q, q))]
        moved[c] = git(
            ROOT, "commit-tree", tree, *args, "-F", "-", stdin=text + "\n", env=env
        )
    if not moved:
        print("All new commits already carry their numbers.")
        return
    # Fails if another process moved HEAD in the meantime.
    git(ROOT, "update-ref", "-m", "m-cache-bench: stamp", "HEAD", moved[head], head)
    git(ROOT, "update-index", "--add", "--cacheinfo", entry)
    show = f"--format=%h %s%n    %(trailers:key={common.TRAILER})"
    print(git(ROOT, "log", "--reverse", show, f"-{len(moved)}"))


if __name__ == "__main__":
    main()
