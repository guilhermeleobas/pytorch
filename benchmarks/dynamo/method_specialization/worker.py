"""Measure every new commit of a branch that has no numbers yet, oldest first,
in the worktree of config.toml. The post-commit hook starts it in the
background. If a worker already runs, that one also finds the new commit.

    python worker.py BRANCH
"""

import datetime
import fcntl
import pathlib
import subprocess
import sys

import common
import page
from common import CONFIG, git
from measure import measure


FAILED = common.RESULTS / "failed"


def pending(branch: str) -> list[str]:
    return [
        c
        for c in common.new_commits(common.ROOT, branch)
        if not common.load(key := common.code_key(common.ROOT, c))
        and not (FAILED / f"{key}.txt").exists()
    ]


def run(commit: str) -> None:
    repo = pathlib.Path(CONFIG["worktree"]).expanduser()
    if git(repo, "rev-parse", "--git-common-dir") == ".git":
        raise SystemExit(f"{repo} is a main checkout, not a worktree.")
    git(repo, "checkout", "--quiet", "--force", "--detach", commit)
    git(repo, "submodule", "update", "--init", "--recursive", "--quiet")
    r = subprocess.run(
        CONFIG["build"],
        shell=True,
        cwd=repo,
        capture_output=True,
        text=True,
        errors="replace",
    )
    if r.returncode:
        raise SystemExit(f"The build failed:\n{(r.stdout + r.stderr)[-5000:]}")
    measure(repo, build_check=False)  # it was built just now


def main() -> None:
    branch = sys.argv[1]
    FAILED.mkdir(parents=True, exist_ok=True)
    while todo := pending(branch):
        with open(common.RESULTS / "worker.lock", "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            commit = todo[0]
            title = git(common.ROOT, "log", "-1", "--format=%h %s", commit)
            print(
                f"#### {datetime.datetime.now():%F %T} {title} ({len(todo)} to do)",
                flush=True,
            )
            page.build(todo)
            try:
                run(commit)
            except (Exception, SystemExit) as e:
                print(f"FAILED: {e}", flush=True)
                key = common.code_key(common.ROOT, commit)
                (FAILED / f"{key}.txt").write_text(f"{title}\n{e}\n")
    page.build()


if __name__ == "__main__":
    main()
