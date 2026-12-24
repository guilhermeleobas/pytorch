"""The pre-push check: each new commit on the branch must carry its numbers.
Reads the lines that git gives to a pre-push hook. Other branches always pass.

- The newest commit: its trailer must match its code.
- The commits below it: a trailer is sufficient. A rebase changes their code,
  and to build and measure each one again takes long.
- Commits written before enforce_after in config.toml pass.
"""

import re
import sys

import common
from common import CONFIG, git


def trailer_key(commit: str) -> str | None:
    values = git(
        ".", "log", "-1", f"--format=%(trailers:key={common.TRAILER},valueonly)", commit
    )
    m = re.search(r"code=([0-9a-f]{12})", values)
    return m and m[1]


def problems(local: str) -> list[str]:
    out = []
    for c in common.new_commits(".", local):
        have = trailer_key(c)
        title = git(".", "log", "-1", "--format=%h %s", c)
        if have is None:
            out.append(f"{title}\n    has no numbers")
        elif c == local and have != common.code_key(".", c):
            out.append(f"{title}\n    the code changed after the measurement")
    return out


def main() -> int:
    bad = []
    for line in sys.stdin:
        _, local, remote_ref, _ = line.split()
        if remote_ref == f"refs/heads/{CONFIG['branch']}" and set(local) != {"0"}:
            bad += problems(local)
    if bad:
        print("Push refused: these commits need numbers.\n", file=sys.stderr)
        print("\n".join(f"  {b}" for b in bad), file=sys.stderr)
        print(
            f"\nRun this, then push again: python3 {common.ROOT}/stamp.py",
            file=sys.stderr,
        )
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
