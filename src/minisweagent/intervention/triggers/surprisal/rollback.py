"""Undoing a step in the agent's repository.

A checkpoint is the git tree of the working tree: tracked and untracked files, not ignored ones, written through a
temporary index, so neither the repository's index nor its history changes. Restoring compares that tree to the
working tree's current one and puts back every path that differs (deleting files created since).

Cannot be undone: ignored files, changes outside the repository, and anything else a command did.
"""

import re
import shlex

_TREE = (
    'cd "$(git rev-parse --show-toplevel)" && t=$(mktemp -u) && '
    '{{ cp "$(git rev-parse --git-path index)" "$t" 2>/dev/null || true; }} && '
    'GIT_INDEX_FILE="$t" git add -A >/dev/null 2>&1 && now=$(GIT_INDEX_FILE="$t" git write-tree) && '
    'echo "@@tree $now"{after}; rm -f "$t"'
)
_RESTORE = (
    ' && GIT_INDEX_FILE="$t" git read-tree {tree} && '
    'git -c core.quotepath=off diff-tree -r --no-renames --name-only {tree} "$now" '
    '| while IFS= read -r p; do echo "@@path $p"; '
    'if git cat-file -e "{tree}:$p" 2>/dev/null; then GIT_INDEX_FILE="$t" git checkout-index -f -- "$p"; '
    'else rm -f -- "$p"; fi; done'
)


class GitCheckpoint:
    @staticmethod
    def take(env) -> str | None:
        """The tree id of the working tree, or None if it could not be written."""
        output = env.execute({"command": _TREE.format(after="")})["output"]
        return match[1] if (match := re.search(r"^@@tree ([0-9a-f]{40,64})$", output, re.M)) else None

    @staticmethod
    def restore(env, tree: str) -> list[str]:
        """Put the working tree back to `tree`; the paths that changed."""
        restore = _RESTORE.format(tree=shlex.quote(tree))
        output = env.execute({"command": _TREE.format(after=restore)})["output"]
        return re.findall(r"^@@path (.*)$", output, re.M)
