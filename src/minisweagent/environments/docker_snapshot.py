import re
from typing import Any

from minisweagent.environments.docker import DockerEnvironment

_SNAPSHOT = (
    'cd "$(git rev-parse --show-toplevel)" && export GIT_OPTIONAL_LOCKS=0 && echo @@status && '
    "git -c core.quotepath=off diff --name-status --no-renames {base} && echo @@md5 && "
    "{{ git diff -z --name-only --no-renames {base}; git ls-files -z -o --exclude-standard; }} "
    "| xargs -0 -r md5sum 2>/dev/null; echo @@end"
)

Snapshot = tuple[dict[str, str], set[str]]


def changes(before: Snapshot, after: Snapshot) -> dict[str, dict[str, list[str]]]:
    """Files that differ between two snapshots. `original` files exist in the checked-out commit
    (`modified` includes restoring them), `new` files do not."""
    (old, old_original), (new, new_original) = before, after
    original = old_original | new_original
    record = {"original": {"modified": [], "deleted": []}, "new": {"created": [], "modified": [], "deleted": []}}
    for path in sorted(old.keys() | new.keys()):
        if old.get(path) == new.get(path):
            continue
        if path in original:
            record["original"]["deleted" if new.get(path) == "deleted" else "modified"].append(path)
        else:
            record["new"]["created" if path not in old else "deleted" if path not in new else "modified"].append(path)
    return record


class DockerSnapshotEnvironment(DockerEnvironment):
    """Docker environment that records which files of the git repository each command changed.

    The record is added as `extra["changed"]` to the output of every command: it is saved in the trajectory
    but not shown to the model. Paths are relative to the repository root; files ignored by git are skipped.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._base = ""
        self._last: Snapshot | None = None

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        if self._last is None:
            self._base = self._base_commit()
            if (snapshot := self._snapshot()) is None:
                raise RuntimeError(f"Could not take a repository snapshot in {self.config.cwd}")
            self._last = snapshot
        output = super().execute(action, cwd, timeout=timeout)
        changed = None
        if (after := self._snapshot()) is None:
            self.logger.warning("Repository snapshot failed, its changes will be part of the next record")
        else:
            changed, self._last = changes(self._last, after), after
        output["extra"] = output.get("extra", {}) | {"changed": changed}
        return output

    def _base_commit(self) -> str:
        out = super().execute({"command": "git rev-parse HEAD"})["output"]
        if not (match := re.search(r"^[0-9a-f]{40,64}$", out, re.M)):
            raise RuntimeError(f"docker_snapshot needs a git repository in {self.config.cwd}, got: {out}")
        return match[0]

    def _snapshot(self) -> Snapshot | None:
        """Content hash of every file that differs from the base commit, and which of them exist in it."""
        out = super().execute({"command": _SNAPSHOT.format(base=self._base)})["output"]
        if not (match := re.search(r"^@@status\n(.*?)^@@md5\n(.*?)^@@end$", out, re.M | re.S)):
            return None
        status = {path: s for s, path in (line.split("\t", 1) for line in match[1].splitlines())}
        hashes = {path: "deleted" for path, s in status.items() if s == "D"}
        hashes |= {line[34:]: line[:32] for line in match[2].splitlines()}
        return hashes, {path for path, s in status.items() if s != "A"}
