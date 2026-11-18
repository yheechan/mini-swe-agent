import pytest

from minisweagent.environments.docker import DockerEnvironment
from minisweagent.environments.docker_snapshot import DockerSnapshotEnvironment, changes
from tests.environments.test_docker import is_docker_available


def record(modified=(), deleted=(), created=(), new_modified=(), new_deleted=()):
    return {
        "original": {"modified": list(modified), "deleted": list(deleted)},
        "new": {"created": list(created), "modified": list(new_modified), "deleted": list(new_deleted)},
    }


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        (({}, set()), ({"a.py": "1"}, {"a.py"}), record(modified=["a.py"])),
        (({"a.py": "1"}, {"a.py"}), ({"a.py": "2"}, {"a.py"}), record(modified=["a.py"])),
        (({"a.py": "1"}, {"a.py"}), ({}, set()), record(modified=["a.py"])),
        (({}, set()), ({"a.py": "deleted"}, {"a.py"}), record(deleted=["a.py"])),
        (({"a.py": "1"}, {"a.py"}), ({"a.py": "1", "t.py": "9"}, {"a.py"}), record(created=["t.py"])),
        (
            ({"t.py": "9", "u.py": "8"}, set()),
            ({"t.py": "7"}, set()),
            record(new_modified=["t.py"], new_deleted=["u.py"]),
        ),
        (({"a.py": "1", "t.py": "9"}, {"a.py"}), ({"a.py": "1", "t.py": "9"}, {"a.py"}), record()),
    ],
)
def test_changes(before, after, expected):
    assert changes(before, after) == expected


@pytest.mark.slow
@pytest.mark.skipif(not is_docker_available(), reason="Docker not available")
def test_docker_snapshot_records_changes_of_each_command():
    env = DockerSnapshotEnvironment(image="python:3.11", cwd="/repo")
    setup = "git init -q && echo a > a.py && echo b > b.py && echo '*.log' > .gitignore && git add . && "
    DockerEnvironment.execute(env, {"command": setup + "git -c user.name=t -c user.email=t@t commit -qm init"})

    def changed(command: str) -> dict:
        output = env.execute({"command": command})
        assert output["returncode"] == 0, output
        return output["extra"]["changed"]

    assert changed("ls && cat a.py && echo x > run.log") == record()
    assert changed("mkdir sub && cd sub && sed -i s/a/x/ ../a.py && echo hi > t.py") == record(
        modified=["a.py"], created=["sub/t.py"]
    )
    assert changed(
        "python -c \"from pathlib import Path; Path('b.py').write_text('c')\" && echo more >> sub/t.py"
    ) == record(modified=["b.py"], new_modified=["sub/t.py"])
    assert changed("git checkout -q a.py && rm b.py sub/t.py") == record(
        modified=["a.py"], deleted=["b.py"], new_deleted=["sub/t.py"]
    )
    assert changed("git status --short && git diff") == record()
    env.cleanup()
