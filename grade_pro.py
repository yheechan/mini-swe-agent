#!/usr/bin/env python3
"""Grade mini-swe-agent SWE-bench Pro (V2) predictions locally with Docker.

Does what Harbor's `patch_replay` + the V2 verifier do: apply each patch to a fresh container of the task's
image (git apply -> git apply --3way -> patch --fuzz=3) and let the task's own `tests/test.sh` decide.
Reports use the SWE-bench harness layout, so tools that read Verified results (e.g. move2raw.py) also work:
    <run_dir>/logs/run_evaluation/<run_id>/<model>/<instance_id>/{patch.diff,report.json,test_output.txt}
    <run_dir>/<model>.<run_id>.json

With --watch it keeps grading instances as they appear in preds.json (run it next to `mini-extra swebench`)
until it gets SIGTERM. Graded images are removed once no container uses them, unless --keep-images.
"""

import argparse
import ast
import json
import os
import shutil
import signal
import subprocess
import threading
import time
import tomllib
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

CONTAINER_SCRIPT = """
mkdir -p /tests && cp -a /tests_src/. /tests/
cd /app 2>/dev/null || cd /testbed
P=/logs/verifier/patch.diff
git apply --verbose $P || git apply --3way $P || patch --fuzz=3 -p1 -i $P
echo "APPLY_RC=$?"
bash /tests/test.sh
echo "TEST_RC=$?"
chown -R {uid}:{gid} /logs/verifier
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="Output directory of `mini-extra swebench --subset pro`")
    p.add_argument("--tasks-dir", type=Path, default=Path.home() / "research/SWE-bench_Pro-os/v2/tasks")
    p.add_argument("--run-id", help="Defaults to the run directory name (like evaluate.sh)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--watch", action="store_true", help="Keep grading new predictions until SIGTERM")
    p.add_argument("--poll", type=int, default=30, help="Seconds between preds.json scans in --watch mode")
    p.add_argument("--timeout", type=int, default=3600, help="Per-instance limit (the verifier's own is 3000 s)")
    p.add_argument("--keep-images", action="store_true", help="Do not remove graded images")
    p.add_argument("--registry", help="Use images from this registry instead of ghcr.io, e.g. localhost:5000 (cache_pro.sh)")
    args = p.parse_args()
    args.run_dir = args.run_dir.expanduser().resolve()
    args.run_id = args.run_id or args.run_dir.name
    return args


@cache
def image(tasks_dir: Path, iid: str, registry: str | None) -> str:
    name = tomllib.loads((tasks_dir / iid / "task.toml").read_text())["environment"]["docker_image"]
    return name.replace("ghcr.io/scaleapi/", f"{registry}/") if registry else name


def as_list(value) -> list[str]:
    if isinstance(value, list):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def read_preds(run_dir: Path) -> dict:
    try:
        return json.loads((run_dir / "preds.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):  # not written yet, or mid-write by mini
        return {}


def instance_dir(args, iid: str, pred: dict) -> Path:
    model = pred["model_name_or_path"].replace("/", "__")
    return args.run_dir / "logs/run_evaluation" / args.run_id / model / iid


def is_graded(args, iid: str, pred: dict) -> bool:
    out = instance_dir(args, iid, pred)
    patch = out / "patch.diff"
    return (out / "report.json").exists() and patch.exists() and patch.read_text() == (pred["model_patch"] or "")


def grade(args, iid: str, pred: dict) -> bool:
    out = instance_dir(args, iid, pred)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    patch = pred["model_patch"] or ""
    (out / "patch.diff").write_text(patch)
    task = args.tasks_dir / iid
    applied, passed = False, set()
    if patch.strip():
        name = f"pro-grade-{uuid.uuid4().hex[:8]}"
        cmd = ["docker", "run", "--rm", "--name", name, "-v", f"{task / 'tests'}:/tests_src:ro",
               "-v", f"{out}:/logs/verifier", image(args.tasks_dir, iid, args.registry),
               "bash", "-c", CONTAINER_SCRIPT.format(uid=os.getuid(), gid=os.getgid())]
        try:
            # own session: a Ctrl-C meant for mini must not abort a running test suite
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout, start_new_session=True)
            log = r.stdout + r.stderr
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
            log = f"TIMEOUT after {args.timeout} s"
        (out / "test_output.txt").write_text(log)
        if not (out / "reward.txt").exists():
            raise RuntimeError(f"no verdict, see {out / 'test_output.txt'}")
        applied = "APPLY_RC=0" in log
        if (out / "output.json").exists():
            tests = json.loads((out / "output.json").read_text())["tests"]
            passed = {t["name"] for t in tests if t["status"] == "PASSED"}
    resolved = patch.strip() != "" and (out / "reward.txt").read_text().strip() == "1"
    config = json.loads((task / "tests/config.json").read_text())
    status = {
        key: {"success": [t for t in tests if t in passed], "failure": [t for t in tests if t not in passed]}
        for key, tests in (("FAIL_TO_PASS", as_list(config.get("fail_to_pass", []))),
                           ("PASS_TO_PASS", as_list(config.get("pass_to_pass", []))))
    }
    report = {"patch_is_None": pred["model_patch"] is None, "patch_exists": patch.strip() != "",
              "patch_successfully_applied": applied, "resolved": resolved, "tests_status": status}
    (out / "report.json").write_text(json.dumps({iid: report}, indent=4))
    return resolved


def remove_images(args, iids: set[str]) -> set[str]:
    """Remove images of graded instances that no container uses any more; return the ones still waiting."""
    docker = lambda *a: subprocess.run(["docker", *a], capture_output=True, text=True).stdout.split()
    present = set(docker("images", "--format", "{{.Repository}}:{{.Tag}}"))
    in_use = set(docker("ps", "-a", "--format", "{{.Image}}"))
    waiting = set()
    for iid in iids:
        img = image(args.tasks_dir, iid, args.registry)
        if img in in_use:
            waiting.add(iid)
        elif img in present:
            subprocess.run(["docker", "rmi", img], capture_output=True)
    return waiting


def write_summary(args) -> dict:
    preds = read_preds(args.run_dir)
    reports = {}
    for iid, pred in preds.items():
        if is_graded(args, iid, pred):
            reports[iid] = json.loads((instance_dir(args, iid, pred) / "report.json").read_text())[iid]
    ids = lambda f: sorted(i for i, r in reports.items() if f(r))
    summary = {
        "total_instances": len(preds),
        "completed_instances": len(reports),
        "resolved_instances": len(ids(lambda r: r["resolved"])),
        "unresolved_instances": len(ids(lambda r: r["patch_exists"] and not r["resolved"])),
        "empty_patch_instances": len(ids(lambda r: not r["patch_exists"])),
        "error_instances": len(preds) - len(reports),
        "completed_ids": sorted(reports),
        "resolved_ids": ids(lambda r: r["resolved"]),
        "unresolved_ids": ids(lambda r: r["patch_exists"] and not r["resolved"]),
        "empty_patch_ids": ids(lambda r: not r["patch_exists"]),
        "error_ids": sorted(set(preds) - set(reports)),
        "schema_version": 2,
    }
    if preds:
        model = next(iter(preds.values()))["model_name_or_path"].replace("/", "__")
        (args.run_dir / f"{model}.{args.run_id}.json").write_text(json.dumps(summary, indent=4))
    return summary


def main() -> None:
    args = parse_args()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=stop.set).start())
    futures, failures, to_remove = {}, Counter(), set()

    def collect():
        for iid, future in list(futures.items()):
            if not future.done():
                continue
            del futures[iid]
            if future.exception():
                failures[iid] += 1
                print(f"[error {failures[iid]}/3] {iid}: {future.exception()}", flush=True)
                continue
            to_remove.add(iid)
            print(f"[{time.strftime('%H:%M:%S')}] {'RESOLVED  ' if future.result() else 'unresolved'} {iid}", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        while True:
            last = stop.is_set() or not args.watch
            collect()
            for iid, pred in read_preds(args.run_dir).items():
                if iid in futures or failures[iid] >= 3:
                    continue
                if is_graded(args, iid, pred):
                    to_remove.add(iid)
                else:
                    futures[iid] = pool.submit(grade, args, iid, pred)
            if not args.keep_images:
                to_remove = remove_images(args, to_remove)
            if last:
                break
            stop.wait(args.poll)
    collect()
    for _ in range(12):  # mini removes its containers a few seconds after an instance ends
        if args.keep_images or not (to_remove := remove_images(args, to_remove)):
            break
        time.sleep(10)
    s = write_summary(args)
    print(f"resolved {s['resolved_instances']}/{s['total_instances']}, unresolved {s['unresolved_instances']}, "
          f"empty patch {s['empty_patch_instances']}, not graded {s['error_instances']}", flush=True)


if __name__ == "__main__":
    main()
