"""Scoped durable runner around ProDock's actual ProcessPool/SingleDock worker.
Resume: python recovery_runner.py --namespace PATH --resume
This does not add generic recovery to ProDock or claim node-loss tolerance.
"""

import os
import sys
import json
import time
import signal
import hashlib
import subprocess
import multiprocessing
import fcntl
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import psutil

from protocol_namespace import namespace, protocol_id

ROOT = Path(os.environ["PRODOCK_RECOVERY_RUN"]).resolve()


STOP = False


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, default=str, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def event(path, kind, **kw):
    with Path(path).open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(dict(at=stamp(), kind=kind, **kw), default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def task_hash(task):
    return protocol_id(task)


def validate_inputs(manifest):
    for path, digest in manifest["source_hashes"].items():
        if sha(path) != digest:
            raise ValueError("Source/provenance mismatch: " + path)
    for t in manifest["tasks"]:
        for key in ["receptor", "ligand", "executable"]:
            if sha(t[key]) != t[key + "_sha256"]:
                raise ValueError("Input/binary mismatch: " + key)


def parse_output(path, task):
    from prodock.postprocess.pose import PoseCrawler
    import numpy as np

    text = Path(path).read_text()
    models = text.count("MODEL ")
    ends = text.count("ENDMDL")
    if models < 1 or models != ends:
        raise ValueError("Partial model output")
    df = PoseCrawler([Path(path)], engine=task["engine_name"]).crawl_mols(backend="meeko")
    if len(df) != models or df.pose_rank.duplicated().any():
        raise ValueError("Pose parsing/rank coverage failed")
    if not np.isfinite(df.affinity.to_numpy(float)).all():
        raise ValueError("Nonfinite score")
    for mol in df.mol:
        if (
            mol is None
            or not mol.GetNumConformers()
            or not np.isfinite(mol.GetConformer().GetPositions()).all()
        ):
            raise ValueError("Invalid molecule coordinates")
    return df


def reusable(folder, task):
    try:
        r = read(Path(folder) / "complete.json")
        if not r or r.get("task_hash") != task_hash(task) or r.get("state") != "verified":
            return False
        for key in ["receptor", "ligand", "executable"]:
            if sha(task[key]) != task[key + "_sha256"]:
                return False
        path = Path(r["output"])
        path.resolve().relative_to(Path(folder).resolve())
        if sha(path) != r["output_sha256"]:
            return False
        parse_output(path, task)
        return True
    except Exception:
        return False


def reserve(attempt):
    # Shared across all scenarios; never exceeded even by failed/ambiguous starts.
    with (ROOT / "launch_budget.lock").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        budget = read(ROOT / "launch_budget.json", {"limit": 72, "reservations": []})
        if len(budget["reservations"]) >= budget["limit"]:
            raise RuntimeError("72-start ceiling reached")
        budget["reservations"].append(dict(at=stamp(), attempt=str(attempt)))
        save(ROOT / "launch_budget.json", budget)


def init_worker():
    os.setsid()


def execute_task(task, attempt):
    from prodock.dock.batch import worker_process_job_using_singledock

    attempt = Path(attempt)
    attempt.mkdir(parents=True, exist_ok=False)
    worker = psutil.Process()
    save(
        attempt / "worker.json",
        dict(pid=os.getpid(), created=worker.create_time(), pgid=os.getpgrp(), at=stamp()),
    )
    actual = {
        k: v
        for k, v in task.items()
        if k not in ["receptor_sha256", "ligand_sha256", "executable_sha256", "preparation_policy"]
    }
    actual.update(out_path=str(attempt / "poses.pdbqt"), log_path=str(attempt / "engine.log"))
    save(attempt / "launch_intent.json", dict(task=actual, task_hash=task_hash(task), at=stamp()))
    old = subprocess.Popen

    class RecordedPopen(old):
        def __init__(self, args, *a, **kw):
            is_engine = isinstance(args, (list, tuple)) and str(args[0]) == task["executable"]
            if is_engine:
                reserve(attempt)
            super().__init__(args, *a, **kw)
            if is_engine:
                save(
                    attempt / "engine_started.json",
                    dict(
                        pid=self.pid,
                        created=psutil.Process(self.pid).create_time(),
                        argv=list(args),
                        at=stamp(),
                    ),
                )

    subprocess.Popen = RecordedPopen
    try:
        r = worker_process_job_using_singledock(actual)
    finally:
        subprocess.Popen = old
    save(attempt / "engine_result.json", dict(**r, finished_at=stamp()))
    return str(attempt), r


def live_process(rec):
    try:
        p = psutil.Process(rec["pid"])
        return (
            p if abs(p.create_time() - rec["created"]) < 0.01 and p.status() != psutil.STATUS_ZOMBIE else None
        )
    except (psutil.Error, KeyError):
        return None


def cleanup(folder):
    # Only session groups of this runner's recorded workers, with PID-birth matching.
    records = [read(p) for p in Path(folder).glob("tasks/*/attempt_*/worker.json")]
    killed = []
    for rec in records:
        p = live_process(rec or {})
        if p and os.getpgid(p.pid) == p.pid and p.pid != os.getpgrp():
            try:
                os.killpg(p.pid, signal.SIGTERM)
                killed.append(p.pid)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and any(live_process(r or {}) for r in records):
        time.sleep(0.1)
    for rec in records:
        p = live_process(rec or {})
        if p and os.getpgid(p.pid) == p.pid:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    # An orphan engine can survive a worker exit; check its own immutable PID birth.
    for pth in Path(folder).glob("tasks/*/attempt_*/engine_started.json"):
        rec = read(pth)
        p = live_process(rec or {})
        if p:
            try:
                p.kill()
                killed.append(p.pid)
            except psutil.NoSuchProcess:
                pass
    return sorted(set(killed))


def hook(folder, name):
    save(Path(folder) / "fault_ready.json", dict(hook=name, pid=os.getpid(), at=stamp()))
    while not STOP:
        time.sleep(0.1)


def run(folder, resume=False, fault_hook=None):
    folder = Path(folder).resolve()
    manifest = read(ROOT / "frozen_manifest.json")
    validate_inputs(manifest)

    def terminate(*_):
        global STOP
        STOP = True

    signal.signal(signal.SIGTERM, terminate)
    with namespace(folder, manifest):
        event(
            folder / "events.jsonl",
            "invocation",
            resume=resume,
            pid=os.getpid(),
            source_identity=manifest["source_identity"],
        )
        cleaned = cleanup(folder)
        event(folder / "events.jsonl", "stale_process_cleanup", pids=cleaned)
        pending = []
        reused = []
        for task in manifest["tasks"]:
            td = folder / "tasks" / task["job_id"]
            td.mkdir(parents=True, exist_ok=True)
            if reusable(td, task):
                reused.append(task["job_id"])
                event(folder / "events.jsonl", "reused", task_id=task["job_id"])
                continue
            if (td / "complete.json").exists():
                (td / "complete.json").rename(td / f"rejected_completion_{time.time_ns()}.json")
            previous = list(td.glob("attempt_*"))
            if previous and not resume:
                raise ValueError("Use --resume for existing attempts")
            if len(previous) >= 2:
                raise RuntimeError("Per-task maximum two attempts reached")
            for old in previous:
                if not (old / "engine_result.json").exists():
                    save(
                        old / "interruption.json", dict(state="interrupted_or_uncertain", observed_at=stamp())
                    )
            pending.append((task, td / f"attempt_{len(previous)+1:02d}"))
        pool = ProcessPoolExecutor(
            max_workers=4, mp_context=multiprocessing.get_context("spawn"), initializer=init_worker
        )
        active = {}
        failed = []
        completed = []
        cursor = 0
        injected = False
        try:
            while (cursor < len(pending) or active) and not STOP:
                while len(active) < 4 and cursor < len(pending):
                    task, attempt = pending[cursor]
                    cursor += 1
                    future = pool.submit(execute_task, task, str(attempt))
                    active[future] = task
                finished, _ = wait(list(active), timeout=0.1, return_when=FIRST_COMPLETED)
                for future in finished:
                    task = active.pop(future)
                    try:
                        attempt, result = future.result()
                        attempt = Path(attempt)
                        if not result.get("success"):
                            raise RuntimeError(result.get("error", "engine failed"))
                        df = parse_output(attempt / "poses.pdbqt", task)
                        if fault_hook == "before_completion" and not injected:
                            injected = True
                            hook(folder, "before_completion")
                        if STOP:
                            break
                        record = dict(
                            state="verified",
                            task_hash=task_hash(task),
                            output=str(attempt / "poses.pdbqt"),
                            output_sha256=sha(attempt / "poses.pdbqt"),
                            pose_count=len(df),
                            attempt=attempt.name,
                            verified_at=stamp(),
                        )
                        save(folder / "tasks" / task["job_id"] / "complete.json", record)
                        event(folder / "events.jsonl", "verified", task_id=task["job_id"], **record)
                        completed.append(task["job_id"])
                        if fault_hook == "after_completion" and not injected:
                            injected = True
                            hook(folder, "after_completion")
                    except Exception as e:
                        failed.append(dict(task_id=task["job_id"], error=repr(e)))
                        event(folder / "events.jsonl", "failed", **failed[-1])
        finally:
            if STOP:
                cleanup(folder)
            pool.shutdown(wait=True, cancel_futures=True)
        result = dict(
            state="interrupted" if STOP else "completed" if not failed else "failed",
            reused=reused,
            completed=completed,
            failures=failed,
            at=stamp(),
        )
        save(folder / "invocation_result.json", result)
        return 143 if STOP else 0 if not failed else 2


if __name__ == "__main__":
    import argparse

    a = argparse.ArgumentParser()
    a.add_argument("--namespace", required=True)
    a.add_argument("--resume", action="store_true")
    a.add_argument("--fault-hook", choices=["before_completion", "after_completion"])
    args = a.parse_args()
    sys.exit(run(args.namespace, args.resume, args.fault_hook))
