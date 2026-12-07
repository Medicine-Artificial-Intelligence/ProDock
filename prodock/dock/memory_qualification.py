"""First-run experimental VRAM measurement with a conservative abort margin.

This is sampled qualification, not a hardware memory reservation. It requires
one allocated idle GPU, caps supported allocators at 70% minus existing use, and
terminates the process group when observed free VRAM drops below 25%. A passing
run may issue an exact-input receipt; unobserved short peaks remain a limitation.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
import signal
import subprocess
import time

from .runtime import approved_slurm_allocation, atomic_json


def require_qualification_allocation():
    if not approved_slurm_allocation(os.environ):
        raise RuntimeError("Memory qualification requires an approved Slurm allocation")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(visible) != 1 or visible[0] in {"", "-1", "NoDevFiles"}:
        raise RuntimeError("Memory qualification requires exactly one allocated visible GPU")
    if not os.environ.get("SLURM_JOB_GPUS") and os.environ.get("SLURM_GPUS_ON_NODE", "0") in {"", "0"}:
        raise RuntimeError("Memory qualification requires an explicit Slurm GPU request")


def used_memory(uuid):
    query = subprocess.run(
        ["nvidia-smi", "--id=" + uuid, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
        capture_output=True,
        check=True,
        timeout=2,
    )
    return float(query.stdout.strip())


def require_idle(uuid):
    query = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        text=True,
        capture_output=True,
        check=True,
        timeout=2,
    )
    if any(len(row) == 2 and row[0].strip() == uuid for row in csv.reader(query.stdout.splitlines())):
        raise RuntimeError("Bootstrap qualification requires an idle GPU with no existing compute processes")


def stop_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass
    finally:
        # The leader can exit while a descendant ignores TERM. Its process
        # group survives, so always send the final group kill, even after a
        # successful wait on the leader.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def run_guarded(command, *, log, timeout, env, memory, evidence_path):
    """Execute once; failed, interrupted or threshold-crossing runs never qualify."""
    require_qualification_allocation()
    uuid, total = memory["device_uuid"], memory["total_mib"]
    require_idle(uuid)
    initial = used_memory(uuid)
    if initial >= total * 0.10:
        raise RuntimeError("Bootstrap requires less than 10% initial device VRAM use")
    started, process = time.monotonic(), None
    evidence = {
        "schema": 1,
        "device_uuid": uuid,
        "total_mib": total,
        "initial_used_mib": initial,
        "observed_peak_total_mib": initial,
        "sample_count": 0,
        "requested_interval_s": 0.05,
        "maximum_observed_sample_interval_s": 0.0,
        "guard_free_fraction": 0.25,
        "allocator_reserved_fraction": 0.30,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "limitation": "Sampled GPU-wide memory, not a hardware cap; transient unsampled peaks can be missed",
        "success": False,
        "command": command,
    }
    previous = started
    try:
        with Path(log).open("w") as stream:
            process = subprocess.Popen(
                command, stdout=stream, stderr=subprocess.STDOUT, env=env, start_new_session=True
            )
            while process.poll() is None:
                now = time.monotonic()
                evidence["maximum_observed_sample_interval_s"] = max(
                    evidence["maximum_observed_sample_interval_s"], now - previous
                )
                previous = now
                used = used_memory(uuid)
                evidence["sample_count"] += 1
                evidence["observed_peak_total_mib"] = max(evidence["observed_peak_total_mib"], used)
                if used >= total * 0.75:
                    raise MemoryError("Bootstrap guard observed less than 25% free VRAM; no receipt issued")
                if timeout is not None and time.monotonic() - started >= timeout:
                    raise TimeoutError("Bootstrap inference timed out; no receipt issued")
                time.sleep(0.05)
            evidence["returncode"] = process.returncode
            evidence["peak_incremental_mib"] = max(0.0, evidence["observed_peak_total_mib"] - initial)
            evidence["success"] = (
                process.returncode == 0 and evidence["sample_count"] > 1 and evidence["peak_incremental_mib"] > 0
            )
            if process.returncode == 0 and not evidence["success"]:
                evidence["qualification_limitation"] = (
                    "Insufficient sampled GPU activity; functional output alone does not establish a memory envelope"
                )
            return process.returncode, evidence
    except BaseException as exc:
        evidence["error"] = f"{type(exc).__name__}: {exc}"
        if process is not None:
            stop_group(process)
        raise
    finally:
        evidence["elapsed_s"] = time.monotonic() - started
        atomic_json(evidence_path, evidence)
