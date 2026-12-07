"""Outer qualified supervisor for a complete Slurm benchmark/qualification CLI.

Run this file directly; it imports no molecular packages. Existing frozen plans
must be versioned before adopting this launcher and its measured costs.
"""

from __future__ import annotations
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time
import types


def wrap_session_spec(spec, *, python, qualification, engine_timeout_s):
    """Return a NEW spec for one measured case/profile session, never mutate it.

    The session owner must implement the declared post-cancellation receipt
    wait. Its hard timeout must leave a cleanup grace interval, and a missing
    cleanup receipt must abort the enclosing scheduler before another session.
    """
    from prodock.dock.runtime import file_digest

    if spec.get("process_supervision"):
        raise ValueError("Session already declares process supervision")
    if not 0 < engine_timeout_s < spec["timeout_s"]:
        raise ValueError("Engine deadline must be positive and precede outer session timeout")
    environment = spec.get("environment", {})
    if "PRODOCK_PROCESS_TREE_BOOTSTRAP" in environment:
        raise ValueError("BOOTSTRAP is forbidden in a scientific session specification")
    command = spec["argv"]
    if not command or any(not isinstance(value, str) for value in command):
        raise ValueError("Session argv must be a nonempty string list")
    original = deepcopy(spec)
    root = Path(__file__).absolute().parent
    qualification = Path(qualification).absolute()
    receipt = json.loads(qualification.read_text())
    if receipt.get("passed") is not True or receipt.get("skipped") != 0:
        raise ValueError("Freeze a session only after actual successful process qualification")
    wrapper = root / "benchmark_guard.py"
    original["argv"] = [
        str(Path(python).expanduser().absolute()),
        str(wrapper),
        "--qualification",
        str(qualification),
        "--session-output",
        "--timeout",
        str(engine_timeout_s),
        "--",
        *command,
    ]
    original["process_supervision"] = {
        "schema": 1,
        "contract": "linux_subreaper_pidfd",
        "boundary": "one_measured_case_or_profile_session",
        "completion_receipt": "outer.log.process.json",
        "outer_receipt": "outer.json",
        "engine_timeout_s": engine_timeout_s,
        "must_wait_after_cancellation": True,
        "abort_scheduler_if_cleanup_unconfirmed": True,
        "restart_barrier": "session_parent",
        "cleanup_observation_timeout_s": 60,
        "signature": receipt["signature"],
        "qualification": {"path": str(qualification), "sha256": file_digest(qualification)},
    }
    dependencies = [
        qualification,
        Path(receipt["evidence"]["path"]),
        Path(receipt["tests"]["path"]),
        root / "gpu_common.py",
        root / "_process_guard.py",
        wrapper,
    ]
    for path in dependencies:
        original["frozen_files"].append(
            {"path": str(path), "sha256": file_digest(path), "role": "process_supervision"}
        )
    return original


def run(command, *, log, receipt, qualification, timeout=None, env=None):
    from prodock.dock.gpu_common import _run_strict
    from prodock.dock.runtime import approved_slurm_allocation, atomic_json, file_digest

    started = time.monotonic()
    environment = dict(os.environ if env is None else env)
    if "PRODOCK_PROCESS_TREE_BOOTSTRAP" in environment:
        raise ValueError("Synthetic BOOTSTRAP is forbidden in the scientific outer wrapper")
    if not approved_slurm_allocation(environment):
        raise RuntimeError("Benchmark outer wrapper requires an approved Slurm allocation")
    if not command:
        raise ValueError("A complete benchmark command is required")
    log, receipt, qualification = Path(log), Path(receipt), Path(qualification)
    if receipt.exists() or log.exists() or log.with_name(log.name + ".process.json").exists():
        raise FileExistsError("Outer benchmark launch requires a fresh attempt directory")
    environment["PRODOCK_STRICT_PROCESS_TREE"] = "1"
    environment["PRODOCK_PROCESS_TREE_QUALIFICATION"] = str(qualification.absolute())
    record = {
        "schema": 1,
        "command": [os.fspath(part) for part in command],
        "measurement_scope": "whole_cli_with_guard_initialization_and_descendant_cleanup",
        "nested_launch_policy": "portable_inner_launches_owned_by_one_outer_subreaper",
        "slurm_job_id": environment["SLURM_JOB_ID"],
        "status": "infrastructure_failure",
        "qualification": {"path": str(qualification.absolute()), "sha256": file_digest(qualification)},
    }
    try:
        code = _run_strict(command, log=log, timeout=timeout, env=environment, clear_control_env=True)
        record.update(returncode=code, status="completed" if code == 0 else "command_failed")
        return code
    except BaseException as exc:
        record["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        process_path = log.with_name(log.name + ".process.json")
        if process_path.is_file():
            record["process_evidence"] = {
                "path": str(process_path.absolute()),
                "sha256": file_digest(process_path),
            }
        record["elapsed_s_before_receipt_publication"] = time.monotonic() - started
        # The enclosing public session/allocation measurement includes this
        # final publication too; this internal subtotal explicitly does not.
        atomic_json(receipt, record)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument(
        "--session-output", action="store_true", help="Use PRODOCK_SESSION_OUTPUT for fresh per-attempt receipts"
    )
    parser.add_argument("--timeout", type=float)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.session_output:
        if args.log is not None or args.receipt is not None:
            parser.error("--session-output cannot be combined with explicit receipt paths")
        output = os.environ.get("PRODOCK_SESSION_OUTPUT")
        if not output:
            parser.error("--session-output requires PRODOCK_SESSION_OUTPUT")
        args.log, args.receipt = Path(output) / "outer.log", Path(output) / "outer.json"
    elif args.log is None or args.receipt is None:
        parser.error("Provide --log and --receipt or --session-output")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    root = Path(__file__).absolute().parents[2]
    for name, path in [("prodock", root / "prodock"), ("prodock.dock", root / "prodock/dock")]:
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    try:
        code = run(
            command, log=args.log, receipt=args.receipt, qualification=args.qualification, timeout=args.timeout
        )
        return code if code >= 0 else 128 - code
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
