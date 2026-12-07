"""Run actual synthetic Linux process controls under an existing Slurm job.

No scientific imports, GPU, model or dataset is needed. Run this file directly
using the same interpreter and source tree that will execute engine commands.
"""

from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import types
import unittest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.evidence.exists():
        raise FileExistsError("Qualification output/evidence must use a fresh attempt directory")
    root = Path(__file__).absolute().parents[2]
    # Avoid package __init__ scientific dependencies: this is a CPU process test.
    for name, path in [("prodock", root / "prodock"), ("prodock.dock", root / "prodock/dock")]:
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    from prodock.dock.gpu_common import process_tree_signature
    from prodock.dock.runtime import approved_slurm_allocation, file_digest, atomic_json

    if not sys.platform.startswith("linux") or not approved_slurm_allocation(os.environ):
        raise RuntimeError("Actual process qualification requires Linux on an approved Slurm node")
    signature = process_tree_signature()
    test_hash = file_digest(args.tests)
    spec = importlib.util.spec_from_file_location("process_controls", args.tests)
    tests = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tests)
    controls = [
        "normal_io",
        "leader_exit",
        "timeout",
        "interrupt",
        "caller_death",
        "unrelated_survives",
        "stale_pidfd",
        "outer_environment",
    ]
    suite = unittest.TestSuite(tests.LinuxProcessGuardTests("test_" + name) for name in controls)
    with args.evidence.open("x") as stream:
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    unchanged = signature == process_tree_signature() and test_hash == file_digest(args.tests)
    receipt = {
        "schema": 1,
        "signature": signature,
        "controls": controls,
        "tests_run": result.testsRun,
        "passed": result.wasSuccessful() and not result.skipped and result.testsRun == len(controls) and unchanged,
        "failures": len(result.failures) + len(result.errors),
        "skipped": len(result.skipped),
        "source_unchanged": unchanged,
        "tests": {"path": str(args.tests.absolute()), "sha256": test_hash},
        "evidence": {"path": str(args.evidence.absolute()), "sha256": file_digest(args.evidence)},
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
    }
    atomic_json(args.output, receipt)
    print(json.dumps(receipt, sort_keys=True))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
