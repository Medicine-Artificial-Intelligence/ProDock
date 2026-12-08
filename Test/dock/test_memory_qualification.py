"""Watchdog tests use sleeping Python processes and synthetic VRAM samples."""

import json
import os
from pathlib import Path
import sys
import signal
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from prodock.dock.memory_qualification import require_qualification_allocation, run_guarded, stop_group


class MemoryQualificationTests(unittest.TestCase):
    def test_bootstrap_requires_real_allocation_metadata(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, "Slurm"):
            require_qualification_allocation()
        with (
            patch.dict(
                os.environ,
                {
                    "SLURM_JOB_ID": "synthetic",
                    "SLURMD_NODENAME": "test-node",
                    "PRODOCK_QUALIFICATION_NODES": "test-node",
                    "CUDA_VISIBLE_DEVICES": "0",
                },
                clear=True,
            ),
            self.assertRaisesRegex(RuntimeError, "explicit Slurm"),
        ):
            require_qualification_allocation()

    def test_unlisted_node_cannot_start_qualification(self):
        allocation = {
            "SLURM_JOB_ID": "synthetic",
            "SLURMD_NODENAME": "node-b",
            "PRODOCK_QUALIFICATION_NODES": "node-a",
            "SLURM_JOB_GPUS": "0",
            "CUDA_VISIBLE_DEVICES": "0",
        }
        with patch.dict(os.environ, allocation, clear=True), self.assertRaisesRegex(RuntimeError, "approved"):
            require_qualification_allocation()

    def test_successful_process_records_samples_without_claiming_hardware_cap(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sampled = root / "two-live-samples"
            wait_for_samples = (
                "from pathlib import Path\nimport sys, time\n"
                "while not Path(sys.argv[1]).exists(): time.sleep(0.01)"
            )

            def memory_samples():
                yield 100  # Baseline before the process starts.
                yield 500
                sampled.touch()  # Release the child only on the second live sample.
                while True:
                    yield 500

            with (
                patch("prodock.dock.memory_qualification.require_qualification_allocation"),
                patch("prodock.dock.memory_qualification.require_idle"),
                patch("prodock.dock.memory_qualification.used_memory", side_effect=memory_samples()),
                patch.dict(os.environ, {"SLURM_JOB_ID": "synthetic"}),
            ):
                code, evidence = run_guarded(
                    [sys.executable, "-c", wait_for_samples, str(sampled)],
                    log=root / "log",
                    timeout=15,
                    env=dict(os.environ),
                    memory={"device_uuid": "GPU-fake", "total_mib": 10000},
                    evidence_path=root / "evidence.json",
                )
            self.assertEqual(code, 0)
            self.assertTrue(evidence["success"])
            self.assertGreaterEqual(evidence["sample_count"], 2)
            self.assertEqual(evidence["peak_incremental_mib"], 400)
            self.assertIn("transient", evidence["limitation"])

    def test_single_live_sample_cannot_qualify_even_with_a_successful_exit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with (
                patch("prodock.dock.memory_qualification.require_qualification_allocation"),
                patch("prodock.dock.memory_qualification.require_idle"),
                patch("prodock.dock.memory_qualification.used_memory", side_effect=[100, 500]),
                patch("prodock.dock.memory_qualification.subprocess.Popen") as launch,
                patch.dict(os.environ, SLURM_JOB_ID="synthetic"),
            ):
                launch.return_value.poll.side_effect = [None, 0]
                launch.return_value.returncode = 0
                code, evidence = run_guarded(
                    ["short-run"], log=root / "log", timeout=2, env=dict(os.environ),
                    memory={"device_uuid": "GPU-fake", "total_mib": 10000}, evidence_path=root / "evidence.json",
                )
            self.assertEqual(code, 0)
            self.assertEqual(evidence["sample_count"], 1)
            self.assertFalse(evidence["success"])

    def test_threshold_crossing_kills_child_and_cannot_issue_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with (
                patch("prodock.dock.memory_qualification.require_qualification_allocation"),
                patch("prodock.dock.memory_qualification.require_idle"),
                patch("prodock.dock.memory_qualification.used_memory", side_effect=[0, 7600]),
                patch.dict(os.environ, {"SLURM_JOB_ID": "synthetic"}),
                self.assertRaisesRegex(MemoryError, "25%"),
            ):
                run_guarded(
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    log=root / "log",
                    timeout=2,
                    env=dict(os.environ),
                    memory={"device_uuid": "GPU-fake", "total_mib": 10000},
                    evidence_path=root / "evidence.json",
                )
            evidence = json.loads((root / "evidence.json").read_text())
            self.assertFalse(evidence["success"])
            self.assertIn("MemoryError", evidence["error"])

    def test_terminated_leader_cannot_leave_a_term_ignoring_child(self):
        with tempfile.TemporaryDirectory() as folder:
            ready = Path(folder) / "child.pid"
            child = (
                "import os,signal,time,pathlib;signal.signal(signal.SIGTERM,signal.SIG_IGN);pathlib.Path("
                + repr(str(ready))
                + ").write_text(str(os.getpid()));time.sleep(30)"
            )
            parent = (
                "import subprocess,sys,time;subprocess.Popen([sys.executable,'-c',"
                + repr(child)
                + "]);time.sleep(30)"
            )
            process = subprocess.Popen([sys.executable, "-c", parent], start_new_session=True)
            try:
                deadline = time.monotonic() + 2
                while not ready.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(ready.exists())
                pid = int(ready.read_text())
                stop_group(process)
                deadline = time.monotonic() + 2
                state = "running"
                while time.monotonic() < deadline:
                    state = subprocess.run(
                        ["ps", "-o", "stat=", "-p", str(pid)], text=True, capture_output=True
                    ).stdout.strip()
                    if not state or state.startswith("Z"):
                        break
                    time.sleep(0.02)
                self.assertTrue(not state or state.startswith("Z"), state)
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()


if __name__ == "__main__":
    unittest.main()
