"""Real Linux pool signal/restart controls; molecular search is synthetic."""

import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch


class PoolOwnershipTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux pidfd control")
    def test_cancellation_leaves_child_reaping_to_executor(self):
        from prodock.dock.pool_control import _cancel_owned_pool

        process = Mock(pid=987654, exitcode=0)
        process.is_alive.return_value = True
        process.join.side_effect = AssertionError("Competing child reaper")
        manager = Mock()
        manager.is_alive.return_value = False
        pool = Mock(_processes={987654: process}, _executor_manager_thread=manager)
        with (
            patch("prodock.dock._process_guard.open_pidfd", return_value=99),
            patch("prodock.dock._process_guard.send_pidfd") as send,
            patch("prodock.dock.pool_control.select.select", return_value=([99], [], [])),
            patch("prodock.dock.pool_control.os.close"),
        ):
            _cancel_owned_pool(pool, 5)
        send.assert_called_once_with(99, signal.SIGTERM)
        process.join.assert_not_called()
        manager.join.assert_called_once()

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux pidfd control")
    def test_exited_owner_never_signals_recycled_pid(self):
        from prodock.dock.pool_control import _signal_process

        process = Mock(pid=987654)
        process.is_alive.return_value = False
        with (
            patch("prodock.dock._process_guard.open_pidfd", return_value=99),
            patch("prodock.dock._process_guard.send_pidfd") as send,
            patch("prodock.dock.pool_control.os.close") as close,
        ):
            _signal_process(process, signal.SIGTERM)
            send.assert_not_called()
            close.assert_called_once_with(99)


SCRIPT = r"""
import json,sys
from pathlib import Path
from prodock.dock.batch import BatchDock
from prodock.dock.registry import register
from Test.dock.text_vina import TextVinaEngine
from prodock.dock.native_worker import close_reusable_worker
register('vina', TextVinaEngine)
root=Path(sys.argv[1]);rows=[]
for i in range(6):
 rows.append({'id':str(i),'receptor':str(root/'receptor'),'ligand':str(root/f'{i}.json'),'center':[0,0,0],'size':[20,20,20]})
batch=BatchDock(n_jobs=2,cpu_budget=2,progress=False,vina_reuse_maps=True,timeout=45,
 checkpoint_path=root/'checkpoint.sqlite',manifest_path=root/'manifest.json')
tasks=batch.create_tasks(rows,engine='vina',out_dir=root/'poses',cpu=1,seed=42,exhaustiveness=8,n_poses=20,retries=1)
try:
 results=batch.run_tasks(tasks)
 assert all(r.success for r in results),[(r.job_id,r.error) for r in results]
 (root/'done.json').write_text(json.dumps([r.job_id for r in results]))
except KeyboardInterrupt:
 sys.exit(130)
finally:
 close_reusable_worker()
"""


@unittest.skipUnless(
    sys.platform.startswith("linux") and os.environ.get("SLURM_JOB_ID"), "Requires actual Linux Slurm processes"
)
class PoolCancellationTests(unittest.TestCase):
    def test_signal_preserves_commits_and_resumes_only_unfinished(self):
        for sig in (signal.SIGINT, signal.SIGTERM) * 3 + (signal.SIGKILL,):
            with self.subTest(signal=sig), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "receptor").write_text("opaque receptor")
                calls = root / "calls"
                calls.mkdir()
                for i in range(6):
                    (root / f"{i}.json").write_text(
                        json.dumps(
                            {
                                "token": str(i),
                                "invocation": str(calls / f"{i}.json"),
                                "delay": 0.03 if i < 2 else 3,
                            }
                        )
                    )
                sentinel = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(180)"])
                process = None
                try:
                    with (root / "parent.log").open("w") as log:
                        process = subprocess.Popen(
                            [sys.executable, "-c", SCRIPT, str(root)],
                            stdout=log,
                            stderr=log,
                            start_new_session=True,
                        )
                        deadline = time.monotonic() + 30
                        committed = []
                        while time.monotonic() < deadline:
                            self.assertIsNone(process.poll(), (root / "parent.log").read_text())
                            if (root / "checkpoint.sqlite").exists():
                                with sqlite3.connect(root / "checkpoint.sqlite") as connection:
                                    try:
                                        committed = [
                                            json.loads(r[0])
                                            for r in connection.execute("SELECT result FROM results")
                                        ]
                                    except sqlite3.OperationalError:
                                        pass
                            if len(committed) >= 2 and len(list(calls.glob("*.json"))) >= 4:
                                break
                            time.sleep(0.02)
                        self.assertGreaterEqual(len(committed), 2)
                        process.send_signal(sig)
                        expected = -signal.SIGKILL if sig == signal.SIGKILL else 130
                        self.assertEqual(process.wait(timeout=75), expected, (root / "parent.log").read_text())
                    self.assertIsNone(sentinel.poll(), "Unrelated process was terminated")
                    manifest = json.loads((root / "manifest.json").read_text())
                    self.assertEqual(len(manifest["tasks"]), 6)
                    owners = list(root.rglob("owner.json"))
                    self.assertTrue(owners, "Expected real native guard ownership evidence")
                    deadline = time.monotonic() + 65
                    for owner in owners:
                        receipt = owner.parent / "process.json"
                        while not receipt.is_file() and time.monotonic() < deadline:
                            time.sleep(0.02)
                        self.assertTrue(receipt.is_file(), "Native cleanup proof missing after caller death")
                        proof = json.loads(receipt.read_text())
                        self.assertTrue(proof["cleanup_complete"])
                        self.assertTrue(proof["cleanup"]["all_owned_children_reaped"])
                    with sqlite3.connect(root / "checkpoint.sqlite") as connection:
                        retained = [json.loads(r[0]) for r in connection.execute("SELECT result FROM results")]
                    completed = {r["ligand_id"] for r in retained if r["success"]}
                    self.assertGreaterEqual(len(completed), 2)
                    unchanged = {name: (calls / f"{name}.json").read_bytes() for name in completed}
                    for path in calls.glob("*.json"):
                        if path.stem not in completed:
                            path.unlink()
                    # Same source, inputs and checkpoint. Duplicate computation
                    # of a retained success fails TextVina's exclusive receipt.
                    replay = subprocess.run(
                        [sys.executable, "-c", SCRIPT, str(root)], capture_output=True, text=True, timeout=60
                    )
                    self.assertEqual(replay.returncode, 0, replay.stderr)
                    self.assertEqual(len(json.loads((root / "done.json").read_text())), 6)
                    for name, body in unchanged.items():
                        self.assertEqual((calls / f"{name}.json").read_bytes(), body)
                finally:
                    if process is not None and process.poll() is None:
                        process.kill()
                        process.wait()
                    sentinel.terminate()
                    sentinel.wait()
