"""Process and text-only cache controls: no docking library or molecule runs."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from prodock.dock import native_worker
from prodock.dock.vina import VinaEngine


class FakeBackend:
    def __init__(self, delay=0, fail=False, crash=False, label="test"):
        self.delay, self.fail, self.crash, self.label = delay, fail, crash, label
        self.called = "synthetic native operation"
        self.metadata = {}

    def run(self, **kwargs):
        if self.crash:
            os._exit(7)
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("synthetic failure")
        self.metadata = {"label": self.label, "pid": os.getpid(), "timeout_disabled": self._timeout is None}


class FakeVina:
    def __init__(self, **kwargs):
        self.seed = kwargs["seed"]
        self.maps = 0

    def set_receptor(self, path):
        self.receptor = Path(path).read_text()

    def compute_vina_maps(self, **kwargs):
        self.maps += 1

    def set_ligand_from_file(self, path):
        self.ligand = Path(path).read_text()

    def dock(self, **kwargs):
        if self.maps != 1:
            raise AssertionError("Exactly one map construction per context expected")

    def write_poses(self, path, **kwargs):
        Path(path).write_text(f"{self.receptor}|{self.ligand}|{self.seed}")


class FakeVinaEngine(VinaEngine):
    def _import_vina(self):
        return FakeVina


@unittest.skipUnless(sys.platform.startswith("linux"), "Persistent worker requires actual Linux pidfd ownership")
class NativeWorkerTests(unittest.TestCase):
    def setUp(self):
        native_worker.close_reusable_worker()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.addCleanup(native_worker.close_reusable_worker)

    def run_backend(self, backend=None, timeout=10):
        backend = backend or FakeBackend()
        backend._out = Path(self.directory.name) / "opaque-result.txt"
        return native_worker.run_reusable_backend(backend, {}, timeout)

    def assert_dead(self, pid):
        if os.name == "posix":
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_same_process_keeps_maps_but_not_ligand_results(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            receptor, ligand = root / "receptor.txt", root / "ligand.txt"
            receptor.write_text("opaque receptor")
            observed = []
            for i, seed in enumerate((42, 42, 17, 42)):
                ligand.write_text(f"opaque ligand {i}")
                if i == 3:
                    receptor.write_text("changed opaque receptor")
                engine = FakeVinaEngine(cpu=1, seed=seed, verbosity=0, reuse_maps=True)
                engine.set_receptor(receptor).set_ligand(ligand).set_box([0, 0, 0], [10, 10, 10])
                engine.set_out(root / f"result-{i}.txt").set_timeout(10).run()
                observed.append(engine.metadata)
                self.assertEqual(
                    (root / f"result-{i}.txt").read_text(), f"{receptor.read_text()}|opaque ligand {i}|{seed}"
                )
            self.assertEqual([row["map_reuse"]["hit"] for row in observed], [False, True, False, False])
            self.assertEqual(len({row["persistent_native_worker"]["pid"] for row in observed}), 1)
            self.assertEqual(
                [row["persistent_native_worker"]["reused"] for row in observed], [False, True, True, True]
            )
            native_worker.close_reusable_worker()
            for row in observed:
                self.assertTrue(Path(row["persistent_native_worker"]["evidence"]["cleanup"]).is_file())

    def test_timeout_failure_and_crash_discard_worker_before_next_call(self):
        for failure, error in (
            (FakeBackend(delay=5), subprocess.TimeoutExpired),
            (FakeBackend(fail=True), RuntimeError),
            (FakeBackend(crash=True), RuntimeError),
        ):
            with self.subTest(failure=failure.__dict__):
                prior = self.run_backend()
                with self.assertRaises(error):
                    self.run_backend(failure, 0.1 if failure.delay else 10)
                self.assert_dead(prior["pid"])
                following = self.run_backend()
                self.assertNotEqual(prior["pid"], following["pid"])
                self.assertFalse(following["worker_reused"])

    def test_environment_change_starts_new_worker(self):
        prior = self.run_backend()
        with patch.dict(os.environ, {"PRODOCK_NATIVE_WORKER_TEST": "changed"}):
            following = self.run_backend()
        self.assert_dead(prior["pid"])
        self.assertNotEqual(prior["pid"], following["pid"])

    def test_import_path_change_starts_new_worker(self):
        prior = self.run_backend()
        with patch.object(sys, "path", [*sys.path, self.directory.name]):
            following = self.run_backend()
        self.assert_dead(prior["pid"])
        self.assertFalse(following["worker_reused"])

    def test_changed_backend_source_binding_rejects_before_execution(self):
        prior = self.run_backend()
        with patch.object(native_worker, "_source_bindings", return_value=[{"wrong": "source"}]):
            with self.assertRaisesRegex(RuntimeError, "defining source differs"):
                self.run_backend()
        self.assert_dead(prior["pid"])
        self.assertFalse(self.run_backend()["worker_reused"])

    def test_concurrent_calls_keep_request_identity(self):
        self.run_backend()
        with ThreadPoolExecutor(max_workers=3) as pool:
            rows = list(pool.map(lambda i: self.run_backend(FakeBackend(delay=0.01, label=str(i))), range(6)))
        self.assertEqual([row["metadata"]["label"] for row in rows], list(map(str, range(6))))
        self.assertEqual(len({row["pid"] for row in rows}), 1)

    def test_keyboard_interrupt_confirms_cleanup(self):
        prior = self.run_backend()
        with patch.object(native_worker, "_receive", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_backend(FakeBackend(delay=5))
        self.assert_dead(prior["pid"])
        self.assertFalse(self.run_backend()["worker_reused"])

    def test_unconfirmed_cleanup_does_not_discard_ownership(self):
        self.run_backend()
        owned = native_worker._WORKER
        with (
            patch.object(owned.guard, "stop", side_effect=RuntimeError("unconfirmed")),
            patch.object(owned.guard, "start") as launch,
        ):
            with self.assertRaisesRegex(RuntimeError, "unconfirmed"):
                native_worker.close_reusable_worker()
            self.assertIs(native_worker._WORKER, owned)
            self.assertTrue(owned.retiring)
            with self.assertRaisesRegex(RuntimeError, "unconfirmed"):
                self.run_backend()
            launch.assert_not_called()

    def test_invalid_deadlines_do_not_launch(self):
        for timeout in (0, -1, float("nan"), float("inf")):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                self.run_backend(timeout=timeout)
        self.assertIsNone(native_worker._WORKER)


class PortableFallbackTests(unittest.TestCase):
    def test_portable_path_retains_existing_fresh_process_contract(self):
        result = {"success": True, "metadata": {"unchanged": True}, "called": "opaque"}
        with (
            patch.object(native_worker.sys, "platform", "darwin"),
            patch("prodock.dock.supervised.run_backend", return_value=result) as run,
        ):
            value = native_worker.run_reusable_backend(FakeBackend(), {}, 2)
        self.assertEqual(value["metadata"], result["metadata"])
        self.assertEqual(value["worker_contract"], "portable_fresh_process")
        self.assertFalse(value["worker_reused"])
        run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
