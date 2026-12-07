"""Scheduling/transaction tests use text placeholders and fake executables only."""

import concurrent.futures
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from prodock.dock.batch import BatchDock, DockResult, DockTask, worker_process_job_using_singledock
from prodock.dock.common_binary import BaseBinaryEngine
from prodock.dock.registry import register
from prodock.dock.runtime import _gpu_uuid, cpu_allocation, gpu_device, gpu_owner, prepare_payload


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.receptor = self.root / "receptor.txt"
        self.ligand = self.root / "ligand.txt"
        self.receptor.write_text("input placeholder")
        self.ligand.write_text("input placeholder")
        self.exe = self.root / "mock-engine"
        self.exe.write_text(
            f"#!{sys.executable}\nimport sys\nfrom pathlib import"
            " Path\na=sys.argv\nPath(a[a.index('--out')+1]).write_text('output placeholder')\n"
        )
        self.exe.chmod(0o755)
        register("mock", BaseBinaryEngine)

    def tearDown(self):
        self.temporary.cleanup()

    def test_gpu_numeric_and_uuid_aliases_share_one_owner(self):
        from types import SimpleNamespace

        inventory = SimpleNamespace(stdout="0, GPU-synthetic-alias-test\n1, GPU-other\n")
        active, maximum = 0, 0
        lock = threading.Lock()

        def own(token):
            nonlocal active, maximum
            with gpu_owner(token):
                with lock:
                    active += 1
                    maximum = max(maximum, active)
                time.sleep(0.03)
                with lock:
                    active -= 1

        with patch("subprocess.run", return_value=inventory):
            self.assertEqual(_gpu_uuid("0"), _gpu_uuid("GPU-synthetic-alias-test"))
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(own, ["0", "GPU-synthetic-alias-test"]))
        self.assertEqual(maximum, 1)

    def test_unknown_gpu_inventory_uses_guard_against_resolved_owner(self):
        entered, release, fallback_entered = threading.Event(), threading.Event(), threading.Event()

        def resolved():
            with gpu_owner("resolved"):
                entered.set()
                release.wait(2)

        def fallback():
            with gpu_owner("unknown"):
                fallback_entered.set()

        with (
            patch(
                "prodock.dock.runtime._gpu_uuid",
                side_effect=lambda token: "GPU-synthetic-guard-test" if token == "resolved" else None,
            ),
            concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool,
        ):
            first = pool.submit(resolved)
            self.assertTrue(entered.wait(1))
            second = pool.submit(fallback)
            self.assertFalse(fallback_entered.wait(0.05))
            release.set()
            first.result(timeout=2)
            second.result(timeout=2)
        self.assertTrue(fallback_entered.is_set())

    def task(self, index=0, **kwargs):
        return DockTask(
            job_id=f"job-{index}",
            receptor_id="rec",
            ligand_id=f"lig-{index}",
            engine_name="mock",
            receptor=str(self.receptor),
            ligand=str(self.ligand),
            center=(0, 0, 0),
            size=(1, 1, 1),
            out_path=str(self.root / f"{index}.txt"),
            executable=str(self.exe),
            seed=31,
            **kwargs,
        )

    @staticmethod
    def result(payload):
        Path(payload["out_path"]).write_text("output placeholder")
        return asdict(
            DockResult(
                **{
                    k: payload[k]
                    for k in ("job_id", "receptor_id", "engine_name", "ligand_id", "out_path", "log_path")
                },
                success=True,
            )
        )

    def test_streaming_is_bounded_and_results_follow_input(self):
        consumed = []
        first_finished = threading.Event()

        def tasks():
            for i in range(40):
                consumed.append(i)
                if not first_finished.is_set():
                    self.assertLessEqual(len(consumed), 4)
                yield self.task(i)

        def worker(payload):
            time.sleep(0.03 if payload["job_id"] == "job-0" else 0.001)
            first_finished.set()
            return self.result(payload)

        with (
            patch(
                "prodock.dock.batch.concurrent.futures.ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor
            ),
            patch("prodock.dock.batch.worker_process_job_using_singledock", worker),
        ):
            results = BatchDock(
                n_jobs=2, cpu_budget=2, progress=False, ordered=True, manifest_path=self.root / "manifest.json"
            ).run_tasks(tasks())
        self.assertEqual([r.job_id for r in results], [f"job-{i}" for i in range(40)])
        manifest = json.loads((self.root / "manifest.json").read_text())
        self.assertEqual([t["job_id"] for t in manifest["tasks"]], [r.job_id for r in results])
        self.assertEqual({t["seed"] for t in manifest["tasks"]}, {31})

    def test_checkpoint_only_runs_missing_or_changed_tasks(self):
        batch = BatchDock(progress=False, cpu_budget=1, checkpoint_path=self.root / "checkpoint.sqlite")
        tasks = [self.task(0), self.task(1), self.task(2)]
        with patch("prodock.dock.batch.worker_process_job_using_singledock", side_effect=self.result) as worker:
            batch.run_tasks(tasks)
            self.assertEqual(worker.call_count, 3)
            worker.reset_mock()
            resumed = batch.run_tasks(reversed(tasks))
            self.assertEqual(worker.call_count, 0)
            self.assertEqual([r.job_id for r in resumed], ["job-2", "job-1", "job-0"])
            self.assertTrue(all(r.metadata["checkpoint"]["hit"] for r in resumed))
            Path(tasks[1].out_path).write_text("corrupt")
            batch.run_tasks(tasks)
            self.assertEqual(worker.call_count, 1)
            worker.reset_mock()
            batch.run_tasks([replace(tasks[0], seed=99), tasks[1], tasks[2]])
            self.assertEqual(worker.call_count, 1)

    def test_failed_tasks_are_not_reused_and_prior_commit_survives_exception(self):
        batch = BatchDock(progress=False, cpu_budget=1, checkpoint_path=self.root / "checkpoint.sqlite")

        def interrupted():
            yield self.task(0)
            raise RuntimeError("interruption")

        with patch("prodock.dock.batch.worker_process_job_using_singledock", side_effect=self.result):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                batch.run_tasks(interrupted())
        with patch("prodock.dock.batch.worker_process_job_using_singledock", side_effect=self.result) as worker:
            batch.run_tasks([self.task(0), self.task(1)])
            self.assertEqual(worker.call_count, 1)

    def test_input_change_during_run_is_not_certified(self):
        def moving_input(payload):
            self.ligand.write_text("changed input")
            return self.result(payload)

        batch = BatchDock(progress=False, cpu_budget=1, checkpoint_path=self.root / "checkpoint.sqlite")
        with patch("prodock.dock.batch.worker_process_job_using_singledock", moving_input):
            result = batch.run_tasks([self.task()])[0]
        self.assertFalse(result.success)
        self.assertIn("changed during", result.error)

    def test_duplicate_ids_and_output_destinations_are_rejected(self):
        with patch("prodock.dock.batch.worker_process_job_using_singledock", side_effect=self.result):
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                BatchDock(progress=False, cpu_budget=1).run_tasks([self.task(), self.task()])
            with self.assertRaisesRegex(ValueError, "share an output"):
                BatchDock(progress=False, cpu_budget=1).run_tasks(
                    [self.task(), replace(self.task(1), out_path=self.task().out_path)]
                )

    def test_worker_identity_mismatch_is_rejected(self):
        def wrong(payload):
            return {**self.result(payload), "ligand_id": "wrong"}

        with patch("prodock.dock.batch.worker_process_job_using_singledock", wrong):
            with self.assertRaisesRegex(RuntimeError, "mismatched ligand_id"):
                BatchDock(progress=False, cpu_budget=1).run_tasks([self.task()])

    def test_late_sequence_conflicts_fail_before_any_engine_call(self):
        first = self.task(0)
        for last in (first, replace(self.task(3), log_path=first.out_path), replace(self.task(3), cpu=8)):
            with patch("prodock.dock.batch.worker_process_batch") as worker:
                with self.assertRaises(ValueError):
                    BatchDock(progress=False, cpu_budget=1).run_tasks([first, self.task(1), self.task(2), last])
                worker.assert_not_called()

    def test_finite_manifest_retains_unconsumed_requests_after_interrupt(self):
        path = self.root / "declared.json"
        tasks = [self.task(i) for i in range(7)]

        def interrupt(payloads):
            initial = json.loads(path.read_text())
            self.assertTrue(initial["declaration_complete"])
            self.assertFalse(initial["execution_finalized"])
            self.assertEqual(len(initial["tasks"]), len(tasks))
            raise KeyboardInterrupt()

        with patch("prodock.dock.batch.worker_process_batch", interrupt):
            with self.assertRaises(KeyboardInterrupt):
                BatchDock(progress=False, cpu_budget=1, manifest_path=path).run_tasks(tasks)
        final = json.loads(path.read_text())
        self.assertEqual([r["job_id"] for r in final["tasks"]], [t.job_id for t in tasks])
        self.assertFalse(any(r["status"] == "complete" for r in final["tasks"]))

    def test_allocation_and_engine_option_thread_override(self):
        with patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "2", "SLURM_CPUS_ON_NODE": "8"}):
            self.assertEqual(cpu_allocation(16), 2)
        payload = asdict(self.task())
        self.assertEqual(prepare_payload(payload, 2, 8)["cpu"], 4)
        payload["engine_options"] = {"cpu": 8}
        with self.assertRaisesRegex(ValueError, "exceeds CPU allocation"):
            prepare_payload(payload, 2, 8)

    def test_gpu_visibility_and_one_owner_per_scheduler(self):
        tasks = [replace(self.task(i), engine_name="unidock") for i in range(8)]
        active = 0
        maximum = 0
        mutex = threading.Lock()

        def worker(payload):
            nonlocal active, maximum
            with mutex:
                active += 1
                maximum = max(maximum, active)
            time.sleep(0.005)
            result = self.result(payload)
            with mutex:
                active -= 1
            return result

        with (
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-test"}),
            patch(
                "prodock.dock.batch.concurrent.futures.ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor
            ),
            patch("prodock.dock.batch.worker_process_batch", lambda payloads: [worker(p) for p in payloads]),
        ):
            BatchDock(n_jobs=2, cpu_budget=2, progress=False).run_tasks(tasks)
            self.assertEqual(gpu_device(asdict(tasks[0])), "GPU-test")
        self.assertEqual(maximum, 1)
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            with self.assertRaisesRegex(ValueError, "CUDA_VISIBLE_DEVICES"):
                gpu_device(asdict(tasks[0]))

    def test_worker_atomically_publishes_success(self):
        task = self.task()
        Path(task.out_path).write_text("previous")
        result = worker_process_job_using_singledock(asdict(task))
        self.assertTrue(result["success"], result.get("error"))
        self.assertEqual(Path(task.out_path).read_text(), "output placeholder")
        self.assertFalse(list(self.root.glob(".0-*")))

    def test_shared_dependencies_are_hashed_once_per_run(self):
        from prodock.dock.runtime import file_digest

        reads = []

        def tracked(path):
            reads.append(Path(path).resolve())
            return file_digest(path)

        with (
            patch("prodock.dock.runtime.file_digest", tracked),
            patch("prodock.dock.batch.worker_process_job_using_singledock", side_effect=self.result),
        ):
            BatchDock(progress=False, cpu_budget=1, checkpoint_path=self.root / "journal.sqlite").run_tasks(
                [self.task(0), self.task(1)]
            )
        self.assertEqual(reads.count(self.receptor.resolve()), 1)
        self.assertEqual(reads.count(self.exe.resolve()), 1)

    def test_compatible_gpu_batches_keep_input_identity(self):
        tasks = [replace(self.task(i), engine_name="unidock", seed=31 if i < 17 else 32) for i in range(23)]
        sizes = []

        def batch_worker(payloads):
            sizes.append(len(payloads))
            self.assertEqual(len({p["seed"] for p in payloads}), 1)
            return [self.result(payload) for payload in reversed(payloads)]

        with (
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-test-scheduler"}),
            patch("prodock.dock.batch.worker_process_batch", batch_worker),
        ):
            results = BatchDock(progress=False, cpu_budget=1, gpu_batch_size=16, ordered=True).run_tasks(tasks)
        self.assertEqual(sizes, [16, 1, 6])
        self.assertEqual([r.job_id for r in results], [t.job_id for t in tasks])

    def test_unidock_checkpoint_binds_order_and_neighbour_input(self):
        tasks = [replace(self.task(i), engine_name="unidock") for i in range(3)]
        batch = BatchDock(
            progress=False,
            cpu_budget=1,
            gpu_batch_size=16,
            checkpoint_path=self.root / "groups.sqlite",
            ordered=True,
        )
        calls = []

        def worker(payloads):
            calls.append([p["job_id"] for p in payloads])
            return [self.result(p) for p in payloads]

        with (
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-test"}),
            patch("prodock.dock.batch.worker_process_batch", worker),
        ):
            batch.run_tasks(tasks)
            calls.clear()
            self.assertTrue(all(r.metadata["checkpoint"]["hit"] for r in batch.run_tasks(tasks)))
            self.assertEqual(calls, [])
            batch.run_tasks(list(reversed(tasks)))
            self.assertEqual(calls, [["job-2", "job-1", "job-0"]])
            calls.clear()
            changed = self.root / "changed-ligand.txt"
            changed.write_text("different input")
            batch.run_tasks([tasks[2], replace(tasks[1], ligand=str(changed)), tasks[0]])
            # The other two inputs are unchanged but their sampling group changed.
            self.assertEqual(calls, [["job-2", "job-1", "job-0"]])

    def test_unidock_partial_resume_preserves_declared_group_boundaries(self):
        tasks = [replace(self.task(i), engine_name="unidock") for i in range(17)]
        batch = BatchDock(
            progress=False,
            cpu_budget=1,
            gpu_batch_size=16,
            checkpoint_path=self.root / "partial.sqlite",
            ordered=True,
            manifest_path=self.root / "groups.json",
        )
        calls = []

        def worker(payloads):
            calls.append([p["job_id"] for p in payloads])
            return [self.result(p) for p in payloads]

        with (
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-test"}),
            patch("prodock.dock.batch.worker_process_batch", worker),
        ):
            batch.run_tasks(tasks)
            original = json.loads((self.root / "groups.json").read_text())
            calls.clear()
            for index in (0, 16):
                Path(tasks[index].out_path).write_text("corrupt")
            resumed = batch.run_tasks(tasks)
            self.assertEqual(calls, [["job-0"], ["job-16"]])
            self.assertEqual(sum(bool(r.metadata.get("checkpoint", {}).get("hit")) for r in resumed), 15)
            current = json.loads((self.root / "groups.json").read_text())
            self.assertEqual([r["identity"] for r in original["tasks"]], [r["identity"] for r in current["tasks"]])
            self.assertEqual(current["tasks"][0]["declared_batch_members"], [f"job-{i}" for i in range(16)])
            calls.clear()
            batch.run_tasks(tasks)
            self.assertEqual(calls, [])

    def test_unidock_changed_neighbour_during_execution_invalidates_whole_group(self):
        other = self.root / "neighbour.txt"
        other.write_text("original neighbour")
        tasks = [
            replace(self.task(0), engine_name="unidock"),
            replace(self.task(1), engine_name="unidock", ligand=str(other)),
        ]

        def worker(payloads):
            other.write_text("mutated neighbour")
            return [self.result(p) for p in payloads]

        with (
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-test"}),
            patch("prodock.dock.batch.worker_process_batch", worker),
        ):
            result = BatchDock(
                progress=False, cpu_budget=1, gpu_batch_size=16, checkpoint_path=self.root / "changed.sqlite"
            ).run_tasks(tasks)
        self.assertFalse(any(r.success for r in result))
        self.assertTrue(all("changed during" in r.error for r in result))

    def test_killed_scheduler_resumes_its_committed_task(self):
        """A real killed process must leave its last SQLite commit reusable."""
        import prodock.dock.batch as batch_module

        code_root = Path(batch_module.__file__).resolve().parents[2]
        script = self.root / "child.py"
        journal = self.root / "interrupted.sqlite"
        barrier = self.root / "committed"
        tasks = [asdict(self.task(0)), asdict(self.task(1))]
        script.write_text(
            "\n".join([
                "import sys,types,pathlib,time,json",
                f"root=pathlib.Path({str(code_root)!r})",
                (
                    "for name,path in"
                    " [('prodock',root/'prodock'),('prodock.dock',root/'prodock/dock'),"
                    "('prodock.io',root/'prodock/io')]:"
                ),
                " m=types.ModuleType(name);m.__path__=[str(path)];sys.modules[name]=m",
                "from dataclasses import asdict",
                "from prodock.dock.batch import BatchDock,DockTask,DockResult",
                "import prodock.dock.batch as batch_module",
                "from prodock.dock.registry import register",
                "from prodock.dock.common_binary import BaseBinaryEngine",
                "register('mock',BaseBinaryEngine)",
                f"tasks=json.loads({json.dumps(tasks)!r})",
                "def worker(p):",
                " pathlib.Path(p['out_path']).write_text('output placeholder')",
                (
                    " return asdict(DockResult(**{k:p[k] for k in"
                    " ('job_id','receptor_id','engine_name','ligand_id','out_path','log_path')},success=True))"
                ),
                "batch_module.worker_process_job_using_singledock=worker",
                "def stream():",
                " yield DockTask(**tasks[0])",
                f" pathlib.Path({str(barrier)!r}).write_text('committed')",
                " time.sleep(60)",
                " yield DockTask(**tasks[1])",
                f"BatchDock(progress=False,cpu_budget=1,checkpoint_path={str(journal)!r}).run_tasks(stream())",
            ])
        )
        child = subprocess.Popen([sys.executable, str(script)])
        try:
            deadline = time.monotonic() + 10
            while not barrier.exists() and child.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(barrier.exists())
            child.kill()
            child.wait(timeout=5)
            with patch(
                "prodock.dock.batch.worker_process_job_using_singledock", side_effect=self.result
            ) as worker:
                results = BatchDock(progress=False, cpu_budget=1, checkpoint_path=journal).run_tasks(
                    [self.task(0), self.task(1)]
                )
            self.assertEqual(worker.call_count, 1)
            self.assertTrue(results[0].metadata["checkpoint"]["hit"])
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)

    def test_execution_options_are_additive_and_validated(self):
        batch = BatchDock.from_config(
            {"engine": "mock", "rows": []}, execution_options={"ordered": True, "gpu_batch_size": 16}
        )
        self.assertTrue(batch.ordered)
        self.assertEqual(batch.gpu_batch_size, 16)
        with self.assertRaisesRegex(ValueError, "Unsupported docking execution"):
            BatchDock.from_config({}, execution_options={"seed": 2})

    def test_gpu_batch_capacity_changes_checkpoint_identity(self):
        from prodock.dock.unidock import UniDockEngine

        register("unidock", UniDockEngine)
        task = replace(self.task(), engine_name="unidock")
        checkpoint = self.root / "batch-size.sqlite"
        with (
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-test-scheduler"}),
            patch(
                "prodock.dock.batch.worker_process_batch",
                side_effect=lambda values: [self.result(p) for p in values],
            ) as worker,
        ):
            BatchDock(progress=False, cpu_budget=1, checkpoint_path=checkpoint, gpu_batch_size=16).run_tasks(
                [task]
            )
            BatchDock(progress=False, cpu_budget=1, checkpoint_path=checkpoint, gpu_batch_size=64).run_tasks(
                [task]
            )
            self.assertEqual(worker.call_count, 2)

    def test_timeout_preserves_existing_output(self):
        self.exe.write_text(
            f"#!{sys.executable}\nimport sys,time\nfrom pathlib import"
            " Path\na=sys.argv\nPath(a[a.index('--out')+1]).write_text('partial')\ntime.sleep(5)\n"
        )
        task = self.task(timeout=0.1)
        Path(task.out_path).write_text("previous valid output")
        start = time.monotonic()
        result = worker_process_job_using_singledock(asdict(task))
        self.assertFalse(result["success"])
        self.assertLess(time.monotonic() - start, 3)
        self.assertEqual(Path(task.out_path).read_text(), "previous valid output")
        self.assertFalse(list(self.root.glob(".0-*")))


if __name__ == "__main__":
    unittest.main()
