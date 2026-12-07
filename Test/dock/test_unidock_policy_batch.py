"""Policy/group/checkpoint integration using fabricated text, no chemistry."""

from dataclasses import asdict, replace
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

from prodock.dock.batch import BatchDock, DockResult, DockTask, prepare_execution_payload, validate_worker_result
from prodock.dock.campaign import Campaign, SoftwareSpec, LigandSpec
from prodock.dock.config import BatchConfig
from prodock.dock.runtime import _dependencies, task_identity


class BatchSearchPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.input = self.root / "input.txt"
        self.input.write_text("fabricated input")
        self.exe = self.root / "engine"
        self.exe.write_text("fabricated executable")
        self.exe.chmod(0o755)

    def tearDown(self):
        self.temp.cleanup()

    def task(self, index=0, policy="balanced"):
        return DockTask(
            job_id=f"job-{index}",
            receptor_id="rec",
            ligand_id=f"lig-{index}",
            engine_name="unidock",
            receptor=str(self.input),
            ligand=str(self.input),
            executable=str(self.exe),
            cpu=1,
            seed=31,
            exhaustiveness=None,
            n_poses=50,
            engine_options={"search_policy": policy},
            out_path=str(self.root / f"{index}.pdbqt"),
        )

    @staticmethod
    def result(payload):
        Path(payload["out_path"]).write_text("fabricated result")
        return asdict(
            DockResult(
                **{
                    key: payload[key]
                    for key in ("job_id", "receptor_id", "engine_name", "ligand_id", "out_path", "log_path")
                },
                success=True,
            )
        )

    def test_payload_resolves_policy_without_mutating_task(self):
        task = self.task()
        resolved = prepare_execution_payload(asdict(task), 1, 1)
        self.assertEqual(resolved["exhaustiveness"], 384)
        self.assertEqual(resolved["engine_options"]["max_step"], 40)
        self.assertEqual(resolved["execution_context"]["unidock_search_policy"]["name"], "balanced")
        self.assertIsNone(task.exhaustiveness)
        self.assertEqual(task.engine_options, {"search_policy": "balanced"})

    def test_conflict_rejected_before_worker_for_finite_and_generator(self):
        task = replace(self.task(), exhaustiveness=8)
        for tasks in ([task], iter([task])):
            with patch("prodock.dock.batch.worker_process_batch") as worker:
                with self.assertRaisesRegex(ValueError, "requires exhaustiveness"):
                    BatchDock(cpu_budget=1, progress=False).run_tasks(tasks)
                worker.assert_not_called()

    def test_grouping_uses_resolved_policy_for_list_and_generator(self):
        for generator in (False, True):
            calls = []

            def worker(payloads):
                calls.append(payloads)
                return [self.result(payload) for payload in payloads]

            tasks = [self.task(0, "fast"), self.task(1, "fast"), self.task(2, "balanced")]
            with (
                patch("prodock.dock.batch.gpu_device", return_value="GPU-fake"),
                patch("prodock.dock.batch.worker_process_batch", worker),
            ):
                result = BatchDock(cpu_budget=1, progress=False, gpu_batch_size=16, ordered=True).run_tasks(
                    iter(tasks) if generator else tasks
                )
            self.assertEqual([len(call) for call in calls], [2, 1])
            self.assertEqual([call[0]["exhaustiveness"] for call in calls], [128, 384])
            self.assertEqual([r.job_id for r in result], ["job-0", "job-1", "job-2"])

    def test_checkpoint_reuses_same_policy_and_invalidates_changed_policy(self):
        calls = []

        def worker(payloads):
            calls.extend(payloads)
            return [self.result(payload) for payload in payloads]

        batch = BatchDock(
            cpu_budget=1, progress=False, gpu_batch_size=16, checkpoint_path=self.root / "checkpoint.sqlite"
        )
        with (
            patch("prodock.dock.batch.gpu_device", return_value="GPU-fake"),
            patch("prodock.dock.batch.worker_process_batch", worker),
        ):
            batch.run_tasks([self.task()])
            self.assertEqual(len(calls), 1)
            batch.run_tasks([self.task()])
            self.assertEqual(len(calls), 1)
            batch.run_tasks([self.task(policy="fast")])
            self.assertEqual(len(calls), 2)
        self.assertEqual([p["exhaustiveness"] for p in calls], [384, 128])
        self.assertNotEqual(
            calls[0]["execution_context"]["declared_batch_identity"],
            calls[1]["execution_context"]["declared_batch_identity"],
        )

    def test_shared_result_validation_rejects_wrong_identity(self):
        payload = asdict(self.task())
        result = self.result(payload)
        validate_worker_result(payload, result)
        for key in ("job_id", "ligand_id", "receptor_id", "engine_name", "out_path", "log_path"):
            with self.assertRaisesRegex(RuntimeError, f"mismatched {key}"):
                validate_worker_result(payload, {**result, key: "wrong"})

    def test_campaign_preserves_explicit_none_through_json_and_batch_tasks(self):
        inputs = self.root / "inputs"
        inputs.mkdir()
        (inputs / "lig.pdbqt").write_text("opaque input")
        for use_override in (False, True):
            options = {"unidock": {"engine_options": {"search_policy": "balanced"}}}
            if use_override:
                options["unidock"]["exhaustiveness"] = None
            campaign = Campaign.from_lists(
                self.root / ("override" if use_override else "global"),
                ["rec"],
                [self.input],
                [((0, 0, 0), (20, 20, 20))],
                ["unidock"],
                [inputs],
                cpu=1,
                exhaustiveness=8 if use_override else None,
                engine_overrides=options,
            )
            copied = Campaign.from_dict(campaign.to_dict())
            self.assertIsNone(copied.receptors[0].softwares[0].exhaustiveness)
            path = self.root / f"campaign-{use_override}.json"
            copied.save_json(path)
            config = BatchConfig.from_file(path)
            tasks = BatchDock(progress=False).create_tasks_from_receptors(config.receptors)
            self.assertEqual(len(tasks), 1)
            self.assertIsNone(tasks[0].exhaustiveness)
            resolved = prepare_execution_payload(asdict(tasks[0]), 1, 1)
            self.assertEqual(resolved["exhaustiveness"], 384)

    def test_campaign_missing_field_keeps_legacy_default(self):
        self.assertEqual(SoftwareSpec.from_dict({"name": "vina"}).exhaustiveness, 16)
        self.assertIsNone(SoftwareSpec.from_dict({"name": "unidock", "exhaustiveness": None}).exhaustiveness)

    def test_named_policy_rejects_fractional_and_boolean_before_integer_cast(self):
        inputs = self.root / "policy-inputs"
        inputs.mkdir()
        (inputs / "lig.pdbqt").write_text("opaque input")
        for value in (384.9, 384.0, True, "384"):
            with self.assertRaisesRegex(ValueError, "integer or None"):
                SoftwareSpec.from_dict(
                    {"name": "unidock", "exhaustiveness": value, "engine_options": {"search_policy": "balanced"}}
                )
            with self.assertRaisesRegex(ValueError, "integer or None"):
                Campaign.from_lists(
                    self.root / "invalid-policy",
                    ["rec"],
                    [self.input],
                    [((0, 0, 0), (20, 20, 20))],
                    ["unidock"],
                    [inputs],
                    cpu=1,
                    exhaustiveness=value,
                    engine_overrides={"unidock": {"engine_options": {"search_policy": "balanced"}}},
                )
        # Preserve legacy conversion behavior; strict policy handling is additive.
        self.assertEqual(SoftwareSpec.from_dict({"name": "vina", "exhaustiveness": "16"}).exhaustiveness, 16)

    def test_policy_identity_ignores_same_named_cwd_file_and_directory(self):
        payload = prepare_execution_payload(asdict(self.task(policy="fast")), 1, 1)
        original_cwd = Path.cwd()
        try:
            os.chdir(self.root)
            expected = task_identity(payload)
            collision = self.root / "fast"
            collision.mkdir()
            self.assertEqual(task_identity(payload), expected)
            collision.rmdir()
            collision.write_text("unrelated file")
            self.assertEqual(task_identity(payload), expected)
            dependency = self.root / "model.bin"
            dependency.write_text("genuine dependency")
            self.assertEqual(list(_dependencies({"model": str(dependency)})), ["/model"])
            with self.assertRaisesRegex(ValueError, "must be a file"):
                _dependencies({"model": str(self.root)})
        finally:
            os.chdir(original_cwd)

    def test_explicit_ligand_output_roundtrips_without_changing_defaults(self):
        spec = SoftwareSpec("gnina", ligands=[LigandSpec("lig", "input.sdf")])
        self.assertEqual(spec.to_dict()["ligands"], [{"id": "lig", "ligand": "input.sdf"}])
        spec.ligands[0].out = "output.sdf"
        restored = SoftwareSpec.from_dict(spec.to_dict())
        self.assertEqual(restored.ligands[0].out, "output.sdf")


if __name__ == "__main__":
    unittest.main()
