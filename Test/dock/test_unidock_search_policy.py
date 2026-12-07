"""Explicit GPU search settings; fake records/executables, no docking claims."""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from prodock.dock.batch import DockTask
from prodock.dock.runtime import compatibility_key, file_digest, task_identity
from prodock.dock.unidock import UniDockEngine, resolve_search_policy, run_task_batch


ATOM = "ATOM      1  C   TST A   1       0.000   0.000   0.000  1.00  0.00     0.000 C\n"


class SearchPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.input = self.root / "input.pdbqt"
        self.input.write_text(ATOM)
        self.exe = self.root / "unidock"
        self.exe.write_text("#!/bin/sh\nprintf 'Uni-Dock 1.2.0\\n'\n")
        self.exe.chmod(0o755)
        self.receipt = self.root / "capability.json"
        self.receipt.write_text(
            json.dumps(
                {"binary_sha256": file_digest(self.exe), "capabilities": ["unidock_max_gpu_memory_respected"]}
            )
        )

    def task(self, policy="legacy", chains=None, steps=None, index=0):
        options = {"search_policy": policy, "capability_receipt": str(self.receipt)}
        if steps is not None:
            options["max_step"] = steps
        return asdict(
            DockTask(
                job_id=str(index),
                receptor_id="R",
                ligand_id=str(index),
                engine_name="unidock",
                receptor=str(self.input),
                ligand=str(self.input),
                center=(0, 0, 0),
                size=(20, 20, 20),
                cpu=1,
                seed=42,
                exhaustiveness=chains,
                n_poses=50,
                executable=str(self.exe),
                out_path=str(self.root / f"{index}.pdbqt"),
                engine_options=options,
            )
        )

    def test_legacy_preserves_omitted_and_explicit_command_settings(self):
        for chains, steps in ((None, None), (8, None), (8, 100), (None, 100)):
            with self.subTest(chains=chains, steps=steps):
                engine = UniDockEngine().set_executable(self.exe).set_exhaustiveness(chains)
                engine.max_step = steps
                command = engine._batch_command([self.input], self.root, 4096)
                self.assertEqual("--exhaustiveness" in command, chains is not None)
                self.assertEqual("--max_step" in command, steps is not None)
                if chains is not None:
                    self.assertEqual(command[command.index("--exhaustiveness") + 1], str(chains))
                if steps is not None:
                    self.assertEqual(command[command.index("--max_step") + 1], str(steps))
                resolved = resolve_search_policy(self.task(chains=chains, steps=steps))
                provenance = resolved["execution_context"]["unidock_search_policy"]
                self.assertEqual(provenance["chain_count"], 384 if chains is None else chains)
                self.assertEqual(provenance["max_step"], 40 if chains is None else steps)

    def test_named_policies_resolve_once_without_mutating_inputs(self):
        for policy, chains, steps in (("fast", 128, 20), ("balanced", 384, 40), ("detailed", 512, 40)):
            with self.subTest(policy=policy):
                original = self.task(policy)
                snapshot = deepcopy(original)
                resolved = resolve_search_policy(original)
                self.assertEqual(original, snapshot)
                self.assertEqual(resolved["exhaustiveness"], chains)
                self.assertEqual(resolved["engine_options"]["max_step"], steps)
                self.assertEqual(resolve_search_policy(resolved), resolved)
                engine = UniDockEngine().set_executable(self.exe)
                engine.search_policy = policy
                command = engine._batch_command([self.input], self.root, 4096)
                self.assertEqual(command[command.index("--exhaustiveness") + 1], str(chains))
                self.assertEqual(command[command.index("--max_step") + 1], str(steps))
                self.assertNotIn("--search_mode", command)

    def test_contradictions_fail_before_gpu_or_subprocess_access(self):
        for policy, chains, steps in (
            ("fast", 8, None),
            ("balanced", None, 20),
            ("detailed", 384, 40),
            ("balanced", True, None),
            ("fast", 128.0, None),
            ("fast", "128", None),
            ("balanced", None, 40.0),
        ):
            with self.subTest(policy=policy, chains=chains, steps=steps):
                with (
                    patch("prodock.dock.unidock.gpu_owner") as owner,
                    patch("prodock.dock.unidock.run_captured") as runner,
                ):
                    with self.assertRaisesRegex(ValueError, "requires"):
                        run_task_batch([self.task(policy, chains, steps)])
                    owner.assert_not_called()
                    runner.assert_not_called()

    def test_custom_requires_explicit_integer_limits_and_allows_uncapped_steps(self):
        for chains, steps in ((None, 40), (8, None), (True, 40), (8, -1), (8.5, 40), (8, 4.5)):
            with self.subTest(chains=chains, steps=steps), self.assertRaisesRegex(ValueError, "integer"):
                resolve_search_policy(self.task("custom", chains, steps))
        result = resolve_search_policy(self.task("custom", 64, 0))
        self.assertEqual(result["execution_context"]["unidock_search_policy"]["step_rule"], "heuristic")
        for policy in ("unknown", None, [], {}):
            with self.subTest(policy=policy), self.assertRaisesRegex(ValueError, "search_policy"):
                resolve_search_policy(self.task(policy))

    def test_policy_changes_group_and_checkpoint_identity(self):
        fast = resolve_search_policy(self.task("fast"))
        balanced = resolve_search_policy(self.task("balanced"))
        self.assertNotEqual(compatibility_key(fast), compatibility_key(balanced))
        self.assertNotEqual(task_identity(fast), task_identity(balanced))
        self.assertEqual(task_identity(fast), task_identity(resolve_search_policy(fast)))
        with self.assertRaisesRegex(ValueError, "mixes"):
            run_task_batch([self.task("fast", index=0), self.task("balanced", index=1)], own_gpu=False)

    def test_oom_retry_preserves_resolved_policy_and_records_it(self):
        commands = []

        def fake_run(command, *, log, **kwargs):
            commands.append(command)
            names = command[command.index("--gpu_batch") + 1 : command.index("--dir")]
            output = Path(command[command.index("--dir") + 1])
            complete = names[:1] if len(commands) == 1 else names
            for name in complete:
                (output / (Path(name).stem + "_out.pdbqt")).write_text("MODEL 1\n" + ATOM + "ENDMDL\n")
            log.write_text("CUDA out of memory" if len(commands) == 1 else "success")
            return int(len(commands) == 1)

        with (
            patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "GPU-test-search-policy"}),
            patch("prodock.dock.unidock.gpu_memory_budget", return_value={"budget_mib": 4096}),
            patch("prodock.dock.unidock.run_captured", fake_run),
        ):
            results = run_task_batch([self.task("balanced", index=i) for i in range(3)], own_gpu=False)
        self.assertEqual(len(commands), 3)
        for command in commands:
            self.assertEqual(command[command.index("--exhaustiveness") + 1], "384")
            self.assertEqual(command[command.index("--max_step") + 1], "40")
        self.assertTrue(all(r["success"] for r in results), results)
        for result in results:
            self.assertEqual(result["metadata"]["search_policy"]["chain_count"], 384)
            self.assertEqual(result["metadata"]["search_policy"]["max_step"], 40)
            self.assertEqual(result["metadata"]["search_policy"]["requested_pose_cap"], 50)
            self.assertEqual(result["metadata"]["search_policy"]["candidate_cap_before_clustering"], 384)
            self.assertEqual(result["metadata"]["search_policy"]["scientific_qualification"], "experimental")


if __name__ == "__main__":
    unittest.main()
