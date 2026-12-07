"""Contract and failure tests: fake executables, fabricated text records only."""

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from prodock.dock.batch import DockTask
from prodock.dock.gnina import GninaEngine
from prodock.dock.gpu_common import complete_pdbqt_output, gpu_memory_budget, validate_pdbqt
from prodock.dock.runtime import file_digest
from prodock.dock.unidock import UniDockEngine, run_task_batch
from prodock.dock.vina_gpu import VinaGPUEngine

ATOM = "ATOM      1  C   TST A   1       0.000   0.000   0.000  1.00  0.00     0.000 C\n"


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.input = self.root / "input.pdbqt"
        self.input.write_text(ATOM)
        self.exe = self.root / "fake-engine"
        self.exe.write_text("#!/bin/sh\nprintf 'Uni-Dock 1.2.0\\n'\n")
        self.exe.chmod(0o755)
        self.receipt = self.root / "receipt.json"
        self.receipt.write_text(
            json.dumps(
                {"binary_sha256": file_digest(self.exe), "capabilities": ["unidock_max_gpu_memory_respected"]}
            )
        )

    def tearDown(self):
        self.temporary.cleanup()

    def task(self, i):
        return asdict(
            DockTask(
                job_id=f"job/{i}",
                receptor_id="receptor",
                ligand_id=str(i),
                engine_name="unidock",
                receptor=str(self.input),
                ligand=str(self.input),
                center=(0, 0, 0),
                size=(20, 20, 20),
                cpu=1,
                seed=42,
                executable=str(self.exe),
                out_path=str(self.root / f"{i}.pdbqt"),
                engine_options={"capability_receipt": str(self.receipt)},
            )
        )

    def test_gnina_presets_leave_legacy_command_unchanged(self):
        self.assertNotIn("--cnn", GninaEngine()._build_cmd())
        cmd = GninaEngine("fast")._build_cmd()
        self.assertEqual(cmd[cmd.index("--cnn") + 1], "fast")
        self.assertEqual(cmd[cmd.index("--cnn_scoring") + 1], "rescore")
        self.assertFalse(GninaEngine("default").metadata["gpu_search_qualified"])
        self.assertIn("default1.0", GninaEngine("default1.0")._build_cmd())

    def test_unidock_command_enters_gpu_search_and_forwards_seed(self):
        engine = UniDockEngine().set_executable(self.exe).set_seed(17)
        command = engine._batch_command([self.input], self.root, 4096)
        self.assertIn("--gpu_batch", command)
        self.assertNotIn("--ligand", command)
        self.assertNotIn("--out", command)
        self.assertEqual(command[command.index("--seed") + 1], "17")
        self.assertEqual(command[command.index("--max_gpu_memory") + 1], "4096")

    def test_memory_budget_resolves_unique_uuid_prefix_and_rejects_ambiguity(self):
        inventory = SimpleNamespace(stdout="0, GPU-abc-111, 24000, 23000\n1, GPU-abc-222, 16000, 15000\n")
        with patch("prodock.dock.gpu_common.subprocess.run", return_value=inventory):
            with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "GPU-abc-1"}):
                budget = gpu_memory_budget(0)
            self.assertEqual(budget["device_uuid"], "GPU-abc-111")
            self.assertEqual(budget["budget_mib"], 18200)
            for token in ("GPU-abc", "GPU-missing"):
                with (
                    patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": token}),
                    self.assertRaisesRegex(ValueError, "uniquely match"),
                ):
                    gpu_memory_budget(0)

    def test_oom_split_only_retries_unfinished_identities(self):
        attempts = []
        first_finished = None

        def fake_run(command, *, log, timeout, env):
            nonlocal first_finished
            names = command[command.index("--gpu_batch") + 1 : command.index("--dir")]
            output = Path(command[command.index("--dir") + 1])
            attempts.append([Path(name).stem for name in names])
            completed = names[:1] if len(attempts) == 1 else names
            if len(attempts) == 1:
                first_finished = Path(completed[0]).stem
            for name in completed:
                (output / (Path(name).stem + "_out.pdbqt")).write_text("MODEL 1\n" + ATOM + "ENDMDL\n")
            log.write_text("CUDA out of memory" if len(attempts) == 1 else "success")
            return 1 if len(attempts) == 1 else 0

        with (
            patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "GPU-test-adapter"}),
            patch("prodock.dock.unidock.gpu_memory_budget", return_value={"budget_mib": 4096}),
            patch("prodock.dock.unidock.run_captured", fake_run),
        ):
            results = run_task_batch([self.task(i) for i in range(4)], own_gpu=False)
        self.assertTrue(all(r["success"] for r in results), results)
        self.assertEqual([r["job_id"] for r in results], [f"job/{i}" for i in range(4)])
        self.assertEqual([len(a) for a in attempts], [4, 2, 1])
        self.assertEqual(results[0]["metadata"]["batch_members"], [f"job/{i}" for i in range(4)])
        self.assertFalse(any(first_finished in a for a in attempts[1:]))

    def test_non_oom_failure_does_not_split(self):
        calls = []

        def failed(command, *, log, **kwargs):
            calls.append(command)
            log.write_text("unsupported input")
            return 1

        with (
            patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "GPU-test-adapter"}),
            patch("prodock.dock.unidock.gpu_memory_budget", return_value={"budget_mib": 4096}),
            patch("prodock.dock.unidock.run_captured", failed),
        ):
            results = run_task_batch([self.task(i) for i in range(3)], own_gpu=False)
        self.assertEqual(len(calls), 1)
        self.assertTrue(all(not r["success"] for r in results))

    def test_last_unfinished_request_gets_one_singleton_oom_retry(self):
        for singleton_succeeds in (True, False):
            with self.subTest(singleton_succeeds=singleton_succeeds):
                attempts = []

                def run(command, *, log, **kwargs):
                    names = command[command.index("--gpu_batch") + 1 : command.index("--dir")]
                    output = Path(command[command.index("--dir") + 1])
                    attempts.append(names)
                    completed = names[:1] if len(names) > 1 else (names if singleton_succeeds else [])
                    for name in completed:
                        (output / (Path(name).stem + "_out.pdbqt")).write_text("MODEL 1\n" + ATOM + "ENDMDL\n")
                    log.write_text("CUDA out of memory" if len(names) > 1 or not singleton_succeeds else "success")
                    return int(len(names) > 1 or not singleton_succeeds)

                with (
                    patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "GPU-test-adapter"}),
                    patch("prodock.dock.unidock.gpu_memory_budget", return_value={"budget_mib": 4096}),
                    patch("prodock.dock.unidock.run_captured", run),
                ):
                    results = run_task_batch([self.task(0), self.task(1)], own_gpu=False)
                self.assertEqual([len(a) for a in attempts], [2, 1])
                self.assertNotEqual(attempts[0][0], attempts[1][0])
                self.assertTrue(results[0]["success"])
                self.assertEqual(results[1]["success"], singleton_succeeds)

    def test_unidock_direct_entry_owns_gpu(self):
        from prodock.dock import runtime

        def run(command, *, log, **kwargs):
            self.assertIsNotNone(runtime._GPU_LEASE.value)
            names = command[command.index("--gpu_batch") + 1 : command.index("--dir")]
            output = Path(command[command.index("--dir") + 1])
            for name in names:
                (output / (Path(name).stem + "_out.pdbqt")).write_text("MODEL 1\n" + ATOM + "ENDMDL\n")
            log.write_text("success")
            return 0

        engine = UniDockEngine().set_receptor(self.input).set_ligand(self.input).set_box([0, 0, 0], [20, 20, 20])
        engine.set_executable(self.exe).set_out(self.root / "single.pdbqt")
        engine.capability_receipt = self.receipt
        with (
            patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "GPU-t06-single-test"}),
            patch.object(runtime, "_gpu_uuid", return_value="GPU-t06-single-test"),
            patch("prodock.dock.unidock.gpu_memory_budget", return_value={"budget_mib": 4096}),
            patch("prodock.dock.unidock.run_captured", run),
        ):
            engine.run()
        self.assertIsNone(runtime._GPU_LEASE.value)
        self.assertTrue((self.root / "single.pdbqt").exists())

    def test_partial_or_wrong_identity_output_is_not_complete(self):
        out = self.root / "output.pdbqt"
        out.write_text("MODEL 1\n" + ATOM)
        expected = validate_pdbqt(self.input)
        self.assertFalse(complete_pdbqt_output(out, expected))
        out.write_text("MODEL 1\n" + ATOM.replace("    1  C", "    2  C") + "ENDMDL\n")
        self.assertFalse(complete_pdbqt_output(out, expected))

    def test_unsupported_boron_and_macrocycles_are_explicit(self):
        for atom_type, message in (("B", "Boron"), ("CG0", "Macrocycle")):
            self.input.write_text(ATOM[:-2] + atom_type + "\n")
            with self.assertRaisesRegex(ValueError, message):
                validate_pdbqt(self.input)

    def test_unverified_unidock_cap_fails_before_execution(self):
        task = self.task(0)
        task["engine_options"] = {}
        with (
            patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "GPU-test-adapter"}),
            patch("prodock.dock.unidock.run_captured") as runner,
        ):
            result = run_task_batch([task], own_gpu=False)[0]
        self.assertFalse(result["success"])
        self.assertIn("capability receipt", result["error"])
        runner.assert_not_called()

    def test_vina_gpu_does_not_translate_exhaustiveness_or_cpu_flags(self):
        engine = VinaGPUEngine().set_cpu(3)
        with self.assertRaisesRegex(ValueError, "no exhaustiveness"):
            engine.set_exhaustiveness(8)
        with self.assertRaisesRegex(ValueError, "no device selector"):
            engine.set_device(1)
        command = engine._build_cmd()
        self.assertIn("--thread", command)
        self.assertNotIn("--cpu", command)
        self.assertNotIn("--exhaustiveness", command)

    def test_vina_gpu_envelope_covers_receptor_torsions_and_pose_count(self):
        engine = (
            VinaGPUEngine()
            .set_receptor(self.input)
            .set_ligand(self.input)
            .set_box((0, 0, 0), (20, 20, 20))
            .set_out(self.root / "poses.pdbqt")
            .set_executable(self.exe)
        )
        engine.experimental = True
        engine.opencl_binary_path = self.root
        for kernel in ("Kernel1_Opt.bin", "Kernel2_Opt.bin"):
            (self.root / kernel).write_text("fake kernel")
        envelope = {
            "device_uuid": "GPU-test",
            "receptor_sha256": file_digest(self.input),
            "thread": 8000,
            "search_depth": None,
            "rilc_bfgs": 1,
            "max_box": [20, 20, 20],
            "max_ligand_atoms": 1,
            "max_ligand_torsions": 0,
            "max_n_poses": 20,
            "peak_vram_mib": 5000,
        }
        with (
            patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "GPU-test"}),
            patch("prodock.dock.vina_gpu.require_version", return_value="2.1"),
            patch("prodock.dock.vina_gpu.subprocess.run", return_value=SimpleNamespace(stdout="GPU-test\n")),
            patch(
                "prodock.dock.vina_gpu.gpu_memory_budget",
                return_value={"device_uuid": "GPU-test", "budget_mib": 8000},
            ),
            patch("prodock.dock.vina_gpu.verify_capability_receipt", return_value={"memory_envelope": envelope}),
            patch("prodock.dock.common_binary.BaseBinaryEngine.run") as run,
        ):
            with self.assertRaisesRegex(ValueError, "explicit n_poses"):
                engine.run()
            for key, value in (
                ("receptor_sha256", "wrong"),
                ("max_ligand_torsions", -1),
                ("max_n_poses", 1),
                ("peak_vram_mib", -1),
            ):
                previous = envelope[key]
                envelope[key] = value
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "outside the measured"):
                    engine.run(n_poses=20)
                envelope[key] = previous
            run.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "output is incomplete"):
                engine.run(n_poses=20)


if __name__ == "__main__":
    unittest.main()
