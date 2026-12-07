"""Preflight/transaction checks using fabricated files; no molecular computation."""

from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from prodock.dock.experimental import (
    SURFDOCK_TABLES,
    ExperimentalRequest,
    check_memory_envelope,
    plan_experimental,
    run_experimental,
)
from prodock.dock.experimental_runner import verify_python_support, verify_unchanged
from prodock.dock.runtime import file_digest


class ExperimentalTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.code = self.root / "source"
        self.code.mkdir()
        for name in ("inference.py", "inference_accelerate.py", "helper.py"):
            (self.code / name).write_text("# synthetic source\n")
        self.receptor = self.write("receptor.pdb")
        self.ligand = self.write("parent.sdf")

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, name, text="synthetic fixture; not a molecular file\n"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return str(path)

    def assets(self, engine):
        result = {
            "engine": engine,
            "source_commit": "a" * 40,
            "source_directory": str(self.code),
            "source_files": {p.name: file_digest(p) for p in self.code.glob("*.py")},
            "python": sys.executable,
            "models": {},
        }
        for role in ("score", "confidence") if engine != "unidock2" else ():
            for suffix, name in (("checkpoint", "weights.pt"), ("config", "model_parameters.yml")):
                path = self.write(f"{role}/{name}")
                result["models"][f"{role}_{suffix}"] = {"path": path, "sha256": file_digest(path)}
        if engine == "diffdock-l":
            result["torch_home"] = str(self.root / "torch")
            for role, name in (
                ("inference_config", "inference.yml"),
                ("esm_checkpoint", "torch/hub/checkpoints/esm2_t33_650M_UR50D.pt"),
                ("esm_regression", "torch/hub/checkpoints/esm2_t33_650M_UR50D-contact-regression.pt"),
            ):
                path = self.write(name)
                result["models"][role] = {"path": path, "sha256": file_digest(path)}
        if engine == "unidock2":
            result["executable"] = self.write("unidock2", "#!/bin/sh\nexit 1\n")
            result["binary_sha256"] = file_digest(result["executable"])
        path = self.write("assets.json", json.dumps(result))
        return path, result

    def request(self, engine="diffdock-l"):
        asset_path, _ = self.assets("unidock2" if engine.startswith("unidock2") else engine)
        return ExperimentalRequest(
            engine,
            "parent/unique",
            self.receptor,
            self.ligand,
            str(self.root / "output"),
            asset_path,
            42,
            experimental=True,
        )

    def test_opt_in_and_unhonored_options_are_explicit(self):
        request = self.request()
        for changes, message in (
            ({"experimental": False}, "experimental=True"),
            ({"center": (0, 0, 0)}, "blind-docking"),
            ({"options": {"covalent_ligand": 1}}, "excluded"),
            ({"cpu": True}, "CPU"),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                plan_experimental(replace(request, **changes))

    def test_source_and_model_mutation_are_detected(self):
        request = self.request()
        plan = plan_experimental(request)
        verify_unchanged(plan)
        model = Path(plan["assets"]["models"]["score_checkpoint"]["path"])
        model.write_text("mutated")
        with self.assertRaisesRegex(RuntimeError, "model changed"):
            verify_unchanged(plan)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            plan_experimental(request)
        request = self.request()
        self.write("source/unrecorded.py")
        with self.assertRaisesRegex(ValueError, "all Python"):
            plan_experimental(request)

    def test_esm_cache_must_match_upstream_lookup(self):
        request = self.request()
        assets = json.loads(Path(request.asset_manifest).read_text())
        assets["torch_home"] = str(self.root / "wrong-cache")
        Path(request.asset_manifest).write_text(json.dumps(assets))
        with self.assertRaisesRegex(ValueError, "exact TORCH_HOME"):
            plan_experimental(request)

    def test_virtualenv_python_symlink_retains_invocation_path(self):
        request = self.request()
        interpreter = self.root / "isolated-env" / "bin" / "python"
        interpreter.parent.mkdir(parents=True)
        interpreter.symlink_to(sys.executable)
        assets = json.loads(Path(request.asset_manifest).read_text())
        assets["python"] = str(interpreter)
        Path(request.asset_manifest).write_text(json.dumps(assets))
        plan = plan_experimental(request)
        self.assertEqual(plan["assets"]["python"], str(interpreter.absolute()))
        self.assertNotEqual(plan["assets"]["python"], str(interpreter.resolve()))

    def test_unidock2_free_and_constrained_contracts_are_distinct(self):
        request = self.request("unidock2-free")
        library = self.root / "library.ud2lig"
        library.mkdir()
        manifest = library / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "magic": "ud2lig",
                    "spec_version": 1,
                    "n_ligands": 1,
                    "prep": {"template_docking": False, "covalent_ligand": False},
                }
            )
        )
        request = replace(
            request,
            receptor=self.write("receptor.dms"),
            ligand=str(library),
            ligand_reference=self.ligand,
            center=(0, 0, 0),
            size=(20, 20, 20),
        )
        self.assertTrue(plan_experimental(request)["files"]["ligand"])
        manifest.write_text(json.dumps({"magic": "ud2lig", "spec_version": 1, "n_ligands": 2}))
        with self.assertRaisesRegex(ValueError, "one-parent"):
            plan_experimental(request)
        constrained = replace(
            request,
            engine="unidock2-constrained",
            ligand=self.ligand,
            reference_sdf=self.ligand,
            atom_mapping={"0": 0},
        )
        with self.assertRaisesRegex(ValueError, "allow_engine_preparation"):
            plan_experimental(constrained)
        plan_experimental(replace(constrained, allow_engine_preparation=True))
        with self.assertRaisesRegex(ValueError, "unique target"):
            plan_experimental(replace(constrained, allow_engine_preparation=True, atom_mapping={"0": 0, "1": 0}))

    def test_surfdock_requires_pocket_provenance(self):
        request = self.request("surfdock")
        with self.assertRaisesRegex(ValueError, "pocket-definition"):
            plan_experimental(request)
        request = replace(
            request,
            pocket=self.write("pocket.pdb"),
            surface=self.write("surface.ply"),
            esm_embeddings=self.write("embeddings.pt"),
            center=(0, 0, 0),
            pocket_definition="native_ligand",
        )
        plan = plan_experimental(request)
        self.assertEqual(plan["request"]["pocket_definition"], "native_ligand")
        with self.assertRaisesRegex(ValueError, "rectangular"):
            plan_experimental(replace(request, size=(20, 20, 20)))

    def test_surfdock_runtime_requires_exact_hash_bound_isolated_tables(self):
        request = self.request("surfdock")
        request = replace(
            request,
            pocket=self.write("pocket.pdb"),
            surface=self.write("surface.ply"),
            esm_embeddings=self.write("embeddings.pt"),
            center=(0, 0, 0),
            pocket_definition="user",
        )
        manifest = Path(request.asset_manifest)
        assets = json.loads(manifest.read_text())

        def ref(name):
            path = str(Path(self.write(name)).resolve())
            return {"path": path, "sha256": file_digest(path)}

        runtime = {
            "entrypoint": ref("variant/approved.py"),
            "lookup_tables": {name: ref("tables/" + name) for name in SURFDOCK_TABLES},
        }
        assets["surfdock_runtime"] = runtime
        manifest.write_text(json.dumps(assets))
        plan = plan_experimental(request)
        self.assertEqual(plan["assets"]["surfdock_runtime"], runtime)
        verify_unchanged(plan)
        runtime["lookup_tables"][".p.npy"] = ref("other/.p.npy")
        manifest.write_text(json.dumps(assets))
        with self.assertRaisesRegex(ValueError, "one isolated directory"):
            plan_experimental(request)
        del runtime["lookup_tables"][".score.npy"]
        manifest.write_text(json.dumps(assets))
        with self.assertRaisesRegex(ValueError, "all six"):
            plan_experimental(request)
        Path(plan["assets"]["surfdock_runtime"]["entrypoint"]["path"]).write_text("changed")
        with self.assertRaisesRegex(RuntimeError, "SurfDock runtime changed"):
            verify_unchanged(plan)

    def test_memory_receipt_is_bound_to_inputs_models_settings_and_device(self):
        request = self.request()
        plan = plan_experimental(request)
        memory = {"device_uuid": "GPU-test", "budget_mib": 8000}
        with self.assertRaisesRegex(ValueError, "measured memory"):
            check_memory_envelope(plan, memory)
        evidence = self.write("memory-evidence.json")
        plan["assets"]["memory_qualification"] = {
            "signature": plan["memory_signature"],
            "device_uuid": "GPU-test",
            "peak_vram_mib": 7000,
            "evidence": {"path": evidence, "sha256": file_digest(evidence)},
        }
        check_memory_envelope(plan, memory)
        with self.assertRaisesRegex(ValueError, "20%"):
            check_memory_envelope(plan, {**memory, "budget_mib": 6000})
        self.assertNotEqual(
            plan["memory_signature"],
            plan_experimental(replace(request, options={"batch_size": 2}))["memory_signature"],
        )

    def test_python_support_requires_unchanged_exact_inventory(self):
        path = Path(self.write("overlay/module.py")).resolve()
        manifest = self.write("support.json", json.dumps({"module.py": file_digest(path)}))
        record = {"directory": str(path.parent), "manifest": {"path": manifest, "sha256": file_digest(manifest)}}
        self.assertEqual(verify_python_support(record), str(path.parent))
        (path.parent / "unreviewed.py").write_text("# unexpected new import")
        with self.assertRaisesRegex(ValueError, "inventory changed"):
            verify_python_support(record)

    def test_failed_or_mismatched_runner_never_reports_success(self):
        request = self.request()
        assets = json.loads(Path(request.asset_manifest).read_text())
        assets["memory_qualification"] = {"allocator_budget_mib": 8000}
        Path(request.asset_manifest).write_text(json.dumps(assets))

        def runner(command, **kwargs):
            (self.root / "output" / "outcome.json").write_text(
                json.dumps({"success": True, "job_id": "wrong", "poses": [{"path": "bad"}]})
            )
            return 0

        # Only the mocked runner receives this synthetic allocation.
        with (
            patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "GPU-test-experimental"}),
            patch("prodock.dock.experimental.gpu_owner"),
            patch("prodock.dock.experimental.gpu_memory_budget", return_value={"budget_mib": 8000}),
            patch("prodock.dock.experimental.check_memory_envelope"),
            patch("prodock.dock.experimental.run_captured", runner),
        ):
            result = run_experimental(request)
        self.assertFalse(result["success"])
        self.assertEqual(result["job_id"], request.job_id)
        self.assertFalse(result["scientifically_qualified"])
        self.assertIn("identity", result["error"])
        self.assertTrue((self.root / "output" / "manifest.json").is_file())


if __name__ == "__main__":
    unittest.main()
