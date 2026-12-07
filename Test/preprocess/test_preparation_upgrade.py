"""Slurm-only chemistry regression controls for the preparation upgrade."""

import unittest
import copy
import math
from rdkit import Chem
from prodock.preprocess.ligand.policy import select_parent


def diagnostics_without_elapsed_times(diagnostics):
    """Keep exact scientific diagnostics and timing-field presence, not elapsed values."""
    result = copy.deepcopy(diagnostics)

    def checked_duration(value):
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise AssertionError("Preparation duration must be finite and nonnegative")
        return None

    for attempt in result["embedding_attempts"]:
        attempt["embedding_wall_seconds"] = checked_duration(attempt["embedding_wall_seconds"])
        for field in ("parameter_check_wall_seconds", "optimization_wall_seconds"):
            # Failed earlier embedding attempts legitimately have no later stages.
            if field in attempt:
                attempt[field] = checked_duration(attempt[field])
    # Retain every stage key so missing/additional instrumentation is not masked.
    result["stage_wall_seconds"] = {
        key: checked_duration(value) for key, value in result["stage_wall_seconds"].items()
    }
    return result


class ParentRuleTests(unittest.TestCase):
    def test_exact_new_companions(self):
        for fragment in ("N", "O=[N+]([O-])O", r"O=C([O-])/C=C\C(=O)[O-]"):
            with self.subTest(fragment=fragment):
                parent, info = select_parent(Chem.MolFromSmiles("CCNC." + fragment))
                self.assertEqual(Chem.MolToSmiles(parent), "CCNC")
                self.assertEqual(len(info["removed_fragments"]), 1)

    def test_trans_dianion_and_substructure_are_not_removed(self):
        for fragment in ("O=C([O-])/C=C/C(=O)[O-]", "CCCN"):
            with self.assertRaises(ValueError):
                select_parent(Chem.MolFromSmiles("CCNC." + fragment))

    def test_override_requires_exact_identity_and_reason(self):
        molecule = Chem.MolFromSmiles("CCNC.c1ccccc1")
        for options in ({"parent_override": "CCNC"}, {"parent_override": "CCC", "override_reason": "reference"}):
            with self.assertRaises(ValueError):
                select_parent(molecule, **options)
        parent, info = select_parent(
            molecule, parent_override="CCNC", override_reason="experimentally assigned ligand"
        )
        self.assertEqual(Chem.MolToSmiles(parent), "CCNC")
        self.assertEqual(info["parent_override"]["reason"], "experimentally assigned ligand")
        self.assertEqual(info["removed_fragments"][0]["reason"], "explicit_parent_override")


class PreparedResultTests(unittest.TestCase):
    def test_inmemory_and_file_api_match(self):
        import tempfile
        from pathlib import Path
        from prodock.preprocess.ligand.audited import prepare_ligand_result, prepare_audited_ligand

        result = prepare_ligand_result("C[C@H](O)CO", name="same")
        with tempfile.TemporaryDirectory() as tmp:
            manifest = prepare_audited_ligand("C[C@H](O)CO", Path(tmp) / "audit", name="same")
            self.assertEqual(result.pdbqt, Path(manifest["paths"]["ligand.pdbqt"]).read_text())
            self.assertEqual(
                diagnostics_without_elapsed_times(result.metadata["diagnostics"]),
                diagnostics_without_elapsed_times(manifest["diagnostics"]),
            )

    def test_boron_never_silently_carbon(self):
        from prodock.preprocess.ligand.audited import prepare_ligand_result, PreparationError

        try:
            result = prepare_ligand_result("B(O)O", name="boron")
        except PreparationError as error:
            self.assertFalse(error.diagnostics["engine_readiness"]["ready"])
        else:
            self.assertFalse(result.metadata["engine_readiness"]["ready"])
            for serial, index in result.atom_map["serial_to_heavy_index"].items():
                if result.reference.GetAtomWithIdx(index).GetSymbol() == "B":
                    self.assertEqual(result.atom_map["serial_to_atom_type"][serial], "B")

    def test_failure_diagnostics_retained(self):
        from unittest.mock import patch
        from rdkit.Chem import AllChem
        from prodock.preprocess.ligand.audited import prepare_ligand_result, PreparationError

        with patch.object(AllChem, "EmbedMolecule", return_value=-1):
            with self.assertRaises(PreparationError) as caught:
                prepare_ligand_result("CCO", name="failure")
        attempts = caught.exception.diagnostics["embedding_attempts"]
        self.assertEqual([attempt["seed"] for attempt in attempts], [42, 43, 44])
        self.assertTrue(all("failure_causes" in attempt for attempt in attempts))
        self.assertTrue(all(attempt["embedding_wall_seconds"] >= 0 for attempt in attempts))

    def test_serial_parallel_equivalence_generator_names_and_failures(self):
        import tempfile
        from pathlib import Path
        from prodock.preprocess.ligand import LigandPrep

        smiles = ["CCO", "not a molecule", "[2H]C([2H])([2H])CO", "C[C@H](O)CO", "F/C=C/F"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with LigandPrep(root / "serial") as serial, LigandPrep(root / "parallel") as parallel:
                serial.from_smiles_list((s for s in smiles), names=("same" for _ in smiles)).process_all()
                parallel.set_preparation_workers(2, max_pending=2).from_smiles_list(
                    (s for s in smiles), names=("same" for _ in smiles)
                ).process_all()
                self.assertEqual([r["status"] for r in serial.records], [r["status"] for r in parallel.records])
                self.assertEqual(
                    [r["out_path"].name if r["out_path"] else None for r in serial.records],
                    ["same.pdbqt", None, "same_1.pdbqt", "same_2.pdbqt", "same_3.pdbqt"],
                )
                self.assertEqual(
                    [r["out_path"].name if r["out_path"] else None for r in parallel.records],
                    ["same.pdbqt", None, "same_2.pdbqt", "same_3.pdbqt", "same_4.pdbqt"],
                )
                for first, second in zip(serial.records, parallel.records):
                    self.assertEqual(first["index"], second["index"])
                    self.assertEqual(first["molblock"], second["molblock"])
                    if first["status"] == "ok":
                        self.assertEqual(first["lineage"]["source_id"], second["lineage"]["source_id"])
                        self.assertEqual(first["out_path"].read_bytes(), second["out_path"].read_bytes())
                        self.assertEqual(
                            diagnostics_without_elapsed_times(first["preparation"]["diagnostics"]),
                            diagnostics_without_elapsed_times(second["preparation"]["diagnostics"]),
                        )

    def test_public_default_parses_once_without_sdf_readback(self):
        from unittest.mock import patch
        from prodock.preprocess.ligand import LigandPrep
        from prodock.preprocess.ligand.policy import known_fragments

        known_fragments()
        real = Chem.MolFromSmiles
        calls = []

        def parse(*args, **kwargs):
            calls.append(args[0])
            return real(*args, **kwargs)

        with (
            patch.object(Chem, "MolFromSmiles", side_effect=parse),
            patch.object(Chem, "SDMolSupplier", side_effect=AssertionError("SDF round trip")),
        ):
            result = LigandPrep(None).from_smiles_list(["CCO"]).process_all()
        self.assertEqual(result.records[0]["status"], "ok", result.records[0]["error"])
        # Meeko may parse its own reference definitions; the ligand is parsed once.
        self.assertEqual(calls.count("CCO"), 1)

    def test_state_recipe_cache_separates_engine_and_seed(self):
        import tempfile
        from prodock.preprocess.ligand.reuse import prepare_cached_result

        with tempfile.TemporaryDirectory() as tmp:
            first, a = prepare_cached_result("CCO", cache_dir=tmp, name="same")
            second, b = prepare_cached_result("CCO", cache_dir=tmp, name="same")
            third, c = prepare_cached_result("CCO", cache_dir=tmp, name="same", seed=7)
            self.assertFalse(a["reuse"]["hit"])
            self.assertTrue(b["reuse"]["hit"])
            self.assertNotEqual(a["reuse"]["key"], c["reuse"]["key"])
            self.assertEqual(first.pdbqt, second.pdbqt)


class StateGenerationTests(unittest.TestCase):
    def test_processed_state_recipe_cannot_silently_change(self):
        from prodock.preprocess.ligand import LigandPrep

        proc = LigandPrep(None).from_smiles_list(["CCN"])
        # Exercise the state-machine boundary without relying on a particular
        # backend's protonation result.
        proc.records[0]["state_generation"] = {"policy": "input"}
        with self.assertRaisesRegex(ValueError, "Reload original inputs"):
            proc.set_state_policy("dimorphite", ph=7)
        self.assertIsNone(proc._state_options)
        proc.from_smiles_list(["CCN"]).set_state_policy("dimorphite", ph=7)
        proc.records[0]["state_generation"] = {"policy": "dimorphite"}
        proc.set_state_policy("dimorphite", ph=7)  # Identical recipe is allowed.
        with self.assertRaisesRegex(ValueError, "Reload original inputs"):
            proc.set_state_policy("input")
        with self.assertRaisesRegex(ValueError, "Reload original inputs"):
            proc.set_fragment_policy("strict")
        with self.assertRaisesRegex(ValueError, "Reload original inputs"):
            proc.set_parent_override("CCN", reason="explicit choice")

    def test_input_policy_and_lineage(self):
        from prodock.preprocess.ligand.states import generate_states

        original = "C[C@H](O)C(=O)[O-].[Na+]"
        parent = Chem.MolFromSmiles("C[C@H](O)C(=O)[O-]")
        rows, report = generate_states(parent, original, original_id="record-1")
        self.assertEqual(len(rows), 1)
        self.assertEqual(Chem.MolToSmiles(rows[0]["molecule"]), Chem.MolToSmiles(parent))
        self.assertEqual(rows[0]["lineage"]["original_id"], "record-1")
        self.assertEqual(rows[0]["lineage"]["conformer_id"], "conf0000")
        self.assertEqual(report["policy"], "input")
        from prodock.preprocess.ligand.states import lineage_for

        self.assertNotEqual(
            lineage_for("CCO", "CCO", "CCO", original_id="duplicate", original_index=0)["source_id"],
            lineage_for("CCO", "CCO", "CCO", original_id="duplicate", original_index=1)["source_id"],
        )

    def test_explicit_ph_and_bounds_required(self):
        from prodock.preprocess.ligand.states import StateOptions

        for options in (
            {"policy": "dimorphite"},
            {"max_states": 5},
            {"max_states": True},
            {"policy": "dimorphite", "ph_min": 8, "ph_max": 6},
        ):
            with self.assertRaises(ValueError):
                StateOptions(**options)

    def test_deterministic_deduplication_truncation_and_ledger(self):
        from unittest.mock import patch
        from prodock.preprocess.ligand.states import generate_states, StateOptions

        candidates = ["NCCN", "[NH3+]CC[NH3+]", "NCC[NH3+]", "NCCN"]
        options = StateOptions("dimorphite", 6, 8, 2)
        with patch("prodock.preprocess.ligand.states._protonate", return_value=(candidates, {"version": "2.1.0"})):
            rows, report = generate_states(Chem.MolFromSmiles("NCCN"), "NCCN", options=options)
        with patch(
            "prodock.preprocess.ligand.states._protonate", return_value=(candidates[::-1], {"version": "2.1.0"})
        ):
            repeated, _ = generate_states(Chem.MolFromSmiles("NCCN"), "NCCN", options=options)
        self.assertEqual([r["lineage"] for r in rows], [r["lineage"] for r in repeated])
        self.assertEqual(len(rows), 2)
        self.assertTrue(report["truncated"])
        self.assertEqual(report["unique_candidate_count"], 3)
        self.assertEqual(len(report["discarded_states"]), 1)

    def test_backend_cannot_change_stereo_or_isotope(self):
        from unittest.mock import patch
        from prodock.preprocess.ligand.states import generate_states, StateOptions

        for original, changed in [("C[C@H](N)CO", "C[C@@H](N)CO"), ("[13CH3]CN", "CCN"), ("F/C=C/F", r"F/C=C\F")]:
            with patch(
                "prodock.preprocess.ligand.states._protonate", return_value=([changed], {"version": "2.1.0"})
            ):
                with self.assertRaisesRegex(ValueError, "connectivity, isotope or specified stereo"):
                    generate_states(
                        Chem.MolFromSmiles(original), original, options=StateOptions("dimorphite", 7, 7)
                    )

    def test_public_expansion_and_cache_recipe(self):
        import tempfile
        from unittest.mock import patch
        from prodock.preprocess.ligand import LigandPrep

        values = (["CC(=O)O", "CC(=O)[O-]"], {"version": "2.1.0"})
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("prodock.preprocess.ligand.states._protonate", return_value=values),
        ):
            proc = LigandPrep(None, reuse_cache_dir=tmp).set_state_policy("dimorphite", ph=7)
            proc.from_smiles_list(["CC(=O)O.[Na+]"], names=["acid"]).process_all()
            self.assertEqual(len(proc.records), 2)
            self.assertEqual([r["status"] for r in proc.records], ["ok", "ok"])
            self.assertEqual([r["lineage"]["original_id"] for r in proc.records], ["acid", "acid"])
            self.assertEqual(len({r["preparation"]["reuse"]["key"] for r in proc.records}), 2)
            self.assertTrue(all(r["preparation"]["tautomer_or_protomer_enumeration"] for r in proc.records))
            self.assertTrue(all("_state_parent" not in r for r in proc.records))

    def test_optional_dimorphite_21_smoke(self):
        from importlib import metadata
        from prodock.preprocess.ligand.states import generate_states, StateOptions

        try:
            installed = metadata.version("dimorphite-dl")
        except metadata.PackageNotFoundError:
            self.skipTest("Optional Dimorphite-DL 2.1 not installed")
        if installed.split(".")[:2] != ["2", "1"]:
            self.skipTest("Optional Dimorphite-DL 2.1 not installed")
        states, report = generate_states(
            Chem.MolFromSmiles("CC(=O)O"), "CC(=O)O", options=StateOptions("dimorphite", 7, 7)
        )
        self.assertTrue(any(row["lineage"]["state_smiles"] == "CC(=O)[O-]" for row in states))
        self.assertEqual(report["backend"]["version"], installed)


class EngineSelectionTests(unittest.TestCase):
    def test_selection_retains_unsupported_and_failed_ledger(self):
        from pathlib import Path
        from prodock.preprocess.ligand import LigandPrep

        proc = LigandPrep(None)

        def record(index, elements, status="ok"):
            return {
                "index": index,
                "name": str(index),
                "status": status,
                "out_path": Path(str(index) + ".pdbqt"),
                "preparation": {"diagnostics": {"parameter_coverage": {"elements": elements}}},
            }

        proc._records = [record(0, ["C", "O"]), record(1, ["B", "O"]), record(2, ["C"], "failed"), record(3, [])]
        selected = proc.select_engine_inputs("vina")
        self.assertEqual(selected["paths"], [Path("0.pdbqt")])
        self.assertEqual(
            [r["status"] for r in selected["records"]], ["ready", "unsupported", "failed", "unassessed"]
        )
        self.assertEqual(selected["requested"], 4)
        self.assertEqual(len(proc.output_paths), 4)


class AtomicPublicationTests(unittest.TestCase):
    def test_directory_created_during_preparation_is_not_overwritten(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from prodock.reuse import publish_directory
        from prodock.preprocess.ligand.audited import prepare_ligand_result, write_prepared_ligand

        prepared = prepare_ligand_result("CCO", name="race")
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "result"

            def race(source, target):
                target.mkdir()
                return publish_directory(source, target)

            with patch("prodock.reuse.publish_directory", side_effect=race):
                with self.assertRaises(FileExistsError):
                    write_prepared_ligand(prepared, destination)
            self.assertTrue(destination.is_dir())
            self.assertEqual(list(destination.iterdir()), [])

    def test_dangling_symlink_is_not_replaced(self):
        import tempfile
        from pathlib import Path
        from prodock.preprocess.ligand.audited import prepare_audited_ligand

        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "result"
            destination.symlink_to(Path(tmp) / "missing", target_is_directory=True)
            with self.assertRaises(FileExistsError):
                prepare_audited_ligand("CCO", destination, name="symlink")
            self.assertTrue(destination.is_symlink())
