"""Chemical identity, failure recovery and regression controls (synthetic inputs)."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from rdkit import Chem
from rdkit.Chem import AllChem
from prodock.preprocess.ligand.policy import select_parent
from prodock.preprocess.ligand.audited import prepare_audited_ligand, load_mapped_models


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_parent_charge_stereo_and_companions(self):
        parent, info = select_parent(Chem.MolFromSmiles("C[NH2+][C@@H](C)O.[Cl-].O"))
        self.assertEqual(Chem.MolToSmiles(parent), "C[NH2+][C@@H](C)O")
        self.assertEqual({r["smiles"] for r in info["removed_fragments"]}, {"O", "[Cl-]"})
        self.assertEqual(Chem.GetFormalCharge(parent), 1)

    def test_ambiguous_organic_mixture_rejected(self):
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            select_parent(Chem.MolFromSmiles("c1ccccc1.CCNC"))

    def test_transition_metal_not_discarded(self):
        with self.assertRaisesRegex(ValueError, "Unknown companion"):
            select_parent(Chem.MolFromSmiles("c1ccncc1.[Cu+2]"))

    def test_salt_only_not_mistaken_for_ligand(self):
        with self.assertRaises(ValueError):
            select_parent(Chem.MolFromSmiles("[Na+].[Cl-]"))

    def test_small_organic_parent_retained(self):
        parent, info = select_parent(Chem.MolFromSmiles("CC(=O)[O-].[Na+]"))
        self.assertEqual(Chem.MolToSmiles(parent), "CC(=O)[O-]")
        self.assertEqual(len(info["removed_fragments"]), 1)

    def test_duplicate_stoichiometry_recorded(self):
        parent, info = select_parent(Chem.MolFromSmiles("CCNC.CCNC.O=S(=O)(O)O"))
        self.assertEqual(Chem.MolToSmiles(parent), "CCNC")
        self.assertEqual(len(info["removed_fragments"]), 2)

    def test_complete_salt_preparation(self):
        result = prepare_audited_ligand("C[C@H](O)C(=O)[O-].[Na+]", self.root / "salt", name="salt")
        self.assertEqual(result["canonical_input_smiles"], "C[C@H](O)C(=O)[O-]")
        self.assertEqual(result["fragment_selection"]["removed_fragments"][0]["smiles"], "[Na+]")

    def test_strict_reproduction_still_rejects_salts(self):
        with self.assertRaisesRegex(ValueError, "Multifragment"):
            prepare_audited_ligand("CCO.[Na+]", self.root / "strict", name="strict", profile="strict")

    def test_isotope_mapping_roundtrip(self):
        result = prepare_audited_ligand("[2H]C([2H])([2H])CO", self.root / "isotope", name="isotope")
        d = self.root / "isotope"
        self.assertTrue(result["isotopic_hydrogens_preserved"])
        self.assertEqual(result["heavy_atoms"], 3)
        text = (d / "ligand.pdbqt").read_text()
        # Docking output is separate from the immutable published input bundle.
        out = self.root / "isotope-pose.pdbqt"
        out.write_text("MODEL 1\nREMARK VINA RESULT: -1 0 0\n" + text + "ENDMDL\n")
        poses = load_mapped_models(out, d / "graph_reference.sdf", d / "atom_map.json")
        self.assertTrue(poses[0]["valid"], poses[0].get("error"))
        self.assertEqual(sum(a.GetIsotope() == 2 for a in poses[0]["mol"].GetAtoms()), 3)

    def test_embedding_failure_recovers_and_is_recorded(self):
        real = AllChem.EmbedMolecule
        calls = []

        def embed(mol, params):
            calls.append((params.randomSeed, params.useRandomCoords))
            return -1 if len(calls) == 1 else real(mol, params)

        with patch.object(AllChem, "EmbedMolecule", side_effect=embed):
            result = prepare_audited_ligand("CCO", self.root / "retry", name="retry")
        self.assertEqual(calls, [(42, False), (43, True)])
        self.assertEqual(result["embedding_attempts"][0]["embedding_return_code"], -1)

    def test_fully_parameterized_uff_fallback_recorded(self):
        with patch.object(AllChem, "MMFFHasAllMoleculeParams", return_value=False):
            result = prepare_audited_ligand("CCO", self.root / "uff", name="uff")
        self.assertEqual(result["force_field"], "UFF")

    def test_unparameterized_fallback_rejected(self):
        with (
            patch.object(AllChem, "MMFFHasAllMoleculeParams", return_value=False),
            patch.object(AllChem, "UFFHasAllMoleculeParams", return_value=False),
        ):
            with self.assertRaisesRegex(ValueError, "fully parameterized"):
                prepare_audited_ligand("CCO", self.root / "unsupported", name="unsupported")
        self.assertFalse((self.root / "unsupported").exists())

    def test_invalid_seed_rejected_before_output(self):
        for seed in (-1, True, 2147483647):
            with self.assertRaises(ValueError):
                prepare_audited_ligand("CCO", self.root / "bad", name="bad", seed=seed)

    def test_standard_input_strict_robust_coordinates_agree(self):
        a = prepare_audited_ligand("c1ccccc1CCO", self.root / "a", name="same", profile="strict")
        b = prepare_audited_ligand("c1ccccc1CCO", self.root / "b", name="same")
        self.assertEqual(
            Path(a["paths"]["ligand.pdbqt"]).read_bytes(), Path(b["paths"]["ligand.pdbqt"]).read_bytes()
        )

    def test_ligandprep_shares_parent_policy_and_exports_provenance(self):
        import csv
        from prodock.preprocess.ligand.prep import LigandPrep

        prep = LigandPrep(output_dir=None).from_smiles_list(["CCN.[Cl-]"])
        prep.process_all()
        self.assertEqual(prep.records[0]["status"], "ok", prep.records[0]["error"])
        self.assertEqual(prep.records[0]["fragment_selection"]["removed_fragments"][0]["smiles"], "[Cl-]")
        manifest = self.root / "manifest.csv"
        prep.save_manifest(manifest)
        with manifest.open() as f:
            row = next(csv.DictReader(f))
        self.assertEqual(json.loads(row["fragment_selection"])["parent_canonical_smiles"], "CCN")

    def test_embedder_retry_restores_caller_settings(self):
        from prodock.preprocess.ligand.embed import Embedder

        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        params = AllChem.ETKDGv3()
        params.randomSeed = 7
        real = AllChem.EmbedMolecule
        seen = []

        def embed(m, p):
            seen.append((p.randomSeed, p.useRandomCoords))
            return -1 if len(seen) == 1 else real(m, p)

        with patch.object(AllChem, "EmbedMolecule", side_effect=embed):
            self.assertTrue(Embedder._embed_single_conf(mol, params, 7))
        self.assertEqual(seen, [(7, False), (8, True)])
        self.assertEqual(params.randomSeed, 7)
        self.assertFalse(params.useRandomCoords)

    def test_public_pdbqt_path_retains_isotope_provenance(self):
        from prodock.preprocess.ligand.prep import LigandPrep

        prep = (
            LigandPrep(self.root / "public")
            .from_smiles_list(["[2H]C([2H])([2H])CO"], names=["isotope"])
            .process_all()
        )
        record = prep.records[0]
        self.assertEqual(record["status"], "ok", record["error"])
        self.assertTrue(record["preparation"]["isotopic_hydrogens_preserved"])
        self.assertEqual(
            record["out_path"].read_bytes(), Path(record["preparation"]["paths"]["ligand.pdbqt"]).read_bytes()
        )
        self.assertTrue((self.root / "public/isotope.preparation/preparation.json").exists())

    def test_public_repeated_names_keep_prior_artifacts(self):
        from prodock.preprocess.ligand.prep import LigandPrep

        prep = (
            LigandPrep(self.root / "names").from_smiles_list(["CCO", "CCN"], names=["same", "same"]).process_all()
        )
        self.assertEqual([r["status"] for r in prep.records], ["ok", "ok"])
        self.assertNotEqual(prep.records[0]["out_path"], prep.records[1]["out_path"])
        self.assertTrue((self.root / "names/same.preparation/preparation.json").exists())
        self.assertTrue((self.root / "names/same_1.preparation/preparation.json").exists())
