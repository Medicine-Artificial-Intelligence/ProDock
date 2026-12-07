"""Independent input/output and failure controls for opt-in ligand preparation."""

import unittest
import tempfile
import math
from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from prodock.preprocess.ligand.audited import prepare_audited_ligand, load_mapped_models


class AuditedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.smiles = "C[C@H](O)C(=O)O"
        cls.prep = prepare_audited_ligand(
            cls.smiles, cls.root / "chiral", name="chiral", seed=42, max_iterations=500
        )
        cls.d = cls.root / "chiral"
        cls.text = (cls.d / "ligand.pdbqt").read_text()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def models(self, text, name="out.pdbqt"):
        p = self.root / name
        p.write_text("MODEL 1\nREMARK VINA RESULT: -5.0 0 0\n" + text + "ENDMDL\n")
        return load_mapped_models(p, self.d / "graph_reference.sdf", self.d / "atom_map.json")

    def test_exact_graph_and_settings(self):
        m = Chem.SDMolSupplier(str(self.d / "graph_reference.sdf"), removeHs=True)[0]
        self.assertEqual(Chem.MolToSmiles(m, True), Chem.MolToSmiles(Chem.MolFromSmiles(self.smiles), True))
        self.assertEqual(self.prep["max_iterations"], 500)
        self.assertEqual(self.prep["force_field"], "MMFF94")
        self.assertIn(self.prep["minimizer_return_code"], [0, 1])
        for attempt in self.prep["embedding_attempts"]:
            self.assertTrue(math.isfinite(attempt["embedding_wall_seconds"]))
            self.assertGreaterEqual(attempt["embedding_wall_seconds"], 0)
        for stage in ("parameter_check_wall_seconds", "optimization_wall_seconds"):
            self.assertTrue(math.isfinite(self.prep["embedding_attempts"][-1][stage]))
            self.assertGreaterEqual(self.prep["embedding_attempts"][-1][stage], 0)
        for stage in ("meeko_preparation", "pdbqt_serialization"):
            self.assertTrue(math.isfinite(self.prep["diagnostics"]["stage_wall_seconds"][stage]))
            self.assertGreaterEqual(self.prep["diagnostics"]["stage_wall_seconds"][stage], 0)
        self.assertTrue(self.models(self.text)[0]["valid"])

    def test_deterministic_preparation(self):
        other = prepare_audited_ligand(
            self.smiles, self.root / "repeat", name="chiral", seed=42, max_iterations=500
        )
        self.assertEqual((self.root / "repeat/ligand.pdbqt").read_bytes(), (self.d / "ligand.pdbqt").read_bytes())
        self.assertEqual(other["minimizer_return_code"], self.prep["minimizer_return_code"])

    def test_coordinate_translation_is_not_fitted(self):
        lines = []
        for line in self.text.splitlines():
            if line.startswith(("ATOM", "HETATM")):
                line = line[:30] + f"{float(line[30:38]) + 3:8.3f}" + line[38:]
            lines.append(line)
        first = self.models(self.text)[0]["mol"].GetConformer().GetPositions()
        second = self.models("\n".join(lines) + "\n")[0]["mol"].GetConformer().GetPositions()
        self.assertTrue(np.allclose(second - first, [3, 0, 0], atol=1e-12))

    def test_mirrored_specified_stereo_rejected(self):
        lines = []
        for line in self.text.splitlines():
            if line.startswith(("ATOM", "HETATM")):
                line = line[:30] + f"{-float(line[30:38]):8.3f}" + line[38:]
            lines.append(line)
        self.assertFalse(self.models("\n".join(lines) + "\n")[0]["valid"])

    def test_missing_or_duplicate_atoms_rejected(self):
        lines = self.text.splitlines()
        i = next(i for i, l in enumerate(lines) if l.startswith(("ATOM", "HETATM")))
        self.assertFalse(self.models("\n".join(lines[:i] + lines[i + 1 :]) + "\n")[0]["valid"])
        self.assertFalse(self.models("\n".join(lines + [lines[i]]) + "\n")[0]["valid"])

    def test_mutated_type_rejected(self):
        lines = self.text.splitlines()
        i = next(i for i, l in enumerate(lines) if l.startswith(("ATOM", "HETATM")))
        lines[i] = lines[i].rsplit(maxsplit=1)[0] + " UNKNOWN"
        self.assertFalse(self.models("\n".join(lines) + "\n")[0]["valid"])

    def test_unspecified_stereo_disclosed(self):
        p = prepare_audited_ligand("CC(O)C(=O)O", self.root / "unspecified", name="unknown")
        self.assertTrue(p["unassigned_input_stereo"])

    def test_ez_stereo_preserved(self):
        p = prepare_audited_ligand("F/C=C/F", self.root / "ez", name="ez")
        self.assertEqual(p["canonical_input_smiles"], "F/C=C/F")

    def test_invalid_and_multifragment_rejected(self):
        for i, s in enumerate(["this is not smiles", "CCO.[Na+]", ""]):
            with self.assertRaises(ValueError):
                prepare_audited_ligand(s, self.root / f"invalid{i}", name="bad", profile="strict")

    def test_missing_parameters_rejected(self):
        # Fe2+ is an MMFF-supported isolated ion; test an explicitly unsupported element.
        self.assertFalse(AllChem.MMFFHasAllMoleculeParams(Chem.MolFromSmiles("[U]")))
        with self.assertRaisesRegex(ValueError, "MMFF94"):
            prepare_audited_ligand("[U]", self.root / "metal", name="metal")

    def test_existing_directory_never_overwritten(self):
        before = (self.d / "preparation.json").read_bytes()
        with self.assertRaises(FileExistsError):
            prepare_audited_ligand("CCO", self.d, name="overwrite")
        self.assertEqual(before, (self.d / "preparation.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
