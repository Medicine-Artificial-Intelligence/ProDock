from pathlib import Path
from contextlib import nullcontext
from unittest.mock import patch
import tempfile
import unittest
from rdkit import Chem
from prodock.dock.sdf_transport import normalize_sulfoxide_molecule, prepare_sdf_transport
from prodock.dock.gnina import GninaEngine


def fixture(smiles):
    m = Chem.MolFromSmiles(smiles)
    c = Chem.Conformer(m.GetNumAtoms())
    c.Set3D(True)
    for i in range(m.GetNumAtoms()):
        c.SetAtomPosition(i, (float(i), float(i % 2), float(i % 3)))
    m.AddConformer(c)
    m.SetProp("original_property", "retained")
    return m


class Tests(unittest.TestCase):
    def test_resonance_indices_coordinates_stereo_and_isotopes(self):
        m = fixture("C[34S@+]([18O-])CC")
        n, changes = normalize_sulfoxide_molecule(m)
        self.assertEqual(len(changes), 1)
        self.assertEqual(Chem.GetFormalCharge(m), Chem.GetFormalCharge(n))
        self.assertTrue((m.GetConformer().GetPositions() == n.GetConformer().GetPositions()).all())
        self.assertEqual(
            [(a.GetIsotope(), a.GetChiralTag()) for a in m.GetAtoms()],
            [(a.GetIsotope(), a.GetChiralTag()) for a in n.GetAtoms()],
        )
        self.assertEqual(n.GetProp("original_property"), "retained")
        self.assertNotEqual(Chem.MolToSmiles(m), Chem.MolToSmiles(n))

    def test_noneligible_sulfur_and_already_neutral_unchanged(self):
        for s in ["CS(=O)C", "C[S+](C)C", "[O-][S+](C)O", "CS(=O)(=O)C", "CCO"]:
            m = fixture(s)
            n, changes = normalize_sulfoxide_molecule(m)
            self.assertFalse(changes)
            self.assertEqual(Chem.MolToSmiles(m), Chem.MolToSmiles(n))

    def test_sdf_custody(self):
        with tempfile.TemporaryDirectory() as work:
            src = Path(work) / "input.sdf"
            out = Path(work) / "transport.sdf"
            with Chem.SDWriter(str(src)) as w:
                w.write(fixture("C[S+]([O-])CC"))
            before = src.read_bytes()
            r = prepare_sdf_transport(src, out)
            self.assertTrue(r["changed"])
            self.assertEqual(src.read_bytes(), before)
            self.assertEqual(r["max_serialized_coordinate_difference_A"], 0)
            self.assertEqual(
                Chem.SDMolSupplier(str(out), removeHs=False)[0].GetProp("original_property"), "retained"
            )

    def test_nonstandard_sulfur_or_oxygen_hydrogens_are_not_normalized(self):
        for element in (16, 8):
            m = fixture("C[S+]([O-])CC")
            atom = next(a for a in m.GetAtoms() if a.GetAtomicNum() == element)
            atom.SetNumExplicitHs(1)
            m.UpdatePropertyCache(strict=False)
            n, changes = normalize_sulfoxide_molecule(m)
            self.assertFalse(changes)
            self.assertEqual(
                [a.GetTotalNumHs(includeNeighbors=True) for a in m.GetAtoms()],
                [a.GetTotalNumHs(includeNeighbors=True) for a in n.GetAtoms()],
            )

    def test_failure_restores_backend_original_path(self):
        with tempfile.TemporaryDirectory() as work:
            src = Path(work) / "input.sdf"
            with Chem.SDWriter(str(src)) as w:
                w.write(fixture("C[S+]([O-])CC"))
            engine = GninaEngine().set_ligand(src).set_sdf_resonance_normalization(True)

            def fail(obj, **kwargs):
                self.assertNotEqual(obj._ligand, src)
                self.assertTrue(obj._ligand.exists())
                raise RuntimeError("native failure")

            with (
                patch("prodock.dock.gnina.backend_gpu_owner", lambda *a: nullcontext()),
                patch("prodock.dock.common_binary.BaseBinaryEngine.run", fail),
            ):
                with self.assertRaisesRegex(RuntimeError, "native failure"):
                    engine.run()
            self.assertEqual(engine._ligand, src)
            self.assertTrue(engine.metadata["sdf_transport"]["changed"])

    def test_default_and_boolean_contract(self):
        engine = GninaEngine()
        self.assertFalse(engine.sdf_resonance_normalization)
        for v in [1, "true", None]:
            with self.assertRaises(ValueError):
                engine.set_sdf_resonance_normalization(v)


if __name__ == "__main__":
    unittest.main()
