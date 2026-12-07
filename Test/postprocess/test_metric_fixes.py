import unittest
import numpy as np
from rdkit import Chem
from prodock.postprocess.metrics.dock_power import DockEvaluator


class MetricFixTests(unittest.TestCase):
    def setUp(self):
        self.xyz = np.array([[0.1, 0.2, 0.3], [1.7, 0.4, 0.2], [2.0, 1.8, 0.5], [1.0, 2.0, 1.5]])
        self.rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])

    def test_kabsch_rigid_rotation_translation(self):
        moved = self.xyz @ self.rotation + np.array([3.1, -4.2, 7.7])
        self.assertLess(DockEvaluator("rdkit")._kabsch_rmsd(self.xyz, moved), 1e-12)

    def test_kabsch_does_not_fit_mirror(self):
        mirrored = self.xyz * np.array([-1, 1, 1])
        self.assertGreater(DockEvaluator("rdkit")._kabsch_rmsd(self.xyz, mirrored), 0.05)

    def test_explicit_mapping_direction_nonselfinverse(self):
        ref = Chem.MolFromSmiles("CCNO")
        c = Chem.Conformer(4)
        for i, x in enumerate(self.xyz):
            c.SetAtomPosition(i, x)
        ref.AddConformer(c)
        order = [2, 0, 3, 1]
        probe = Chem.RenumberAtoms(ref, order)
        mapping = [(i, order.index(i)) for i in range(4)]
        for i, x in enumerate(probe.GetConformer().GetPositions() @ self.rotation + [3, 4, 0]):
            probe.GetConformer().SetAtomPosition(i, x)
        self.assertLess(DockEvaluator("rdkit").rmsd(ref, probe, atom_map=mapping, align=True), 1e-5)

    def test_fixed_frame_translation_stays_five(self):
        ref = Chem.MolFromSmiles("CCNO")
        c = Chem.Conformer(4)
        for i, x in enumerate(self.xyz):
            c.SetAtomPosition(i, x)
        ref.AddConformer(c)
        probe = Chem.Mol(ref)
        for i, x in enumerate(self.xyz + [3, 4, 0]):
            probe.GetConformer().SetAtomPosition(i, x)
        self.assertAlmostEqual(
            DockEvaluator("rdkit").rmsd(ref, probe, atom_map=[(i, i) for i in range(4)], align=False),
            5.0,
            places=10,
        )

    def test_nonrdkit_explicit_map_fails_closed(self):
        for engine in ["openbabel", "pymol"]:
            with self.assertRaisesRegex(ValueError, "Explicit atom maps"):
                DockEvaluator(engine).rmsd("unused", "unused", atom_map=[(0, 0)])


if __name__ == "__main__":
    unittest.main()
