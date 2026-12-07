from pathlib import Path
import tempfile
import unittest
import hashlib
from prodock.preprocess.compatibility import check_macrocycle_encoding, UnsupportedPDBQTFeature


class CompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.exe = self.root / "engine"
        self.exe.write_bytes(b"known test build")
        self.policy = {
            "executable_sha256": hashlib.sha256(self.exe.read_bytes()).hexdigest(),
            "macrocycle_glue_supported": False,
            "evidence": "Explicit fixture capability policy",
        }

    def tearDown(self):
        self.tmp.cleanup()

    def ligand(self, text):
        p = self.root / "ligand.pdbqt"
        p.write_text(text)
        return p

    def test_rejects_glue_encoding_without_changing_input(self):
        p = self.ligand(
            "ATOM      1  C   LIG A   1      0.000   0.000   0.000  0.00  0.00     0.000 CG0\nATOM      2  G   LIG"
            " A   1      0.000   0.000   0.000  0.00  0.00     0.000 G0\n"
        )
        before = p.read_bytes()
        with self.assertRaises(UnsupportedPDBQTFeature):
            check_macrocycle_encoding(p, self.exe, self.policy)
        self.assertEqual(p.read_bytes(), before)

    def test_standard_carbon_is_not_macrocycle_glue(self):
        p = self.ligand("ATOM      1  CG0 LIG A   1      0.000   0.000   0.000  0.00  0.00     0.000 C\n")
        self.assertFalse(check_macrocycle_encoding(p, self.exe, self.policy)["present"])

    def test_changed_engine_fails_policy_identity(self):
        self.exe.write_bytes(b"different build")
        p = self.ligand("ATOM      1 C\n")
        with self.assertRaisesRegex(ValueError, "identity"):
            check_macrocycle_encoding(p, self.exe, self.policy)

    def test_no_implicit_policy_for_other_engines(self):
        p = self.ligand("ATOM      1 C\n")
        with self.assertRaisesRegex(ValueError, "explicit"):
            check_macrocycle_encoding(p, self.exe, {**self.policy, "macrocycle_glue_supported": True})

    def test_empty_or_missing_atoms_are_not_success(self):
        with self.assertRaisesRegex(ValueError, "No atom"):
            check_macrocycle_encoding(self.ligand("REMARK no atoms\n"), self.exe, self.policy)


if __name__ == "__main__":
    unittest.main()
