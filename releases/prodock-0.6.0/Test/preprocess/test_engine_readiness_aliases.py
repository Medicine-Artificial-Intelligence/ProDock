"""Stored-element gates for registered model presets; run within Slurm tests."""
import unittest

from prodock.preprocess.ligand.audited import engine_readiness_for_elements


class EngineReadinessAliasTests(unittest.TestCase):
    def test_gnina_presets_preserve_requested_identifier(self):
        for name in ("gnina-1.3.3", "gnina-1.3.3-fast", "gnina-1.3.3-default1.0"):
            with self.subTest(engine=name):
                actual = engine_readiness_for_elements({"C", "N", "O", "H"}, name)
                self.assertEqual(actual["engine"], name)
                self.assertIs(actual["ready"], True)
                self.assertEqual(actual["status"], "ready")

    def test_gnina_presets_keep_boron_unsupported(self):
        for name in ("gnina", "gnina-1.3.3", "gnina-1.3.3-fast", "gnina-1.3.3-default1.0"):
            with self.subTest(engine=name):
                actual = engine_readiness_for_elements({"C", "B"}, name)
                self.assertIs(actual["ready"], False)
                self.assertEqual(actual["unsupported_elements"], ["B"])

    def test_other_engines_and_empty_diagnostics_remain_unassessed(self):
        for name in ("qvina", "qvina-w", "vina-gpu", "unidock2", "gnina-unverified"):
            with self.subTest(engine=name):
                self.assertIsNone(engine_readiness_for_elements({"C"}, name)["ready"])
        self.assertIsNone(engine_readiness_for_elements(set(), "gnina-1.3.3")["ready"])


if __name__ == "__main__":
    unittest.main()
