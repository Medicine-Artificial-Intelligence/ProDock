import unittest
from prodock.postprocess.interaction.contact_coverage import summarize_contact_coverage as measure


class ContactCoverageTests(unittest.TestCase):
    def test_larger_ligand_extra_contacts_are_retained_without_coverage_penalty(self):
        small = measure(["hinge"], ["hinge"], ["hinge", "back"], ["hinge", "back", "front"])
        larger = measure(["hinge"], ["hinge", "front"], ["hinge", "back"], ["hinge", "back", "front"])
        self.assertEqual(small["pocket_coverage"], larger["pocket_coverage"])
        self.assertEqual(larger["candidate_contacts_outside_pocket"], ["front"])
        self.assertEqual(larger["reference_contact_recall"], 1.0)

    def test_extra_in_pocket_contact_shows_similarity_coverage_tradeoff(self):
        small = measure(["hinge"], ["hinge"], ["hinge", "back"], ["hinge", "back"])
        larger = measure(["hinge"], ["hinge", "back"], ["hinge", "back"], ["hinge", "back"])
        self.assertEqual(small["assessable_reference_jaccard"], 1.0)
        self.assertEqual(larger["assessable_reference_jaccard"], 0.5)
        self.assertEqual(larger["reference_contact_recall"], 1.0)
        self.assertEqual(larger["pocket_coverage"], 1.0)

    def test_missing_residue_does_not_silently_shrink_denominator(self):
        x = measure(["hinge", "back"], ["hinge"], ["hinge", "back"], ["hinge"])
        self.assertIsNone(x["pocket_coverage"])
        self.assertIsNone(x["reference_contact_recall"])
        self.assertEqual(x["pocket_coverage_bounds"], [0.5, 1.0])
        self.assertEqual(x["assessable_pocket_coverage"], 1.0)
        self.assertEqual(x["unavailable_pocket_residues"], ["back"])

    def test_missing_profile_differs_from_measured_zero(self):
        unavailable = measure(["hinge"], None, ["hinge"], ["hinge"])
        zero = measure(["hinge"], [], ["hinge"], ["hinge"])
        self.assertEqual(unavailable["state"], "profiling_unavailable")
        self.assertIsNone(unavailable["pocket_coverage"])
        self.assertEqual(zero["pocket_coverage"], 0.0)
        self.assertEqual(zero["assessable_reference_jaccard"], 0.0)

    def test_unmapped_candidate_contact_fails_instead_of_disappearing(self):
        with self.assertRaisesRegex(ValueError, "unmapped"):
            measure(["hinge"], ["other"], ["hinge"], ["hinge"])

    def test_reference_filtering_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "restricted"):
            measure(["other"], ["hinge"], ["hinge"], ["hinge", "other"])

    def test_duplicates_do_not_inflate_contact_counts(self):
        a = measure(["hinge", "hinge"], ["hinge", "hinge"], ["hinge", "back"], ["hinge", "back"])
        self.assertEqual(a["pocket_coverage"], 0.5)
        self.assertEqual(a["assessable_reference_jaccard"], 1.0)

    def test_undefined_empty_similarity_and_unavailable_pocket(self):
        a = measure([], [], ["hinge"], [])
        self.assertIsNone(a["assessable_reference_jaccard"])
        self.assertIsNone(a["assessable_pocket_coverage"])
        self.assertEqual(a["pocket_coverage_bounds"], [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
