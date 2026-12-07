"""Meaningful namespace, losslessness, missingness and database-payload controls."""

import copy
import importlib.util
import os
import unittest

if os.environ.get("PRODOCK_NAMESPACE_HELPER_TEST_PATH"):
    spec = importlib.util.spec_from_file_location(
        "local_author_helper", os.environ["PRODOCK_NAMESPACE_HELPER_TEST_PATH"]
    )
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
else:
    from prodock.postprocess.interaction import author_residues as helper


class AuthorResidueTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"residue_name": "MET", "author_residue": "793", "segment_chain": "B", "author_chain": "A"},
            {"residue_name": "ALA", "author_residue": "743", "segment_chain": "A", "author_chain": "A"},
        ]
        self.mapping, self.inverse = helper.build_mapping(self.rows)
        self.maps = {"7ZYM": self.mapping, "control": {"MET793.B": "MET793.B"}}
        self.receptors = {"pose": "7ZYM", "control_pose": "control", "missing": "7ZYM", "empty": "7ZYM"}
        self.event = {
            "protein_residue": "MET793.B",
            "interaction": "HBDonor",
            "distance": 2.7,
            "angle": 151.2,
            "occurrence_index": 0,
            "protein_parent_indices": [31, 32],
            "metadata": {"geometry": {"witness": [1.0, 2.0, 3.0]}},
        }

    def test_receptor_specific_mapping(self):
        output = helper.map_events_by_pose(
            {"pose": [self.event], "control_pose": [self.event]}, self.receptors, self.maps
        )
        self.assertEqual(output["pose"][0]["protein_residue"], "MET793.A")
        self.assertEqual(output["control_pose"][0]["protein_residue"], "MET793.B")

    def test_all_event_payloads_and_multiplicity_restore(self):
        original = {"pose": [self.event, copy.deepcopy(self.event)]}
        saved = copy.deepcopy(original)
        output = helper.map_events_by_pose(original, self.receptors, self.maps)
        restored = helper.map_events_by_pose(output, self.receptors, {"7ZYM": self.inverse})
        self.assertEqual(restored, original)
        self.assertEqual(original, saved)
        output["pose"][0]["metadata"]["geometry"]["witness"][0] = 99
        self.assertEqual(original, saved)

    def test_missing_empty_and_omitted_not_conflated(self):
        original = {"missing": None, "empty": []}
        self.assertEqual(helper.map_events_by_pose(original, self.receptors, self.maps), original)
        self.assertNotIn("pose", helper.map_events_by_pose(original, self.receptors, self.maps))

    def test_detail_keys_entries_and_inverse(self):
        original = {"pose": {"HBDonor": {"MET793.B": [self.event]}}, "missing": None}
        output = helper.map_details_by_pose(original, self.receptors, self.maps)
        self.assertIn("MET793.A", output["pose"]["HBDonor"])
        self.assertEqual(output["pose"]["HBDonor"]["MET793.A"][0]["protein_residue"], "MET793.A")
        self.assertEqual(helper.map_details_by_pose(output, self.receptors, {"7ZYM": self.inverse}), original)

    def test_empty_detail_payload_preserved(self):
        self.assertEqual(helper.map_details_by_pose({"empty": {}}, self.receptors, self.maps), {"empty": {}})

    def test_detail_key_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            helper.map_details_by_pose(
                {"pose": {"HBDonor": {"ALA743.A": [self.event]}}}, self.receptors, self.maps
            )

    def test_unknown_residue_rejected(self):
        event = dict(self.event, protein_residue="MET793.C")
        with self.assertRaises(ValueError):
            helper.map_events_by_pose({"pose": [event]}, self.receptors, self.maps)

    def test_missing_receptor_provenance_rejected(self):
        with self.assertRaises(ValueError):
            helper.map_events_by_pose({"pose": [self.event]}, {}, self.maps)
        with self.assertRaises(ValueError):
            helper.map_events_by_pose({"pose": [self.event]}, self.receptors, {})

    def test_many_to_one_mapping_rejected(self):
        maps = {"7ZYM": {"MET793.B": "MET793.A", "MET793.C": "MET793.A"}}
        with self.assertRaises(ValueError):
            helper.map_events_by_pose({"pose": [self.event]}, self.receptors, maps)

    def test_duplicate_preparation_identity_rejected(self):
        with self.assertRaises(ValueError):
            helper.build_mapping(self.rows + [self.rows[0]])

    def test_signed_and_inserted_author_identifiers_preserved(self):
        rows = [dict(self.rows[0], author_residue="-3"), dict(self.rows[1], author_residue="743C")]
        mapping, inverse = helper.build_mapping(rows)
        self.assertEqual(mapping["MET-3.B"], "MET-3.A")
        self.assertEqual(mapping["ALA743C.A"], "ALA743C.A")
        self.assertEqual(inverse["MET-3.A"], "MET-3.B")


if __name__ == "__main__":
    unittest.main()
