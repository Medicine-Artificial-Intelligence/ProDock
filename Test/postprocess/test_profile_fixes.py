"""Regression tests for observed process serialization and JSON defects."""

import unittest
import json
import pickle
import numpy as np
from rdkit import Chem
from prolif.pickling import PICKLE_HANDLER
from prodock.postprocess.interaction.core import _run_from_iterable_preserving_coordinates
from prodock.postprocess.interaction.flatten import (
    _jsonable,
    build_pose_interaction_table,
    build_pose_summary_table,
)
import pandas as pd


class ProfileFixTests(unittest.TestCase):
    def test_reiterable_ligands_yield_exactly_once(self):
        from prodock.postprocess.interaction.io import iter_named_rdkit_molecules

        m = Chem.MolFromSmiles("CO")
        m.SetProp("_Name", "one")
        for values in [[m], [("one", m)], {"one": m}, iter([("one", m)])]:
            rows = list(iter_named_rdkit_molecules(values))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][0], "one")

    def test_process_transport_retains_double_coordinates_and_properties(self):
        m = Chem.MolFromSmiles("CO")
        c = Chem.Conformer(m.GetNumAtoms())
        for i in range(m.GetNumAtoms()):
            c.SetAtomPosition(i, (1.123456789012345 + i, 2.345678901234567, 3.456789012345678))
        m.AddConformer(c)
        m.SetProp("identity", "example")
        m.GetAtomWithIdx(0).SetProp("provenance", "first")
        default = Chem.GetDefaultPickleProperties()
        options = PICKLE_HANDLER.pickle_options

        class Transport:
            def run_from_iterable(self, mol):
                PICKLE_HANDLER.set()
                try:
                    return pickle.loads(pickle.dumps(mol))
                finally:
                    PICKLE_HANDLER.reset()

        out = _run_from_iterable_preserving_coordinates(Transport(), m)
        np.testing.assert_array_equal(out.GetConformer().GetPositions(), m.GetConformer().GetPositions())
        self.assertEqual(out.GetProp("identity"), "example")
        self.assertEqual(out.GetAtomWithIdx(0).GetProp("provenance"), "first")
        self.assertEqual(Chem.GetDefaultPickleProperties(), default)
        self.assertEqual(PICKLE_HANDLER.pickle_options, options)

    def test_pickle_settings_restore_on_failure(self):
        default = Chem.GetDefaultPickleProperties()
        options = PICKLE_HANDLER.pickle_options

        class Broken:
            def run_from_iterable(self):
                PICKLE_HANDLER.set()
                raise RuntimeError("deliberate worker failure")

        with self.assertRaisesRegex(RuntimeError, "deliberate"):
            _run_from_iterable_preserving_coordinates(Broken())
        self.assertEqual(Chem.GetDefaultPickleProperties(), default)
        self.assertEqual(PICKLE_HANDLER.pickle_options, options)

    def test_missing_measurements_are_strict_json_null(self):
        x = _jsonable({"x": [float("nan"), float("inf"), float("-inf"), 1.25, None]})
        self.assertEqual(json.loads(json.dumps(x, allow_nan=False)), {"x": [None, None, None, 1.25, None]})

    def test_batch_shape_does_not_change_missing_angle_serialization(self):
        base = {
            "pose_id": "pose",
            "interaction": "Hydrophobic",
            "protein_residue": "ALA1.A",
            "ligand_residue": "LIG1",
            "distance": 3.5,
            "angle": None,
            "metadata": {"distance": 3.5},
        }
        other = {**base, "pose_id": "other", "angle": 120.0}
        frames = [pd.DataFrame([base]), pd.DataFrame([base, other])]
        events = [build_pose_interaction_table(f, ["pose"]).iloc[0]["interaction_events_json"] for f in frames]
        summaries = [build_pose_summary_table(f, ["pose"]).iloc[0]["interaction_detail_json"] for f in frames]
        self.assertEqual(events[0], events[1])
        self.assertEqual(summaries[0], summaries[1])
        for text in events + summaries:
            json.loads(text, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


if __name__ == "__main__":
    unittest.main()
