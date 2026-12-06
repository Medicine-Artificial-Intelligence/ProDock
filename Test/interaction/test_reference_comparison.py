import unittest
from prodock.postprocess.interaction.contact_comparison import compare_detected_contacts, validate_reference_poses
import pandas as pd


def detail(*pairs):
    out = {}
    for residue, kind in pairs:
        out.setdefault(kind, {}).setdefault(residue, []).append({'distance': 3.0})
    return out


class ReferenceComparisonTests(unittest.TestCase):
    def measure(self, a, b, **kw):
        return compare_detected_contacts(a, b, reference_status=kw.get('ref', 'complete'),
                                         candidate_status=kw.get('cand', 'complete'))

    def test_larger_candidate_preserves_shared_and_extra(self):
        r = detail(('A1', 'HBDonor'))
        c = detail(('A1', 'HBDonor'), ('B2', 'Hydrophobic'))
        x = self.measure(r, c)
        self.assertEqual(x['reference_recall'], 1)
        self.assertEqual(x['jaccard'], .5)
        self.assertEqual(x['additional_candidate'], [{'residue': 'B2', 'interaction': 'Hydrophobic'}])
        self.assertEqual(x['absent_reference'], [])

    def test_same_residue_different_type_is_not_shared(self):
        x = self.measure(detail(('A1', 'HBDonor')), detail(('A1', 'Hydrophobic')))
        self.assertEqual(x['shared'], [])
        self.assertEqual(len(x['absent_reference']), 1)
        self.assertEqual(len(x['additional_candidate']), 1)

    def test_failure_is_unknown_and_measured_empty_is_absence(self):
        ref = detail(('A1', 'HBDonor'))
        self.assertIsNone(self.measure(ref, None, cand='failed')['absent_reference'])
        self.assertEqual(len(self.measure(ref, {}, cand='empty')['absent_reference']), 1)
        self.assertIsNone(self.measure(None, ref, ref='failed')['additional_candidate'])

    def test_empty_and_duplicate_semantics(self):
        self.assertIsNone(self.measure({}, {}, ref='empty', cand='empty')['jaccard'])
        r = detail(('A1', 'HBDonor'), ('A1', 'HBDonor'))
        self.assertEqual(self.measure(r, detail(('A1', 'HBDonor')))['jaccard'], 1)

    def test_reference_validation(self):
        with self.assertRaises(ValueError):
            validate_reference_poses(pd.DataFrame(), {'R': 'r.pdb'})
        frame = pd.DataFrame([dict(receptor_id='R', ligand_id='x', engine='e', pose_rank=1, mol=None)])
        with self.assertRaises(ValueError):
            validate_reference_poses(frame, {'R': 'r.pdb'})
        with self.assertRaises(ValueError):
            validate_reference_poses(pd.concat([frame,frame]), {'R': 'r.pdb'})
