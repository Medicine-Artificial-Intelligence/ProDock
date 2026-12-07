from pathlib import Path
import tempfile
import unittest
from prodock.preprocess.receptor.preserved import segment_observed_chain


def atom(serial, name, resid, x, chain="A", alt=" ", occ=1.0):
    return (
        f"ATOM  {serial:5d} {name:^4s}{alt}ALA {chain}{resid:4d}   "
        f" {x:8.3f}{0.0:8.3f}{0.0:8.3f}{occ:6.2f}{20.0:6.2f}          {name[0]:>2s}"
    )


class PreservedTests(unittest.TestCase):
    def run_case(self, lines, chain=None):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "input.pdb"
            b = Path(tmp) / "out.pdb"
            a.write_text("\n".join(lines + ["END"]) + "\n")
            result = segment_observed_chain(a, b, chain=chain)
            return result, b.read_text()

    def test_long_gap_is_split(self):
        r, _ = self.run_case([atom(1, "C", 1, 0), atom(2, "N", 5, 5)])
        self.assertEqual(r["segments"], 2)
        self.assertEqual(r["breaks"][0]["C_N_distance_A"], 5)

    def test_explicit_ter_is_not_joined_even_if_close(self):
        r, _ = self.run_case([atom(1, "C", 1, 0), "TER", atom(2, "N", 2, 1.3)])
        self.assertEqual(r["segments"], 2)
        self.assertTrue(r["breaks"][0]["explicit_TER"])

    def test_unusual_numbering_with_real_bond_is_retained(self):
        r, _ = self.run_case([atom(1, "C", 1, 0), atom(2, "N", 9, 1.3)])
        self.assertEqual(r["segments"], 1)

    def test_author_chain_mapping(self):
        r, s = self.run_case([atom(1, "C", 1, 0, chain="Z"), atom(2, "N", 2, 1.3, chain="Z")], chain="Z")
        self.assertEqual(r["author_chain"], "Z")
        self.assertTrue(all(x["author_chain"] == "Z" for x in r["residue_mapping"]))
        self.assertIn("ALA A", s)

    def test_ambiguous_multichain_rejected(self):
        with self.assertRaisesRegex(ValueError, "Specify one author chain"):
            self.run_case([atom(1, "C", 1, 0), atom(2, "N", 2, 1.3, chain="B")])

    def test_whole_residue_highest_occupancy_alternate(self):
        r, s = self.run_case([atom(1, "C", 1, 0, alt="A", occ=0.3), atom(2, "C", 1, 1, alt="B", occ=0.7)])
        self.assertEqual(r["residue_mapping"][0]["selected_alternate"], "B")
        self.assertEqual(float(s.splitlines()[0][30:38]), 1)

    def test_duplicate_atoms_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "Duplicate atom"):
            self.run_case([atom(1, "C", 1, 0), atom(2, "C", 1, 1)])


if __name__ == "__main__":
    unittest.main()
