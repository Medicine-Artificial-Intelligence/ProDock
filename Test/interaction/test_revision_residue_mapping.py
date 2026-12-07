import unittest
import itertools
from prodock.postprocess.interaction.residue_mapping import map_residues


def rows(names, prefix):
    return [{"id": prefix + str(i), "name": n} for i, n in enumerate(names.split())]


class ResidueMappingTests(unittest.TestCase):
    def test_changed_numbering_and_chain_labels_do_not_change_correspondence(self):
        names = "GLY TRP ARG ASN ASP CYS GLN GLU HIS ILE LEU LYS MET PHE PRO SER THR TYR VAL"
        a = rows(names, "rawA")
        b = rows(names, "segmentB")
        x = map_residues(a, b)
        self.assertTrue(x["eligible_mapping"])
        self.assertEqual(x["mapping"], {b[i]["id"]: a[i]["id"] for i in range(len(a))})

    def test_repeated_sequence_gap_is_not_given_arbitrary_identity(self):
        x = map_residues(rows("GLY ALA ALA ALA TRP", "a"), rows("GLY ALA ALA TRP", "b"))
        self.assertEqual(x["mapping"], {"b0": "a0", "b3": "a4"})
        self.assertEqual([r["reason"] for r in x["unmapped"]], ["ambiguous_optimal_alignment"] * 2)
        self.assertFalse(x["eligible_mapping"])

    def test_substitution_is_reported_not_mapped_as_same_chemistry(self):
        x = map_residues(rows("GLY TRP MET ARG TYR", "a"), rows("GLY TRP THR ARG TYR", "b"))
        self.assertNotIn("b2", x["mapping"])
        self.assertEqual(x["unmapped"][0]["reason"], "substitution")
        self.assertIn("a2", x["anchor_unavailable"])

    def test_opt_in_position_mapping_retains_both_mutation_identities(self):
        x = map_residues(
            rows("GLY TRP MET ARG TYR", "a"), rows("GLY TRP THR ARG TYR", "b"), allow_substitutions=True
        )
        self.assertEqual(x["mapping"]["b2"], "a2")
        self.assertEqual(
            x["substitutions"],
            [{"candidate": "b2", "candidate_name": "THR", "anchor": "a2", "anchor_name": "MET"}],
        )
        self.assertEqual(x["unambiguous_position_coverage_of_shorter"], 1.0)
        self.assertEqual(x["unambiguous_identical_coverage_of_shorter"], 0.8)

    def test_unique_deletion_keeps_surrounding_mappings(self):
        x = map_residues(rows("GLY TRP ARG ASN TYR", "a"), rows("GLY TRP ASN TYR", "b"))
        self.assertEqual(x["mapping"], {"b0": "a0", "b1": "a1", "b2": "a3", "b3": "a4"})
        self.assertEqual(x["anchor_unavailable"], ["a2"])

    def test_duplicate_residue_ids_fail(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            map_residues([{"id": "x", "name": "ALA"}] * 2, rows("ALA", "b"))

    def test_correspondences_agree_with_exhaustive_small_alignments(self):
        # Independent exhaustive enumeration checks the forward/backward
        # ambiguity calculation, including optimal paths containing gaps.
        def paths(a, b, i=0, j=0, score=0, pairs=()):
            if i == len(a) and j == len(b):
                yield score, pairs
                return
            if i < len(a) and j < len(b):
                yield from paths(a, b, i + 1, j + 1, score + (2 if a[i] == b[j] else -1), pairs + ((j, i),))
            if i < len(a):
                yield from paths(a, b, i + 1, j, score - 2, pairs)
            if j < len(b):
                yield from paths(a, b, i, j + 1, score - 2, pairs + ((j, None),))

        sequences = [x for n in range(1, 4) for x in itertools.product(["ALA", "GLY"], repeat=n)]
        for a in sequences:
            for b in sequences:
                all_paths = list(paths(a, b))
                best = max(x[0] for x in all_paths)
                optimum = [dict(pairs) for score, pairs in all_paths if score == best]
                expected = {}
                for j in range(len(b)):
                    possible = {p[j] for p in optimum}
                    if len(possible) == 1:
                        i = next(iter(possible))
                        if i is not None and a[i] == b[j]:
                            expected["b" + str(j)] = "a" + str(i)
                actual = map_residues(rows(" ".join(a), "a"), rows(" ".join(b), "b"))
                self.assertEqual(actual["mapping"], expected, (a, b))
                positional = {}
                for j in range(len(b)):
                    possible = {p[j] for p in optimum}
                    if len(possible) == 1:
                        i = next(iter(possible))
                        if i is not None:
                            positional["b" + str(j)] = "a" + str(i)
                self.assertEqual(
                    map_residues(rows(" ".join(a), "a"), rows(" ".join(b), "b"), allow_substitutions=True)[
                        "mapping"
                    ],
                    positional,
                    (a, b),
                )


if __name__ == "__main__":
    unittest.main()
