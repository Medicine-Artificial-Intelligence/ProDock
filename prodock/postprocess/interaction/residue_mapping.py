"""Conservative residue correspondence for common-pocket contact summaries.

Only residues with a unique correspondence across all optimal global alignments
are mapped. Substitutions require an explicit positional-comparison option and
are always reported; the default maps identical residues only.
Coordinates are never fitted or used to select a favorable contact mapping.
"""

AA = dict(
    zip(
        "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
        "ARNDCQEGHILKMFPSTWYV",
    )
)


def map_residues(anchor, candidate, *, minimum_identity=0.90, minimum_coverage=0.80, allow_substitutions=False):
    """Map lists of ``{'id': unique_name, 'name': three_letter_residue}``.

    Match +2, mismatch -1 and linear gap -2 are fixed sequence-only scores.
    Forward/backward optimal scores identify all possible diagonal/gap edges;
    a single deterministic traceback is used only for descriptive identity.
    With allow_substitutions=True, unique homologous positions can be compared
    across a mutation, but the actual candidate/anchor identities are reported
    separately. This is positional correspondence, not chemical equivalence.
    """
    for label, rows in [("anchor", anchor), ("candidate", candidate)]:
        if not rows:
            raise ValueError(f"{label} has no residues")
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"{label} has duplicate residue IDs")
        if any(r["name"] not in AA for r in rows):
            raise ValueError(f"{label} has a nonstandard residue")
    a = [r["name"] for r in anchor]
    b = [r["name"] for r in candidate]
    n = len(a)
    m = len(b)
    gap = -2

    def score(x, y):
        return 2 if x == y else -1

    f = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        f[i][0] = gap * i
        back[i][m] = gap * (n - i)
    for j in range(m + 1):
        f[0][j] = gap * j
        back[n][j] = gap * (m - j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            f[i][j] = max(f[i - 1][j - 1] + score(a[i - 1], b[j - 1]), f[i - 1][j] + gap, f[i][j - 1] + gap)
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            back[i][j] = max(back[i + 1][j + 1] + score(a[i], b[j]), back[i + 1][j] + gap, back[i][j + 1] + gap)
    optimum = f[n][m]
    mapping = {}
    unmapped = []
    substitutions = []
    for j, residue in enumerate(candidate):
        possible = [i for i in range(n) if f[i][j] + score(a[i], b[j]) + back[i + 1][j + 1] == optimum]
        can_be_gap = any(f[i][j] + gap + back[i][j + 1] == optimum for i in range(n + 1))
        if len(possible) == 1 and not can_be_gap and (a[possible[0]] == b[j] or allow_substitutions):
            mapping[residue["id"]] = anchor[possible[0]]["id"]
            if a[possible[0]] != b[j]:
                substitutions.append(
                    {
                        "candidate": residue["id"],
                        "candidate_name": b[j],
                        "anchor": anchor[possible[0]]["id"],
                        "anchor_name": a[possible[0]],
                    }
                )
        else:
            reason = (
                "ambiguous_optimal_alignment"
                if len(possible) > 1 or (possible and can_be_gap)
                else "substitution"
                if possible
                else "candidate_insertion"
            )
            unmapped.append(
                {
                    "candidate": residue["id"],
                    "reason": reason,
                    "possible_anchor_ids": [anchor[i]["id"] for i in possible],
                    "can_align_to_gap": can_be_gap,
                }
            )
    if len(set(mapping.values())) != len(mapping):
        raise AssertionError("Nonunique supposedly unambiguous anchor mapping")
    i, j = n, m
    matches = 0
    aligned = 0
    while i or j:
        if i and j and f[i][j] == f[i - 1][j - 1] + score(a[i - 1], b[j - 1]):
            aligned += 1
            matches += a[i - 1] == b[j - 1]
            i -= 1
            j -= 1
        elif i and f[i][j] == f[i - 1][j] + gap:
            i -= 1
        else:
            j -= 1
    identity = matches / aligned if aligned else 0.0
    coverage = len(mapping) / min(n, m)
    return {
        "mapping": mapping,
        "unmapped": unmapped,
        "substitutions": substitutions,
        "anchor_unavailable": [r["id"] for r in anchor if r["id"] not in mapping.values()],
        "sequence_identity_on_deterministic_optimal_trace": identity,
        "unambiguous_position_coverage_of_shorter": coverage,
        "unambiguous_identical_coverage_of_shorter": (len(mapping) - len(substitutions)) / min(n, m),
        "eligible_mapping": identity >= minimum_identity and coverage >= minimum_coverage,
        "optimal_score": optimum,
        "scores": {"match": 2, "mismatch": -1, "gap": -2},
        "mapping_policy": (
            "Unique homologous positions; substitutions explicitly labeled, not chemically equivalent"
            if allow_substitutions
            else "Identical residues only"
        )
        + "; invariant across all optimal global sequence alignments; no coordinate/contact fitting",
    }
