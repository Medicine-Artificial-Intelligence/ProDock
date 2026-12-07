"""Opt-in placement of two planar groups using retained heavy-atom anchors.

Only newly added terminal OXT and ASN ND2 are eligible. Observed atoms are never
moved. Unsupported anchor geometry fails rather than guessing a structure.
"""

import math
import numpy as np


def place_added_planar_atoms(atoms, coordinates, observed_keys):
    xyz = np.asarray(coordinates, dtype=float).copy()
    if xyz.ndim != 2 or xyz.shape != (len(atoms), 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid atom coordinates")
    groups = {}
    for i, a in enumerate(atoms):
        key = tuple(a["key"])
        group = groups.setdefault(key[:4], {})
        if key[4] in group:
            raise ValueError("Duplicate atom name in residue")
        group[key[4]] = i
    changes = []
    for residue, group in groups.items():
        choices = [("OXT", "C", "CA", "O", 1.25)]
        if residue[3] == "ASN":
            choices.append(("ND2", "CG", "CB", "OD1", 1.33))
        for target, pivot, first, second, length in choices:
            if target not in group:
                continue
            i = group[target]
            key = tuple(atoms[i]["key"])
            if key in observed_keys:
                continue
            if not all(n in group for n in (pivot, first, second)):
                continue
            c, a, b = (group[n] for n in (pivot, first, second))
            if math.dist(xyz[i], xyz[b]) >= 1.8:
                continue
            if not all(tuple(atoms[j]["key"]) in observed_keys for j in (c, a, b)):
                raise ValueError("Planar repair needs three observed heavy anchors")
            u, v = xyz[a] - xyz[c], xyz[b] - xyz[c]
            du, dv = np.linalg.norm(u), np.linalg.norm(v)
            if not (0.9 <= du <= 1.8 and 0.9 <= dv <= 1.8):
                raise ValueError("Unsupported planar anchor bond lengths")
            u, v = u / du, v / dv
            cosine = float(np.dot(u, v))
            if not (-0.87 <= cosine <= 0.01):
                raise ValueError("Unsupported planar anchor angle")
            direction = -(u + v)
            direction /= np.linalg.norm(direction)
            proposed = xyz[c] + length * direction
            for j, atom in enumerate(atoms):
                if j in (i, c) or atom["element"] in ("H", "D"):
                    continue
                if math.dist(proposed, xyz[j]) < 1.2:
                    raise ValueError("Proposed added atom clashes with another heavy atom")
            changes.append(
                {
                    "key": list(key),
                    "anchors": [list(atoms[j]["key"]) for j in (c, a, b)],
                    "before_A": xyz[i].tolist(),
                    "after_A": proposed.tolist(),
                    "bond_length_A": length,
                    "method": "opposite_sum_of_observed_anchor_unit_vectors",
                }
            )
            xyz[i] = proposed
    for i, a in enumerate(atoms):
        if tuple(a["key"]) in observed_keys and not np.array_equal(xyz[i], np.asarray(coordinates)[i]):
            raise ValueError("Observed atom moved")
    return xyz, changes
