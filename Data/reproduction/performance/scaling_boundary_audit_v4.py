"""Strict geometric adjudication of float32-induced VdW boundary crossings.

No contact thresholds or scientific outputs are changed. Non-VdW, multiplicity,
graph, atom-order or non-boundary differences still stop the study.
"""

import json
import time
from common import sha
import functools
import statistics


@functools.lru_cache(maxsize=3)
def receptor_molecule(path):
    from prodock.postprocess.interaction.io import load_receptor_molecule

    return load_receptor_molecule(path, guess_bonds=False)


def audit_deltas(old_groups, new_groups, frames, receptors):
    import numpy as np
    from prolif.interactions import VdWContact
    from store_benchmark import atom_bond_identity
    from historical_pose import reconstruct

    byid = {f["pose_id"]: f for f in frames}
    result = []
    rule = VdWContact()
    assert rule.tolerance == 0 and rule.preset == "mdanalysis"
    for key in sorted(set(old_groups) | set(new_groups)):
        old, new = old_groups.get(key, []), new_groups.get(key, [])
        if len(old) == len(new):
            continue
        identity = json.loads(key)
        pid, kind, residue, ligand, li, pi, lp, pp = identity
        assert kind == "VdWContact" and {len(old), len(new)} == {0, 1}, (
            "Unadjudicated identity/multiplicity change",
            identity,
            len(old),
            len(new),
        )
        assert all(len(indices) == 1 for indices in [li, pi, lp, pp]), identity
        f = byid[pid]
        stored = f["mol"]
        original, provenance = reconstruct(f)
        protein = receptor_molecule(receptors[f["receptor_id"]])
        assert atom_bond_identity(original) == atom_bond_identity(stored), (
            "Original/stored graph mismatch",
            pid,
        )
        old_xyz = original.GetConformer().GetPositions()[lp[0]]
        new_xyz = stored.GetConformer().GetPositions()[lp[0]]
        protein_xyz = protein.GetConformer().GetPositions()[pp[0]]
        atom_displacement = float(np.linalg.norm(old_xyz - new_xyz))
        component_delta = float(np.max(abs(old_xyz - new_xyz)))
        assert component_delta < 1e-4, ("Outside declared coordinate precision", pid, component_delta)
        symbols = (stored.GetAtomWithIdx(lp[0]).GetSymbol(), protein.GetAtomWithIdx(pp[0]).GetSymbol())
        cutoff = rule.vdwradii[symbols[0]] + rule.vdwradii[symbols[1]] + rule.tolerance
        d_original = float(np.linalg.norm(old_xyz - protein_xyz))
        d_stored = float(np.linalg.norm(new_xyz - protein_xyz))
        assert (d_original <= cutoff) == bool(old), (
            "Reconstructed original does not explain historical decision",
            identity,
            d_original,
            cutoff,
        )
        assert (d_stored <= cutoff) == bool(new), (
            "Independent distance does not explain fresh decision",
            identity,
            d_stored,
            cutoff,
        )
        assert abs(d_original - d_stored) <= atom_displacement + 1e-10
        assert max(abs(d_original - cutoff), abs(d_stored - cutoff)) <= atom_displacement + 1e-10
        if old:
            assert old[0][0] <= cutoff and abs(old[0][0] - d_original) < 1e-9
        if new:
            assert abs(new[0][0] - d_stored) < 1e-9
        result.append({
            "identity": identity,
            "historical_occurrences": len(old),
            "fresh_occurrences": len(new),
            "historical_coordinate_distance_A": d_original,
            "stored_coordinate_distance_A": d_stored,
            "cutoff_A": cutoff,
            "original_to_stored_atom_displacement_A": atom_displacement,
            "maximum_atom_coordinate_component_difference_A": component_delta,
            "ligand_element": symbols[0],
            "protein_element": symbols[1],
            "historical_input_provenance": provenance,
            "all_float32_coordinates_and_graph_exact": True,
            "classification": "independently reproduced original-to-float32 VdW cutoff crossing",
        })
    return result


def fresh_query_benchmark(destination, compound_ids, expected):
    """Same four queries, checked against freshly generated raw-event expectations."""
    from prodock.database.pose_db import PoseDatabase

    fixed = compound_ids[:10]
    before = sha(destination)
    output = {}
    with PoseDatabase(destination, create=False) as db:
        functions = {
            "rank1_6WA2": lambda: db.query_poses(receptor_id="6WA2", pose_rank=1, include_mol=False),
            "hinge_all_ranks": lambda: db.query_poses(
                interaction_type=["HBDonor", "HBAcceptor"], residue_id="MET793.A", include_mol=False
            ),
            "molecule_retrieval": lambda: db.query_poses(ligand_id=fixed, include_mol=True),
            "event_group_counts": (
                lambda: db.connection.execute(
                    "SELECT p.receptor_id,i.interaction_type,COUNT(*) FROM interactions i JOIN poses p ON"
                    " p.pose_db_id=i.pose_db_id GROUP BY p.receptor_id,i.interaction_type ORDER BY"
                    " p.receptor_id,i.interaction_type"
                ).fetchall()
            ),
        }
        for name, call in functions.items():
            samples = []
            for repetition in range(8):
                start = time.perf_counter()
                values = call()
                elapsed = time.perf_counter() - start
                actual = (
                    [list(r) for r in values]
                    if name == "event_group_counts"
                    else sorted(r.pose_id for r in values)
                )
                assert actual == expected[name], (name, "fresh raw-profile query mismatch")
                if name == "molecule_retrieval":
                    assert all(r.mol is not None and r.mol.GetNumAtoms() > 0 for r in values)
                samples.append(elapsed)
            output[name] = {
                "count": len(expected[name]),
                "first_seconds": samples[0],
                "warm_seconds": samples[1:],
                "warm_median_seconds": statistics.median(samples[1:]),
                "warm_range_seconds": [min(samples[1:]), max(samples[1:])],
                "exact_every_repetition": True,
                "first_is_not_cold_cache": True,
                "expected_source": "fresh raw events and source pose records, not destination SQL",
            }
    assert sha(destination) == before
    return output
