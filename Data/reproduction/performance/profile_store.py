"""Failure-aware full-event profiling and audited public database insertion."""

import json
import math
import numpy as np


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.generic):
        return clean(v.item())
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def canonical(v):
    return json.dumps(clean(v), sort_keys=True, separators=(",", ":"), allow_nan=False)


def profile_states(expected, events, summary_ids, errors):
    expected = set(expected)
    assert set(events) <= expected and set(summary_ids) <= expected
    failed = {pid for err in errors for pid in err.get("batch_pose_ids", [])}
    assert failed <= expected
    return {
        pid: "failed" if pid in failed or pid not in events or pid not in summary_ids else "measured"
        for pid in expected
    }


def raw_event_key(pid, event):
    return canonical([
        pid,
        event["interaction"],
        event["protein_residue"],
        event.get("ligand_residue"),
        event.get("ligand_atom_indices") or [],
        event.get("protein_atom_indices") or [],
        event.get("ligand_parent_indices") or [],
        event.get("protein_parent_indices") or [],
        event.get("distance"),
        event.get("angle"),
        event.get("metadata") or {},
    ])
