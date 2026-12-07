"""Reference comparisons of detected interactions; no implicit candidate ranking.

References and candidates must be profiled with identical definitions against
one receptor per comparison. The pipeline guarantees this by using one runner.
Cross-receptor correspondence and geometric pocket coverage are separate analyses.
"""

from __future__ import annotations
import hashlib
import pandas as pd
from .persistence import prepare_interaction_storage


def validate_reference_poses(poses, receptors):
    required = {"receptor_id", "ligand_id", "engine", "pose_rank", "mol"}
    if not isinstance(poses, pd.DataFrame) or not required <= set(poses.columns):
        raise ValueError("Reference poses require receptor_id, ligand_id, engine, pose_rank, mol")
    if poses.receptor_id.isna().any() or poses.receptor_id.duplicated().any():
        raise ValueError("Supply exactly one explicit reference pose per receptor")
    if set(poses.receptor_id) != set(receptors):
        raise ValueError("Reference poses must match all receptor IDs exactly")
    if any(m is None or not hasattr(m, "GetNumConformers") or not m.GetNumConformers() for m in poses.mol):
        raise ValueError("Reference poses need molecules with coordinates in the receptor frame")


def _pairs(detail):
    return {
        (str(residue), str(kind))
        for kind, residues in (detail or {}).items()
        for residue, events in residues.items()
        if events
    }


def compare_detected_contacts(reference, candidate, *, reference_status, candidate_status):
    """Compare residue/type pairs, retaining unknown separately from empty."""
    measured = {"complete", "empty"}
    base = {
        "reference_status": reference_status,
        "candidate_status": candidate_status,
        "interpretation": "Reference-pattern resemblance; no affinity or pose-quality prediction",
    }
    if reference_status not in measured or candidate_status not in measured:
        return {
            **base,
            "state": "unavailable",
            "shared": None,
            "absent_reference": None,
            "additional_candidate": None,
            "reference_recall": None,
            "jaccard": None,
        }
    ref, cand = _pairs(reference), _pairs(candidate)

    def encode(values):
        return [{"residue": r, "interaction": t} for r, t in sorted(values)]

    return {
        **base,
        "state": "measured",
        "shared": encode(ref & cand),
        "absent_reference": encode(ref - cand),
        "additional_candidate": encode(cand - ref),
        "reference_recall": len(ref & cand) / len(ref) if ref else None,
        "jaccard": len(ref & cand) / len(ref | cand) if ref | cand else None,
    }


def attach_reference_comparison(result, reference_result):
    """Attach persisted per-pose comparisons and complete reference provenance."""
    from rdkit import Chem

    candidates, candidate_detail, _ = prepare_interaction_storage(result.merged_df, result, enabled=True)
    references, reference_detail, _ = prepare_interaction_storage(
        reference_result.merged_df, reference_result, enabled=True
    )
    by_receptor = {r.receptor_id: r for r in references.itertuples(index=False)}
    reference_records = {}
    for receptor, row in by_receptor.items():
        reference_records[str(receptor)] = {
            "pose_id": row.pose_id,
            "molecule_sha256": hashlib.sha256(Chem.MolToMolBlock(row.mol).encode()).hexdigest(),
            "analysis": row.pose_metadata["interaction_analysis"],
            "events": reference_detail.get(row.pose_id),
        }
    summaries, metadata = [], []
    for row in candidates.itertuples(index=False):
        ref = by_receptor[row.receptor_id]
        comparison = compare_detected_contacts(
            reference_detail.get(ref.pose_id),
            candidate_detail.get(row.pose_id),
            reference_status=ref.pose_metadata["interaction_analysis"]["status"],
            candidate_status=row.pose_metadata["interaction_analysis"]["status"],
        )
        comparison["reference_pose_id"] = ref.pose_id
        summaries.append({"pose_id": row.pose_id, **comparison})
        metadata.append({**row.pose_metadata, "contact_comparison": comparison})
    result.merged_df = result.merged_df.copy()
    result.merged_df["pose_metadata"] = metadata
    result.contact_comparison_df = pd.DataFrame(summaries)
    result.settings = {
        **result.settings,
        "contact_comparison": {
            "version": 1,
            "scope": "same receptor; detected residue-interaction pairs",
            "pose_policy": "every supplied candidate pose; explicit reference per receptor",
            "ranking": "none",
            "reference_settings": reference_result.settings,
            "references": reference_records,
        },
    }
