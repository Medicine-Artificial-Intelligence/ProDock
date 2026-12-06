"""Prepare complete pipeline interaction evidence for schema-v2 storage."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json

from prodock.database.serialization import make_pose_key


def prepare_interaction_storage(frame, result, *, enabled, replace_interactions=True):
    """Return an annotated copy, detailed payloads and run-level analysis settings.

    A summary row with a null payload is a successful empty result only when
    profiling actually ran and no error was reported for that pose. Old databases
    without these annotations remain unknown, never implicitly successful.
    """
    frame = frame.copy()
    if "pose_id" not in frame:
        frame["pose_id"] = [make_pose_key(str(r.receptor_id), str(r.ligand_id),
                                          str(r.engine), int(r.pose_rank))
                            for r in frame.itertuples(index=False)]
    if frame["pose_id"].isna().any() or frame["pose_id"].duplicated().any():
        raise ValueError("Interaction persistence requires unique non-null pose IDs")
    settings = dict(getattr(result, "settings", {}) or {})
    settings["events_requested"] = bool(enabled)
    # Make the exact same portable representation available in run provenance.
    settings = json.loads(json.dumps(settings, default=str, sort_keys=True, allow_nan=False))
    settings_hash = hashlib.sha256(json.dumps(settings, sort_keys=True,
                                              separators=(",", ":")).encode()).hexdigest()
    detail = result.summary_dict(kind="detail") if enabled and result is not None else {}
    errors = {}
    for error in getattr(result, "errors", []) or []:
        for pose_id in error.get("batch_pose_ids", []):
            errors[str(pose_id)] = {k: error[k] for k in ("error_type", "message") if k in error}
    payloads = {} if enabled else None
    metadata = []
    columns = [name for name in ("pose_id", "pose_metadata", "metadata") if name in frame]
    for values in frame[columns].itertuples(index=False, name=None):
        row = dict(zip(columns, values))
        pose_id = str(row["pose_id"])
        old = row.get("pose_metadata")
        if not isinstance(old, Mapping) or not old:
            old = row.get("metadata")
        if old is not None and not isinstance(old, Mapping):
            # A missing pandas value is not a metadata mapping.
            import pandas as pd
            if not pd.isna(old):
                raise TypeError("Pose metadata must be a mapping")
            old = None
        current = dict(old or {})
        payload = detail.get(pose_id)
        count = sum(len(events) for residues in (payload or {}).values()
                    for events in residues.values())
        if not enabled:
            status = "not_run"
        elif pose_id in errors:
            status = "failed"
        elif pose_id not in detail:
            status = "unknown"
        else:
            status = "complete" if count else "empty"
        if payloads is not None:
            # Replacement clears prior events for a failed/empty attempt too.
            payloads[pose_id] = payload if status == "complete" else {}
        current["interaction_analysis"] = {
            "status": status,
            "event_count": count if status in {"complete", "empty"} else None,
            "format": "detail",
            "settings_sha256": settings_hash,
            "write_mode": "replace" if replace_interactions and enabled else "retain_or_merge",
            **({"error": errors[pose_id]} if pose_id in errors else {}),
        }
        metadata.append(current)
    frame["pose_metadata"] = metadata
    return frame, payloads, {"settings": settings, "settings_sha256": settings_hash}
