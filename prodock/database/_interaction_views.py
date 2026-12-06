"""Narrow SQL projections shared by the read and write database clients."""
from __future__ import annotations

import pandas as pd

from .query import build_interaction_where_clause
from .serialization import make_pose_key


def _rows(connection, *, counts=False, **filters):
    where, params = build_interaction_where_clause(**filters)
    projection = """p.pose_db_id, p.pose_id, p.receptor_id, p.ligand_id,
                    p.engine, p.pose_rank, i.interaction_type, i.residue_id"""
    sql = "SELECT " + ("" if counts else "DISTINCT ") + projection
    if counts:
        sql += ", COUNT(*) AS n"
    sql += " FROM interactions i JOIN poses p ON p.pose_db_id=i.pose_db_id" + where
    if counts:
        sql += " GROUP BY p.pose_db_id, i.interaction_type, i.residue_id"
    sql += " ORDER BY p.pose_db_id, i.interaction_type, i.residue_id"
    return connection.execute(sql, params)


def _key(row, by):
    if by == "pose_db_id":
        return int(row["pose_db_id"])
    if by == "pose_id":
        if row["pose_id"] is None:
            raise ValueError("pose_id grouping requires all selected poses to have a stored pose_id")
        return str(row["pose_id"])
    if by == "pose_key":
        return str(row["pose_id"]) if row["pose_id"] else make_pose_key(
            row["receptor_id"], row["ligand_id"], row["engine"], row["pose_rank"]
        )
    raise ValueError("return_by must be 'pose_db_id', 'pose_id', or 'pose_key'")


def compact_summary(connection, *, return_by="pose_key", **filters):
    out = {}
    # Preserve the public DataFrame conversion semantics of nullable text across
    # pandas versions (including pandas 3 string inference), using only narrow
    # projected records. No event JSON or geometry is read here.
    projected = pd.DataFrame([dict(row) for row in _rows(connection, **filters)])
    for row in projected.to_dict(orient="records"):
        residues = out.setdefault(_key(row, return_by), {}).setdefault(
            str(row["interaction_type"]), []
        )
        # A NULL residue still establishes the interaction type, as before.
        if row["residue_id"] is not None:
            residues.append(str(row["residue_id"]))
    # Pose keys can coincide with generated fallback keys; preserve union semantics.
    for bucket in out.values():
        for name, residues in bucket.items():
            bucket[name] = sorted(set(residues))
    return out


def fingerprint_matrix(connection, *, mode="binary", index_by="pose_key",
                       feature_sep="::", **filters):
    if mode not in {"binary", "count"}:
        raise ValueError("mode must be 'binary' or 'count'")
    if index_by not in {"pose_db_id", "pose_id", "pose_key"}:
        raise ValueError("index_by must be 'pose_db_id', 'pose_id', or 'pose_key'")
    raw = [dict(row) for row in _rows(connection, counts=True, **filters)]
    if not raw:
        return pd.DataFrame()
    for row in raw:
        row["pose_key"] = _key(row, "pose_key")
    frame = pd.DataFrame(raw)
    if index_by == "pose_id" and frame["pose_id"].isna().any():
        raise ValueError("index_by='pose_id' requires all selected poses to have a stored pose_id")
    frame["_pose_index"] = frame[index_by]
    frame["_feature"] = frame["interaction_type"].astype(str) + feature_sep + frame["residue_id"].astype(str)
    # Sum also preserves old behavior when separator-containing feature names collide.
    counts = frame.groupby(["_pose_index", "_feature"], dropna=False)["n"].sum().unstack(
        fill_value=0
    ).sort_index()
    return (counts > 0).astype(int) if mode == "binary" else counts
