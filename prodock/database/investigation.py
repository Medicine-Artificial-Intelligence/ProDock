"""Reproducible contact investigation and lossless, snapshot-consistent exports.

These operations inspect stored evidence. They do not predict biological activity
or infer corresponding residues across receptors. Legacy missingness is unknown.
"""

from __future__ import annotations

import base64
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import tempfile
import uuid

import pandas as pd
from rdkit import Chem

from .query import build_interaction_where_clause
from .serialization import deserialize_mol

_RULE_KEYS = {
    "interaction_type",
    "residue_id",
    "chain_id",
    "residue_name",
    "residue_number",
    "ligand_residue",
    "distance_min",
    "distance_max",
    "angle_min",
    "angle_max",
}
_COLUMNS = [
    "pose_db_id",
    "pose_id",
    "pose_key",
    "receptor_id",
    "ligand_id",
    "engine",
    "pose_rank",
    "affinity",
    "profiling_status",
    "contact_state",
    "matching_events",
    "unresolved_geometry_events",
    "stored_events",
    "evidence_complete",
]


@contextmanager
def _snapshot(connection):
    # Nested savepoints leave caller-owned transactions untouched.
    name = "prodock_read_" + uuid.uuid4().hex
    connection.execute("SAVEPOINT " + name)
    try:
        yield
    finally:
        connection.execute("RELEASE SAVEPOINT " + name)


def _validated_rules(rules):
    if not rules:
        raise ValueError("Provide contact definitions keyed by receptor_id")
    normalized = {}
    for receptor, rule in rules.items():
        if not isinstance(receptor, str) or not receptor:
            raise ValueError("Receptor IDs must be nonempty strings")
        if not rule or set(rule) - _RULE_KEYS:
            raise ValueError(f"Invalid contact definition for {receptor!r}")
        # Ensure portable, reproducible requests (including iterable filters).
        normalized[receptor] = json.loads(json.dumps(dict(rule), allow_nan=False))
        build_interaction_where_clause(**normalized[receptor])
    return normalized


def investigate_contacts(
    query, *, contacts_by_receptor, affinity_threshold=None, engine=None, top_rank=None, contact_state="any"
):
    """Inspect poses using receptor-specific event predicates.

    All predicates must hold on the same event. Bounds are inclusive; missing
    geometry never matches a bound. ``present`` denotes stored matching evidence;
    ``absent`` requires a complete, successful replacement analysis. Failures,
    skipped/merged analyses and unverified absence in legacy files are ``unknown``.
    No ranking or pose selection happens implicitly. ``top_rank`` and the affinity
    threshold restrict the pose pool, not the interpretation of failed analyses.
    """
    rules = _validated_rules(contacts_by_receptor)
    if contact_state not in {"any", "present", "absent", "unknown"}:
        raise ValueError("contact_state must be any, present, absent or unknown")
    if affinity_threshold is not None and not math.isfinite(float(affinity_threshold)):
        raise ValueError("affinity_threshold must be finite")
    if top_rank is not None and (int(top_rank) != top_rank or top_rank < 1):
        raise ValueError("top_rank must be a positive integer")
    output = []
    with _snapshot(query.connection):
        for receptor, rule in rules.items():
            poses = query.poses(
                receptor_id=receptor,
                engine=engine,
                top_rank=top_rank,
                affinity_threshold=affinity_threshold,
                include_mol=False,
            )
            ids = [p.pose_db_id for p in poses]
            if not ids:
                continue
            where, params = build_interaction_where_clause(pose_db_id=ids, **rule)
            matches = dict(
                query.connection.execute(
                    "SELECT i.pose_db_id, COUNT(*) FROM interactions i JOIN poses p "
                    "ON p.pose_db_id=i.pose_db_id" + where + " GROUP BY i.pose_db_id",
                    params,
                ).fetchall()
            )
            unknown_geometry = {}
            missing_geometry = []
            if rule.get("distance_min") is not None or rule.get("distance_max") is not None:
                missing_geometry.append("i.distance IS NULL")
            if rule.get("angle_min") is not None or rule.get("angle_max") is not None:
                missing_geometry.append("i.angle IS NULL")
            if missing_geometry:
                base_rule = {
                    k: v
                    for k, v in rule.items()
                    if k not in {"distance_min", "distance_max", "angle_min", "angle_max"}
                }
                where, params = build_interaction_where_clause(pose_db_id=ids, **base_rule)
                unknown_geometry = dict(
                    query.connection.execute(
                        "SELECT i.pose_db_id, COUNT(*) FROM interactions i JOIN poses p "
                        "ON p.pose_db_id=i.pose_db_id"
                        + where
                        + " AND ("
                        + " OR ".join(missing_geometry)
                        + ") GROUP BY i.pose_db_id",
                        params,
                    ).fetchall()
                )
            where, params = build_interaction_where_clause(pose_db_id=ids)
            totals = dict(
                query.connection.execute(
                    "SELECT i.pose_db_id, COUNT(*) FROM interactions i JOIN poses p "
                    "ON p.pose_db_id=i.pose_db_id" + where + " GROUP BY i.pose_db_id",
                    params,
                ).fetchall()
            )
            for pose in poses:
                analysis = pose.pose_metadata.get("interaction_analysis") or {}
                status = analysis.get("status", "unknown")
                total = totals.get(pose.pose_db_id, 0)
                matched = matches.get(pose.pose_db_id, 0)
                complete = (
                    status in {"complete", "empty"}
                    and analysis.get("write_mode") == "replace"
                    and analysis.get("format") == "detail"
                    and analysis.get("event_count") == total
                )
                # Explicit failed/skipped runs must not expose stale old evidence
                # as a successful current analysis. Unannotated legacy positive
                # records remain inspectable, but cannot establish absence.
                usable = complete or not analysis
                state = (
                    "present"
                    if matched and usable
                    else "absent"
                    if complete and not unknown_geometry.get(pose.pose_db_id)
                    else "unknown"
                )
                if contact_state != "any" and state != contact_state:
                    continue
                output.append(
                    {
                        "pose_db_id": pose.pose_db_id,
                        "pose_id": pose.pose_id,
                        "pose_key": pose.pose_key,
                        "receptor_id": pose.receptor_id,
                        "ligand_id": pose.ligand_id,
                        "engine": pose.engine,
                        "pose_rank": pose.pose_rank,
                        "affinity": pose.affinity,
                        "profiling_status": status,
                        "contact_state": state,
                        "matching_events": matched,
                        "stored_events": total,
                        "unresolved_geometry_events": unknown_geometry.get(pose.pose_db_id, 0),
                        "evidence_complete": complete,
                    }
                )
    frame = pd.DataFrame(output, columns=_COLUMNS)
    frame.attrs["investigation"] = dict(
        contacts_by_receptor=rules,
        affinity_threshold=affinity_threshold,
        engine=engine,
        top_rank=top_rank,
        contact_state=contact_state,
    )
    return frame


def compare_contacts(query, **request):
    """Return ligand-by-receptor states over the explicitly selected pose pool.

    Any present pose establishes presence; absence requires all selected poses
    to establish absence. No selected pose means ``not_selected``, not absence.
    Exact ligand IDs are joined; no chemistry or residue equivalence is inferred.
    """
    if request.get("contact_state", "any") != "any":
        raise ValueError("Comparison requires contact_state='any'")
    poses = investigate_contacts(query, **request)
    receptors = list(request["contacts_by_receptor"])
    if poses.empty:
        return pd.DataFrame(columns=receptors).rename_axis("ligand_id")

    def combine(group):
        states = set(group)
        return "present" if "present" in states else "absent" if states == {"absent"} else "unknown"

    return (
        poses.groupby(["ligand_id", "receptor_id"])["contact_state"]
        .agg(combine)
        .unstack()
        .reindex(columns=receptors)
        .fillna("not_selected")
    )


_EXPORT_ENCODER = json.JSONEncoder(sort_keys=True, allow_nan=False, separators=(",", ":"))


def _dump(value):
    return _EXPORT_ENCODER.encode(value)


def _file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_investigation(query, destination, **request):
    """Export the query and its selected evidence from one SQLite read snapshot.

    Writes a new directory atomically; never overwrites an existing destination.
    JSONL preserves all raw stored pose/score/event fields. Molecular blobs are
    base64 encoded without reserialization (all conformers and properties remain
    intact). SDF is an additional convenience view, not the lossless authority.
    The manifest includes query parameters, counts, source schema, referenced
    run/reference records and SHA-256 hashes for every output file.
    """
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".prodock-evidence-", dir=destination.parent))
    try:
        with _snapshot(query.connection):
            selection = investigate_contacts(query, **request)
            ids = selection["pose_db_id"].tolist()
            # SQL receives only normalized integer identifiers.
            where = " WHERE p.pose_db_id IN (" + ",".join(str(int(i)) for i in ids) + ")" if ids else " WHERE 0"
            with (staging / "selection.jsonl").open("w") as stream:
                for row in selection.to_dict(orient="records"):
                    # pandas represents SQL NULL affinity as NaN in a mixed column.
                    row = {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in row.items()}
                    stream.write(_dump(row) + "\n")
            run_ids, receptors, ligands, engines = set(), set(), set(), set()
            n_poses = 0
            with (staging / "poses.jsonl").open("w") as stream, Chem.SDWriter(str(staging / "poses.sdf")) as sdf:
                for raw in query.connection.execute(
                    "SELECT p.*, s.affinity, s.pose_rank AS score_pose_rank, s.score_json, "
                    "s.metadata_json AS score_metadata_json FROM poses p LEFT JOIN pose_scores s "
                    "ON s.pose_db_id=p.pose_db_id" + where + " ORDER BY p.pose_db_id"
                ):
                    row = dict(raw)
                    blob = row["mol_blob"]
                    molecule = deserialize_mol(blob, compressed=bool(row["mol_is_compressed"]))
                    # Modify only the detached export molecule, never its stored bytes.
                    molecule.SetProp("prodock_pose_db_id", str(row["pose_db_id"]))
                    sdf.write(molecule)
                    row["mol_blob"] = base64.b64encode(blob).decode("ascii")
                    stream.write(_dump(row) + "\n")
                    if row["run_id"] is not None:
                        run_ids.add(row["run_id"])
                    receptors.add(row["receptor_id"])
                    ligands.add(row["ligand_id"])
                    engines.add(row["engine"])
                    n_poses += 1
            n_events = 0
            with (staging / "events.jsonl").open("w") as stream:
                for row in query.connection.execute(
                    "SELECT i.* FROM interactions i JOIN poses p ON p.pose_db_id=i.pose_db_id"
                    + where
                    + " ORDER BY i.pose_db_id, i.interaction_id"
                ):
                    stream.write(_dump(dict(row)) + "\n")
                    n_events += 1
            provenance = {}
            for table, key, values in (
                ("runs", "run_id", run_ids),
                ("receptors", "receptor_id", receptors),
                ("ligands", "ligand_id", ligands),
                ("engines", "engine", engines),
            ):
                rows = []
                values = sorted(values)
                for start in range(0, len(values), 500):
                    chunk = values[start : start + 500]
                    rows.extend(
                        dict(row)
                        for row in query.connection.execute(
                            f"SELECT * FROM {table} WHERE {key} IN ("
                            + ",".join("?" for _ in chunk)
                            + f") ORDER BY {key}",
                            chunk,
                        )
                    )
                provenance[table] = rows
            (staging / "provenance.json").write_text(_dump(provenance) + "\n")
            try:
                version = importlib.metadata.version("prodock")
            except importlib.metadata.PackageNotFoundError:
                version = None
            manifest = {
                "format": "prodock-investigation-v1",
                "prodock_version": version,
                "request": selection.attrs["investigation"],
                "source_database": str(query.db_path) if query.db_path else None,
                "schema_version": query.connection.execute("PRAGMA user_version").fetchone()[0],
                "pose_count": n_poses,
                "event_count": n_events,
                "molecule_encoding": "base64 of unchanged stored mol_blob; mol_is_compressed per row",
                "sdf_scope": "convenience view; poses.jsonl retains full stored molecular encoding",
                "files": {
                    p.name: {"sha256": _file_hash(p), "bytes": p.stat().st_size} for p in sorted(staging.iterdir())
                },
            }
            (staging / "manifest.json").write_text(_dump(manifest) + "\n")
        if destination.exists():
            raise FileExistsError(destination)
        staging.rename(destination)
        return destination
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
