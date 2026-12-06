from __future__ import annotations

"""Bounded, transaction-free pose import helpers.

The public caller owns the savepoint.  Only ordinary, side-effect-free records
are prepared ahead of their writes; arbitrary iterators and mappings retain the
ordered scalar implementation.  No identifier cache survives a prepared chunk.
"""

import math
import sqlite3
import sys
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from rdkit.Chem import rdchem

from .serialization import json_dumps, serialize_mol

POSE_BATCH_SIZE = 256
MAX_PREPARED_BYTES = 64 * 1024 * 1024

_INSERT_POSE = """
    INSERT INTO poses (
        pose_id, receptor_id, ligand_id, engine, pose_rank, run_id,
        mol_blob, mol_is_compressed, metadata_json
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
"""
_UPSERT_POSE = _INSERT_POSE + """
    ON CONFLICT(receptor_id, ligand_id, engine, pose_rank) DO UPDATE SET
        pose_id = COALESCE(excluded.pose_id, poses.pose_id),
        run_id = COALESCE(excluded.run_id, poses.run_id),
        mol_blob = excluded.mol_blob,
        mol_is_compressed = excluded.mol_is_compressed,
        metadata_json = excluded.metadata_json
"""
_UPDATE_POSE = """
    UPDATE poses SET
        receptor_id = ?, ligand_id = ?, engine = ?, pose_rank = ?,
        run_id = COALESCE(?, run_id), mol_blob = ?, mol_is_compressed = ?,
        metadata_json = ?, pose_id = ?
    WHERE pose_db_id = ?
"""
_INSERT_SCORE = """
    INSERT INTO pose_scores (
        pose_db_id, pose_rank, affinity, score_json, metadata_json
    ) VALUES (?, ?, ?, ?, ?)
"""
_UPSERT_SCORE = _INSERT_SCORE + """
    ON CONFLICT(pose_db_id) DO UPDATE SET
        pose_rank = excluded.pose_rank,
        affinity = excluded.affinity,
        score_json = excluded.score_json,
        metadata_json = excluded.metadata_json
"""
_UPSERT_RECEPTOR = """
    INSERT INTO receptors (receptor_id, metadata_json, pdb_id, receptor_name)
    VALUES (?, ?, ?, ?)
    ON CONFLICT(receptor_id) DO UPDATE SET
        pdb_id = COALESCE(excluded.pdb_id, receptors.pdb_id),
        receptor_name = COALESCE(excluded.receptor_name, receptors.receptor_name)
"""
_UPSERT_LIGAND = """
    INSERT INTO ligands (ligand_id, metadata_json, smiles, inchikey)
    VALUES (?, ?, ?, ?)
    ON CONFLICT(ligand_id) DO UPDATE SET
        smiles = COALESCE(excluded.smiles, ligands.smiles),
        inchikey = COALESCE(excluded.inchikey, ligands.inchikey)
"""
_INSERT_ENGINE = """
    INSERT INTO engines (engine, metadata_json) VALUES (?, ?)
    ON CONFLICT(engine) DO NOTHING
"""

_SCALAR_TYPES = frozenset((str, int, float, bool, bytes, type(None)))
_MISSING_TYPES = frozenset((type(pd.NA), type(pd.NaT)))
_METADATA_FIELDS = (
    "pose_metadata", "metadata", "score_data", "score_metadata",
    "receptor_metadata", "ligand_metadata", "engine_metadata",
)
_IDENTITY_FIELDS = ("receptor_id", "ligand_id", "engine", "pose_rank", "pose_id")
_MOL_TYPES = frozenset((rdchem.Mol, rdchem.RWMol))
_SQLITE_INT_MIN = -(2 ** 63)
_SQLITE_INT_MAX = 2 ** 63 - 1


def _plain_scalar(value: Any) -> bool:
    """Exclude custom conversions/adapters from speculative preparation."""
    kind = type(value)
    return (
        kind in _SCALAR_TYPES
        or kind in _MISSING_TYPES
        or (
            kind.__module__ == "numpy"
            and isinstance(value, (np.integer, np.floating, np.bool_, np.str_, np.bytes_))
        )
    )


def _plain_json(value: Any, depth: int = 0) -> bool:
    if _plain_scalar(value):
        return True
    # A finite limit also sends cyclic containers to the scalar error path.
    if depth >= 16:
        return False
    if type(value) is dict:
        return all(
            _plain_scalar(key) and _plain_json(item, depth + 1)
            for key, item in value.items()
        )
    if type(value) in (list, tuple):
        return all(_plain_json(item, depth + 1) for item in value)
    return False


def _plain_sqlite_value(value: Any) -> bool:
    if not _plain_scalar(value) or type(value) in _MISSING_TYPES:
        return False
    # NumPy integers normally bind through their buffer protocol; this check
    # intentionally applies only to Python ints, matching sqlite3's behavior.
    return type(value) is not int or _SQLITE_INT_MIN <= value <= _SQLITE_INT_MAX


def _plain_record(row: Any) -> bool:
    # A custom key can invoke __eq__ during .get() even in a plain dict.
    # Reject it before speculative lookups can observe an earlier row's writes.
    if type(row) is not dict or not all(type(key) is str for key in row):
        return False
    if not all(_plain_scalar(row.get(field)) for field in _IDENTITY_FIELDS):
        return False
    if not _plain_scalar(row.get("affinity")):
        return False
    affinity = row.get("affinity")
    if type(affinity) is int and not _plain_sqlite_value(affinity):
        return False
    if type(row.get("mol")) not in _MOL_TYPES and row.get("mol") is not None:
        return False
    if not all(_plain_json(row.get(field)) for field in _METADATA_FIELDS):
        return False
    # Typed reference values are SQLite parameters, not JSON parameters.
    for field, typed in (
        ("receptor_metadata", ("pdb_id", "receptor_name")),
        ("ligand_metadata", ("smiles", "inchikey")),
    ):
        metadata = row.get(field)
        if type(metadata) is dict and not all(
            _plain_sqlite_value(metadata.get(name)) for name in typed
        ):
            return False
    return True


@dataclass(slots=True)
class _Row:
    key: tuple[str, str, str, int]
    pose_id: str | None
    affinity: Any
    mol: Any
    pose_metadata: Any
    score_data: Any
    score_metadata: Any
    receptor_metadata: Any
    ligand_metadata: Any
    engine_metadata: Any


@dataclass(slots=True)
class _Prepared:
    key: tuple[str, str, str, int]
    # Non-null only for the original external-id UPDATE branch.
    update_id: int | None
    pose: tuple
    score: tuple
    receptor: tuple
    ligand: tuple
    engine: tuple
    byte_size: int


def _normalize(db: Any, row: Mapping[str, Any]) -> _Row:
    norm = db._norm_value
    receptor_id = str(row["receptor_id"])
    ligand_id = str(row["ligand_id"])
    engine = str(row["engine"])
    pose_rank = int(row["pose_rank"])
    affinity = norm(row.get("affinity"))
    mol = row["mol"]
    pose_id = db._clean_pose_id(row.get("pose_id"))
    normalized = _Row(
        (receptor_id, ligand_id, engine, pose_rank),
        pose_id,
        affinity,
        mol,
        norm(row.get("pose_metadata") or row.get("metadata")),
        norm(row.get("score_data")),
        norm(row.get("score_metadata")),
        norm(row.get("receptor_metadata")),
        norm(row.get("ligand_metadata")),
        norm(row.get("engine_metadata")),
    )
    if pose_rank < 1:
        raise ValueError("pose_rank must be >= 1")
    return normalized


def _variable_limit(connection: sqlite3.Connection) -> int:
    # Keep statements reusable and portable even on builds with a larger limit.
    return min(900, connection.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER))


def _lookup_keys(connection: sqlite3.Connection, keys: list[tuple]) -> dict:
    found = {}
    batch_size = max(1, _variable_limit(connection) // 4)
    for start in range(0, len(keys), batch_size):
        part = keys[start:start + batch_size]
        placeholders = ",".join("(?,?,?,?)" for _ in part)
        query = f"""
            WITH wanted(receptor_id, ligand_id, engine, pose_rank) AS
                (VALUES {placeholders})
            SELECT p.pose_db_id, p.pose_id, p.receptor_id, p.ligand_id,
                   p.engine, p.pose_rank
            FROM wanted AS w JOIN poses AS p
              ON p.receptor_id = w.receptor_id AND p.ligand_id = w.ligand_id
             AND p.engine = w.engine AND p.pose_rank = w.pose_rank
        """
        parameters = tuple(value for key in part for value in key)
        for row in connection.execute(query, parameters):
            key = (row["receptor_id"], row["ligand_id"], row["engine"], row["pose_rank"])
            found[key] = (int(row["pose_db_id"]), row["pose_id"])
    return found


def _lookup_external(connection: sqlite3.Connection, identifiers: list[str]) -> dict:
    found = {}
    batch_size = max(1, _variable_limit(connection))
    for start in range(0, len(identifiers), batch_size):
        part = identifiers[start:start + batch_size]
        placeholders = ",".join("?" for _ in part)
        query = f"""
            SELECT pose_db_id, pose_id, receptor_id, ligand_id, engine, pose_rank
            FROM poses WHERE pose_id IN ({placeholders})
        """
        for row in connection.execute(query, part):
            key = (row["receptor_id"], row["ligand_id"], row["engine"], row["pose_rank"])
            found[row["pose_id"]] = (int(row["pose_db_id"]), key)
    return found


def _classify(db: Any, rows: list[_Row], replace: bool) -> list[int | None] | None:
    """Return safe UPDATE ids, or request ordered fallback before RDKit work."""
    keys = [row.key for row in rows]
    identifiers = [row.pose_id for row in rows if row.pose_id is not None]
    if len(set(keys)) != len(keys) or len(set(identifiers)) != len(identifiers):
        return None
    if any(not _SQLITE_INT_MIN <= row.key[3] <= _SQLITE_INT_MAX for row in rows):
        return None
    if rows and db._active_run_id is not None:
        # Otherwise a later serialization failure could mask the first row's
        # invalid run-id foreign-key failure in a batched import.
        if not _plain_sqlite_value(db._active_run_id):
            return None
        if db._conn.execute(
            "SELECT 1 FROM runs WHERE run_id = ?", (db._active_run_id,)
        ).fetchone() is None:
            return None
    logical = _lookup_keys(db._conn, keys)
    external = _lookup_external(db._conn, identifiers)
    updates = []
    for row in rows:
        by_key = logical.get(row.key)
        by_external = external.get(row.pose_id)
        if not replace:
            if by_key is not None or by_external is not None:
                return None
            updates.append(None)
        elif by_external is not None:
            if by_external[1] != row.key:
                return None
            updates.append(by_external[0])
        else:
            if by_key is not None and row.pose_id is not None and row.pose_id != by_key[1]:
                return None
            updates.append(None)
    return updates


def _prepare(db: Any, row: _Row, update_id: int | None) -> _Prepared:
    receptor_id, ligand_id, engine, rank = row.key
    receptor_typed = db._receptor_typed_columns(row.receptor_metadata)
    receptor_json = json_dumps(row.receptor_metadata)
    # Keep this before serialization: MolToSmiles can set computed properties
    # included by the established AllProps molecule encoding.
    ligand_typed = db._ligand_typed_columns(row.mol, row.ligand_metadata)
    ligand_json = json_dumps(row.ligand_metadata)
    engine_json = json_dumps(row.engine_metadata)
    blob = serialize_mol(row.mol, compress=db.compress_mol, include_props=True)
    pose_json = json_dumps(row.pose_metadata)
    score_json = json_dumps(row.score_data)
    score_metadata_json = json_dumps(row.score_metadata)
    pose = (
        row.pose_id, receptor_id, ligand_id, engine, rank, db._active_run_id,
        sqlite3.Binary(blob), int(db.compress_mol), pose_json,
    )
    receptor = (
        receptor_id, receptor_json,
        receptor_typed.get("pdb_id"), receptor_typed.get("receptor_name"),
    )
    ligand = (ligand_id, ligand_json, ligand_typed.get("smiles"), ligand_typed.get("inchikey"))
    engine_row = (engine, engine_json)
    score = (rank, row.affinity, score_json, score_metadata_json)
    # Include Python container overhead as well as serialized content. Shared
    # identifier strings are intentionally counted per row (a conservative cap).
    size = sys.getsizeof(blob) + 256
    for values in (pose, receptor, ligand, engine_row, score):
        size += sys.getsizeof(values)
        size += sum(sys.getsizeof(value) for value in values)
    return _Prepared(row.key, update_id, pose, score, receptor, ligand, engine_row, size)


def _merge_reference(target: dict, values: tuple) -> None:
    existing = target.get(values[0])
    if existing is None:
        existing = list(values)
        # sqlite3 binds floating-point NaN as SQL NULL. Preserve COALESCE's
        # behavior when a later NaN follows an earlier non-null typed value.
        for index in range(2, len(existing)):
            if isinstance(existing[index], float) and math.isnan(existing[index]):
                existing[index] = None
        target[values[0]] = existing
        return
    # Position 1 is first-insert metadata. Only later non-null typed fields win.
    for index in range(2, len(values)):
        value = values[index]
        if value is not None and not (isinstance(value, float) and math.isnan(value)):
            existing[index] = value


def _write(db: Any, records: list[_Prepared], replace: bool) -> None:
    if not records:
        return
    receptors: dict = {}
    ligands: dict = {}
    engines: dict = {}
    for record in records:
        _merge_reference(receptors, record.receptor)
        _merge_reference(ligands, record.ligand)
        engines.setdefault(record.engine[0], record.engine)
    connection = db._conn
    connection.executemany(_UPSERT_RECEPTOR, receptors.values())
    connection.executemany(_UPSERT_LIGAND, ligands.values())
    connection.executemany(_INSERT_ENGINE, engines.values())

    # Preserve input SQL order, including SQLite AUTOINCREMENT consumption for
    # logical-key upserts. External-id updates must remain real UPDATEs.
    start = 0
    while start < len(records):
        is_update = records[start].update_id is not None
        end = start + 1
        while end < len(records) and (records[end].update_id is not None) == is_update:
            end += 1
        if is_update:
            def updates():
                for index in range(start, end):
                    record = records[index]
                    p = record.pose
                    yield (*p[1:6], *p[6:9], p[0], record.update_id)
            connection.executemany(_UPDATE_POSE, updates())
        else:
            connection.executemany(
                _UPSERT_POSE if replace else _INSERT_POSE,
                (records[index].pose for index in range(start, end)),
            )
        start = end

    identifiers = _lookup_keys(connection, [record.key for record in records])
    connection.executemany(
        _UPSERT_SCORE if replace else _INSERT_SCORE,
        ((identifiers[record.key][0], *record.score) for record in records),
    )


def _process_chunk(db: Any, raw: list[dict], replace: bool) -> None:
    try:
        rows = [_normalize(db, row) for row in raw]
    except Exception:
        # Reproduce ordered errors, e.g. an earlier bad molecule followed by a
        # later malformed identity. No chemistry or database writes happened.
        db._insert_many_scalar(raw, replace=replace)
        return
    try:
        updates = _classify(db, rows, replace)
    except (OverflowError, sqlite3.ProgrammingError):
        # Lookup/binding failures must not jump ahead of an earlier input's
        # failure. No molecule has been inspected or serialized at this point.
        db._insert_many_scalar(raw, replace=replace)
        return
    if updates is None:
        db._insert_many_scalar(raw, replace=replace)
        return
    prepared: list[_Prepared] = []
    byte_size = 0
    limit = max(1, int(MAX_PREPARED_BYTES))
    for row, update_id in zip(rows, updates):
        record = _prepare(db, row, update_id)
        if prepared and byte_size + record.byte_size > limit:
            _write(db, prepared, replace)
            prepared.clear()
            byte_size = 0
        prepared.append(record)
        byte_size += record.byte_size
        if byte_size >= limit:
            _write(db, prepared, replace)
            prepared.clear()
            byte_size = 0
    _write(db, prepared, replace)


def insert_rows(
    db: Any,
    rows: Iterable[Mapping[str, Any]],
    *,
    replace: bool = True,
    trusted: bool = False,
) -> None:
    """Import rows under the caller's existing savepoint.

    ``trusted`` is reserved for a side-effect-free private DataFrame adapter;
    it does not waive field normalization or custom-value compatibility.
    Public arbitrary iterators are consumed one write at a time by the scalar
    implementation, allowing their next yield to inspect or alter the database.
    """
    if not trusted and (
        type(rows) not in (list, tuple) or not all(_plain_record(row) for row in rows)
    ):
        db._insert_many_scalar(rows, replace=replace)
        return
    batch_size = max(1, int(POSE_BATCH_SIZE))
    chunk: list[dict] = []
    for row in rows:
        if trusted and not _plain_record(row):
            _process_chunk(db, chunk, replace)
            chunk.clear()
            db._insert_many_scalar((row,), replace=replace)
            continue
        chunk.append(row)
        if len(chunk) >= batch_size:
            _process_chunk(db, chunk, replace)
            chunk.clear()
    _process_chunk(db, chunk, replace)
