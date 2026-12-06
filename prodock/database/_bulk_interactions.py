"""Bounded interaction writers used inside PoseDatabase public savepoints.

The writers deliberately own neither transactions nor commits.  Ordinary concrete
inputs can be prepared and resolved in batches.  Iterators and user-defined
mapping/value objects retain the scalar, write-before-next-yield behavior.
"""
from __future__ import annotations

import json
import sqlite3
from functools import lru_cache
from itertools import chain
from sys import getsizeof
from typing import Any, Mapping

from .serialization import (
    compose_residue_id,
    json_dumps,
    json_dumps_list,
    parse_residue_id,
)

EVENT_BATCH_SIZE = 4_096
MAX_PREPARED_BYTES = 64 * 1024**2
RESIDUE_CACHE_SIZE = 4_096
# Keeping individual statements modest also avoids very large SQL strings on
# builds whose SQLite variable limit is hundreds of thousands.
_LOOKUP_PARAMETERS = 900

_INSERT_SQL = """
    INSERT INTO interactions (
        pose_db_id, interaction_type, chain_id, residue_name, residue_number,
        residue_id, ligand_residue, occurrence_index,
        ligand_atom_indices_json, protein_atom_indices_json,
        ligand_parent_atom_indices_json, protein_parent_atom_indices_json,
        distance, angle, metadata_json
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""
_FIELDS = frozenset({
    "pose_db_id", "pose_id", "receptor_id", "ligand_id", "engine", "pose_rank",
    "interaction_type", "chain_id", "residue_name", "residue_number",
    "residue_id", "ligand_residue", "occurrence_index", "ligand_atom_indices",
    "protein_atom_indices", "ligand_parent_atom_indices",
    "protein_parent_atom_indices", "distance", "angle", "metadata",
})
_PLAIN_SCALARS = frozenset((str, bytes, int, float, bool, type(None)))
_PLAIN_CONTAINERS = frozenset((dict, list, tuple))
_PLAIN_MAX_DEPTH = 128
_PLAIN_MEMO_LIMIT = 4_096
_JSON_ENCODER = json.JSONEncoder(ensure_ascii=False, default=str)
try:
    from ._plain_native import is_plain as _native_plain
    from ._plain_native import encode_indices as _native_indices
except ImportError:
    _native_plain = None
    _native_indices = None


def _plain_python(value: Any) -> bool:
    """Reject objects whose conversion/iteration can observe database writes.

    Inspect scalars inline and traverse only exact builtin containers. The
    iterator stack is depth-bounded, and completed-container IDs are memoized
    only during this scan. Active ancestors remain separate, so shared arrays
    can be skipped without accepting cycles. Deep/custom graphs use the scalar
    path and keep its original conversion, serialization and failure ordering.
    """
    kind = type(value)
    if kind in _PLAIN_SCALARS:
        return True
    if kind not in _PLAIN_CONTAINERS:
        return False
    # Frames retain ancestors, while the root argument retains the entire
    # graph. No custom iteration/conversion runs during this scan, so memoized
    # identities cannot be recycled before the scan completes.
    dictionary = kind is dict
    stack = [(value, iter(value.items() if dictionary else value), dictionary)]
    active = {id(value)}
    completed: set[int] = set()
    while stack:
        container, iterator, dictionary = stack[-1]
        for item in iterator:
            if dictionary:
                key, child = item
                # Tuple/custom keys can have observable conversions elsewhere
                # in the payload. Let the ordered compatibility path handle
                # them instead of traversing/converting keys speculatively.
                if type(key) not in _PLAIN_SCALARS:
                    return False
            else:
                child = item
            child_kind = type(child)
            if child_kind in _PLAIN_SCALARS:
                continue
            if child_kind not in _PLAIN_CONTAINERS:
                return False
            identity = id(child)
            if identity in active:
                return False
            if identity in completed:
                continue
            if len(stack) >= _PLAIN_MAX_DEPTH:
                return False
            child_dictionary = child_kind is dict
            active.add(identity)
            stack.append((child, iter(child.items() if child_dictionary else child), child_dictionary))
            break
        else:
            stack.pop()
            identity = id(container)
            active.remove(identity)
            if len(completed) < _PLAIN_MEMO_LIMIT:
                completed.add(identity)
    return True


def _plain(value: Any) -> bool:
    if _native_plain is not None and _PLAIN_MAX_DEPTH == 128 and _PLAIN_MEMO_LIMIT == 4096:
        return _native_plain(value)
    return _plain_python(value)


def _safe_row(row: Any) -> bool:
    # Check key types before membership/equality can invoke a user object.
    if type(row) is not dict or not all(type(key) is str for key in row):
        return False
    try:
        return "interaction_type" in row and row.keys() <= _FIELDS and _plain(row)
    except RecursionError:
        return False


def _selector(db: Any, row: Mapping[str, Any]) -> tuple:
    """Apply the public resolver's selector precedence without a SQL lookup."""
    internal = row.get("pose_db_id")
    if internal is not None:
        return (0, int(internal))
    external = row.get("pose_id")
    external = (external.strip() or None) if type(external) is str else db._clean_pose_id(external)
    if external is not None:
        return (1, external)
    receptor, ligand, engine, rank = (
        row.get("receptor_id"), row.get("ligand_id"), row.get("engine"),
        row.get("pose_rank"),
    )
    if None in (receptor, ligand, engine, rank):
        raise ValueError(
            "Provide either pose_db_id, pose_id, or the full logical key: "
            "receptor_id, ligand_id, engine, and pose_rank."
        )
    return (2, str(receptor), str(ligand), str(engine), int(rank))


def _parameter_limit(connection: Any) -> int:
    getlimit = getattr(connection, "getlimit", None)
    if getlimit is None:
        return _LOOKUP_PARAMETERS  # conservative for pre-Python-3.11 SQLite
    return max(1, min(_LOOKUP_PARAMETERS, getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER)))


def _resolve(db: Any, selectors: Any) -> dict[tuple, int]:
    """Resolve each distinct selector once, within SQLite's parameter limit.

    Missing keys are left absent; the caller replays that batch through scalar
    helpers so that the original exception text and first-error order survive.
    """
    groups: tuple[dict, dict, dict] = ({}, {}, {})
    for key in selectors:
        groups[key[0]][key] = None
    found: dict[tuple, int] = {}
    limit = _parameter_limit(db._conn)
    for tag, group in enumerate(groups):
        keys = list(group)
        step = max(1, limit // (4 if tag == 2 else 1))
        for offset in range(0, len(keys), step):
            part = keys[offset:offset + step]
            if tag < 2:
                column = "pose_db_id" if tag == 0 else "pose_id"
                placeholders = ",".join("?" for _ in part)
                sql = f"SELECT pose_db_id, {column} FROM poses WHERE {column} IN ({placeholders})"
                parameters = [key[1] for key in part]
                for record in db._conn.execute(sql, parameters):
                    found[(tag, record[column])] = int(record["pose_db_id"])
            else:
                placeholders = ",".join("(?,?,?,?)" for _ in part)
                sql = f"""
                    WITH requested(receptor_id, ligand_id, engine, pose_rank)
                    AS (VALUES {placeholders})
                    SELECT p.pose_db_id, p.receptor_id, p.ligand_id,
                           p.engine, p.pose_rank
                    FROM requested r JOIN poses p
                    ON p.receptor_id = r.receptor_id AND p.ligand_id = r.ligand_id
                       AND p.engine = r.engine AND p.pose_rank = r.pose_rank
                """
                parameters = [value for key in part for value in key[1:]]
                for record in db._conn.execute(sql, parameters):
                    key = (2, record["receptor_id"], record["ligand_id"],
                           record["engine"], int(record["pose_rank"]))
                    found[key] = int(record["pose_db_id"])
    return found


def _indices(value: Any) -> str:
    if value is None or (type(value) in (list, tuple) and not value):
        return "[]"
    # _tail is reached only after the complete public input tree passed
    # _plain. Reusing the encoder preserves json_dumps_list's exact defaults,
    # whitespace and tuple-as-array encoding without another list copy.
    if type(value) in (list, tuple):
        if _native_indices is not None:
            encoded = _native_indices(value)
            if encoded is not None:
                return encoded
        return _JSON_ENCODER.encode(value)
    return json_dumps_list(value)


def _metadata(value: Any) -> str:
    if value is None or (type(value) is dict and not value):
        return "{}"
    # These exact ordinary payloads dominate summary/detailed imports; the
    # spelling and whitespace equal json_dumps's existing encoding.
    if type(value) is dict and len(value) == 1:
        source = value.get("source_format")
        if source == "summary":
            return '{"source_format": "summary"}'
        if source == "detailed":
            return '{"source_format": "detailed"}'
    # Validated exact dictionaries need neither pandas missing-value probing
    # nor a shallow dict copy. Custom public objects use the scalar writer.
    if type(value) is dict:
        return _JSON_ENCODER.encode(value)
    return json_dumps(value)


def _tail(db: Any, row: Mapping[str, Any], parse: Any, *, payload: bool = False) -> tuple:
    """Prepare the fourteen non-pose SQL parameters without lossy coercions."""
    residue = row.get("residue_id")
    if payload:
        name, number, chain = parse(residue)
        interaction_type = row["interaction_type"]
    else:
        residue = residue if type(residue) is str else db._norm_value(residue)
        name, number, chain = row.get("residue_name"), row.get("residue_number"), row.get("chain_id")
        if residue is not None:
            parsed_name, parsed_number, parsed_chain = parse(str(residue))
            name = name or parsed_name
            number = number if number is not None else parsed_number
            chain = chain or parsed_chain
        else:
            residue = compose_residue_id(name, number, chain)
        interaction_type = str(row["interaction_type"])
    return (
        interaction_type, chain, name, number, residue, row.get("ligand_residue"),
        int(row.get("occurrence_index", 0)),
        _indices(row.get("ligand_atom_indices")),
        _indices(row.get("protein_atom_indices")),
        _indices(row.get("ligand_parent_atom_indices")),
        _indices(row.get("protein_parent_atom_indices")),
        row.get("distance"), row.get("angle"), _metadata(row.get("metadata")),
    )


def _prepared_bytes(selector: tuple, tail: tuple) -> int:
    # Conservatively include the Python tuple/string storage, not merely JSON
    # character counts. Shared strings are counted again, making this an upper
    # bound for ordinary records. Input records themselves are caller-owned.
    return (getsizeof(selector) + sum(getsizeof(v) for v in selector)
            + getsizeof(tail) + sum(getsizeof(v) for v in tail) + 128)


def _scalar_rows(db: Any, records: Any, replace: bool) -> None:
    for record in records:
        db._add_interaction_unchecked(replace=replace, **dict(record))


def _flush_rows(db: Any, pending: list, replace: bool) -> None:
    if not pending:
        return
    try:
        resolved = _resolve(db, (item[1] for item in pending))
    except (OverflowError, sqlite3.ProgrammingError):
        # A bad SQL selector (e.g. an out-of-range integer) must not mask an
        # earlier row's duplicate/constraint error.
        _scalar_rows(db, (item[0] for item in pending), replace)
        return
    if any(selector not in resolved for _, selector, _ in pending):
        _scalar_rows(db, (item[0] for item in pending), replace)
        return
    sql = _INSERT_SQL + (db._interaction_upsert_suffix() if replace else "")
    db._conn.executemany(sql, ((resolved[key], *tail) for _, key, tail in pending))


def insert_rows(db: Any, rows: Any, replace: bool = False) -> None:
    """Insert concrete rows in bounded batches; retain ordered iterator writes."""
    if type(rows) not in (list, tuple):
        _scalar_rows(db, rows, replace)
        return
    parse = lru_cache(maxsize=RESIDUE_CACHE_SIZE)(parse_residue_id)
    pending: list = []
    byte_count = 0
    for row in rows:
        if not _safe_row(row):
            _flush_rows(db, pending, replace)
            pending.clear()
            byte_count = 0
            db._add_interaction_unchecked(replace=replace, **dict(row))
            continue
        try:
            selector = _selector(db, row)
            tail = _tail(db, row, parse)
        except Exception:
            _flush_rows(db, pending, replace)
            pending.clear()
            byte_count = 0
            # Re-run only the uninserted failing row in its original validation
            # order (pose resolution precedes residue/JSON conversion).
            db._add_interaction_unchecked(replace=replace, **dict(row))
            continue
        size = _prepared_bytes(selector, tail)
        if pending and (len(pending) >= EVENT_BATCH_SIZE or byte_count + size > MAX_PREPARED_BYTES):
            _flush_rows(db, pending, replace)
            pending.clear()
            byte_count = 0
        pending.append((row, selector, tail))
        byte_count += size
        if size > MAX_PREPARED_BYTES:
            _flush_rows(db, pending, replace)
            pending.clear()
            byte_count = 0
    _flush_rows(db, pending, replace)


def _payload_parameters(pose_db_id: int, row: Mapping[str, Any]) -> tuple:
    """Convert one flattened payload row exactly as the ordered scalar API.

    Keep the existing serializers, including json_dumps's shallow dictionary
    snapshot and default=str callbacks. No graph scan or serialization cache
    runs before these conversions, which may inspect or modify the connection.
    """
    residue_name, residue_number, chain_id = parse_residue_id(row.get("residue_id"))
    return (
        pose_db_id,
        row["interaction_type"],
        chain_id,
        residue_name,
        residue_number,
        row.get("residue_id"),
        row.get("ligand_residue"),
        int(row.get("occurrence_index", 0)),
        json_dumps_list(row.get("ligand_atom_indices")),
        json_dumps_list(row.get("protein_atom_indices")),
        json_dumps_list(row.get("ligand_parent_atom_indices")),
        json_dumps_list(row.get("protein_parent_atom_indices")),
        row.get("distance"),
        row.get("angle"),
        json_dumps(row.get("metadata")),
    )


def _payload_parameter_rows(pose_db_id: int, rows: Any, parse: Any = None):
    """Prepare each next event only after executemany wrote the previous one."""
    if parse is None:
        parse = lru_cache(maxsize=RESIDUE_CACHE_SIZE)(parse_residue_id)
    for row in rows:
        # Inspect only this event, after the preceding SQL write. The compiled
        # guard invokes no user code; custom values retain the exact original
        # conversion/snapshot path. Cache only immutable ordinary residue IDs.
        if (_native_plain is not None and type(row) is dict and _plain(row)
                and type(row.get("residue_id")) in (str, type(None))):
            yield (pose_db_id, *_tail(None, row, parse, payload=True))
        else:
            yield _payload_parameters(pose_db_id, row)


def upsert_payload(db: Any, interactions_by_pose: Any, replace: bool = True) -> None:
    """Stream one pose's events in scalar order inside the public savepoint.

    Resolution, optional deletion and flattening remain per-pose and ordered.
    Only SQL parameter tuples are streamed: the existing per-pose flattening
    list is unchanged. All events upsert; replace controls the preceding clear.
    Custom outer mappings/keys retain the scalar compatibility route. Nested
    mappings and value conversions run at their original positions. The native
    guard inspects only the current flattened event, never future conversions.
    """
    if (type(interactions_by_pose) is not dict
            or not all(type(key) in _PLAIN_SCALARS for key in interactions_by_pose)):
        db._upsert_interaction_payload_scalar(interactions_by_pose, replace=replace)
        return
    sql = _INSERT_SQL + db._interaction_upsert_suffix()
    parse = lru_cache(maxsize=RESIDUE_CACHE_SIZE)(parse_residue_id)
    for pose_id, payload in interactions_by_pose.items():
        resolved_pose_db_id = db._resolve_pose_db_id(pose_id=str(pose_id))
        if replace:
            db._conn.execute(
                "DELETE FROM interactions WHERE pose_db_id = ?", (resolved_pose_db_id,),
            )
        if payload is None:
            continue
        if not isinstance(payload, Mapping):
            raise TypeError(
                "Each interaction payload must be a mapping or None. "
                f"Pose {pose_id!r} has type {type(payload).__name__}."
            )
        rows = db._flatten_one_pose_interaction_payload(payload)
        if not rows:
            continue
        prepared = _payload_parameter_rows(resolved_pose_db_id, rows, parse)
        # sqlite3 prepares an executemany statement before asking its iterator
        # for the first tuple. The scalar API converts that tuple first, so
        # prefetch it to preserve conversion-vs-SQL-preparation error ordering.
        try:
            first = next(prepared)
        except StopIteration:
            continue
        parameters = chain((first,), prepared)
        del first  # Do not retain the first tuple while preparing later events.
        db._conn.executemany(sql, parameters)
