"""Import contracts, plus optional differential checks against a frozen package.

Set PRODOCK_BASELINE_PACKAGE to the frozen package directory (or its parent)
to enable the differential cases. The baseline package is loaded under an
independent module name without replacing the package under test. Run these
chemical/database checks in the project's Slurm validation environment.
"""

from __future__ import annotations

from collections import UserDict
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import struct
import sys
import warnings

import pandas as pd
import pytest
from rdkit import Chem

from prodock.database import PoseDatabase


@pytest.fixture(autouse=True)
def small_batches(monkeypatch):
    """Make ordinary examples cross several internal chunk boundaries."""
    poses = importlib.import_module("prodock.database._bulk_poses")
    events = importlib.import_module("prodock.database._bulk_interactions")
    monkeypatch.setattr(poses, "POSE_BATCH_SIZE", 2)
    monkeypatch.setattr(events, "EVENT_BATCH_SIZE", 3)
    monkeypatch.setattr(poses, "MAX_PREPARED_BYTES", 4096)
    monkeypatch.setattr(events, "MAX_PREPARED_BYTES", 4096)


@pytest.fixture
def db(tmp_path):
    with PoseDatabase(tmp_path / "current.sqlite") as database:
        yield database


@pytest.fixture(scope="module")
def baseline_class():
    root = os.environ.get("PRODOCK_BASELINE_PACKAGE")
    if not root:
        pytest.skip("Set PRODOCK_BASELINE_PACKAGE for frozen-baseline comparisons")
    root = Path(root)
    candidates = [root / "prodock/database/pose_db.py", root / "database/pose_db.py"]
    source = next((path for path in candidates if path.is_file()), None)
    assert source is not None, f"No frozen pose_db.py under {root}"
    spec = importlib.util.spec_from_file_location(
        "_baseline_database",
        source.parent / "__init__.py",
        submodule_search_locations=[str(source.parent)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.PoseDatabase


def molecule():
    mol = Chem.MolFromSmiles("N[C@@H](C)C(=O)O")
    mol.SetProp("_Name", "stereo-pose")
    mol.SetProp("source", "deterministic regression fixture")
    mol.SetIntProp("integer", 7)
    mol.SetDoubleProp("floating", 3.125)
    mol.SetBoolProp("boolean", True)
    mol.GetAtomWithIdx(1).SetProp("atom_evidence", "central")
    mol.GetBondWithIdx(0).SetDoubleProp("bond_evidence", 2.5)
    for conformer_id in (4, 9):
        conf = Chem.Conformer(mol.GetNumAtoms())
        conf.SetId(conformer_id)
        conf.SetBoolProp("geometry_evidence", True)
        for atom in range(mol.GetNumAtoms()):
            conf.SetAtomPosition(atom, (atom * 0.1731, conformer_id * 0.1234567, -atom * 0.314159))
        mol.AddConformer(conf, assignId=False)
    return mol


def pose(index, **changes):
    row = dict(
        receptor_id="R",
        ligand_id=f"L{index}",
        engine="vina",
        pose_rank=1,
        pose_id=f"P{index}",
        affinity=-7.0 - index / 10,
        mol=molecule(),
        score_data={"raw": [index, 0.125]},
        score_metadata={"units": "kcal/mol"},
    )
    row.update(changes)
    return row


def event(index, **changes):
    row = dict(
        pose_id="P0",
        interaction_type="HBDonor",
        residue_id="ASP-2.A",
        occurrence_index=index,
        ligand_residue="LIG1",
        distance=2.5 + index / 10,
        angle=140.125,
        ligand_atom_indices=[2, 1],
        protein_atom_indices=[8],
        ligand_parent_atom_indices=[102, 101],
        protein_parent_atom_indices=[208],
        metadata={"evidence": {"ordinal": index}},
    )
    row.update(changes)
    return row


def sql_rows(db, table):
    return [dict(row) for row in db.connection.execute(f"SELECT * FROM {table}")]


def scientific_snapshot(db):
    """Compare every stored payload, using scientific keys instead of new IDs.

    AUTOINCREMENT gaps caused by old conflict inserts and wall-clock creation
    times are not scientific payloads. Existing-ID/timestamp retention is
    checked separately below. Interaction list order remains significant.
    """
    poses = sql_rows(db, "poses")
    identities = {
        row["pose_db_id"]: (row["receptor_id"], row["ligand_id"], row["engine"], row["pose_rank"]) for row in poses
    }
    result = {}
    for table in ("receptors", "ligands", "engines", "runs", "poses", "pose_scores", "interactions"):
        rows = sql_rows(db, table)
        for row in rows:
            row.pop("created_at", None)
            row.pop("interaction_id", None)
            if "pose_db_id" in row:
                row["pose_key"] = identities[row.pop("pose_db_id")]
        if table != "interactions":
            rows.sort(key=repr)
        result[table] = rows
    return result


def assert_integrity(db):
    assert db.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert list(db.connection.execute("PRAGMA foreign_key_check")) == []
    assert db.connection.execute("PRAGMA user_version").fetchone()[0] == 2


@pytest.mark.parametrize("replace", [False, True])
def test_optional_ids_and_dataframe_missing_values(db, replace):
    rows = [pose(i) for i in range(7)]
    for row, missing in zip(rows, [None, float("nan"), pd.NA, "", "  "]):
        row["pose_id"] = missing
        row["affinity"] = float("nan")
    rows[5].pop("pose_id")
    rows[6]["pose_id"] = "  kept  "
    rows[0].update(pose_metadata={}, metadata={"fallback": "kept"})
    frame = pd.DataFrame(rows)
    assert db.insert_dataframe(frame, replace=replace) is None
    stored = sql_rows(db, "poses")
    assert [row["pose_id"] for row in stored] == [None] * 6 + ["kept"]
    scores = sql_rows(db, "pose_scores")
    assert [row["affinity"] for row in scores[:5]] == [None] * 5
    assert json.loads(stored[0]["metadata_json"]) == {"fallback": "kept"}
    assert_integrity(db)


def test_dataframe_duplicate_columns_keep_last_column(db):
    row = pose(0)
    keys = list(row)
    frame = pd.DataFrame([[row[key] for key in keys] + [-10.25]], columns=keys + ["affinity"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        db.insert_dataframe(frame)
    assert db.get_pose(pose_id="P0").affinity == -10.25


@pytest.mark.parametrize("replace", [False, True])
def test_reference_metadata_is_first_insert_and_typed_fields_are_latest(db, replace):
    rows = [pose(i, ligand_id="shared", pose_rank=i + 1) for i in range(7)]
    rows[0].update(
        ligand_metadata={"origin": "first", "inchikey": "FIRST", "smiles": "OCC"},
        receptor_metadata={"origin": "first", "pdb_id": "PDB1", "receptor_name": "first"},
        engine_metadata={"origin": "first"},
    )
    rows[4].update(
        ligand_metadata={"origin": "later", "inchikey": "LATER"},
        receptor_metadata={"origin": "later", "pdb_id": "PDB2", "receptor_name": None},
        engine_metadata={"origin": "later"},
    )
    rows[-1]["mol"] = Chem.MolFromSmiles("CCN")
    db.insert_many(rows, replace=replace)
    ligand = sql_rows(db, "ligands")[0]
    receptor = sql_rows(db, "receptors")[0]
    assert json.loads(ligand["metadata_json"])["origin"] == "first"
    assert ligand["smiles"] == "CCN" and ligand["inchikey"] == "LATER"
    assert json.loads(receptor["metadata_json"])["origin"] == "first"
    assert receptor["pdb_id"] == "PDB2" and receptor["receptor_name"] == "first"
    assert json.loads(sql_rows(db, "engines")[0]["metadata_json"]) == {"origin": "first"}
    assert Chem.MolToSmiles(db.get_pose(pose_id="P0", include_mol=True).mol) != "CCN"
    assert Chem.MolToSmiles(db.get_pose(pose_id="P6", include_mol=True).mol) == "CCN"


def test_identity_priority_rekeys_repeated_updates_and_creation_time(db):
    db.insert_many([pose(0), pose(1)])
    initial = {row["pose_id"]: row for row in sql_rows(db, "poses")}
    changes = [
        pose(0, ligand_id="moved", pose_rank=3, affinity=-9.0),
        pose(2),
        pose(3),
        pose(4),
        pose(0, ligand_id="moved", pose_rank=3, pose_id=None, affinity=-10.0),
        pose(0, ligand_id="moved", pose_rank=3, pose_id="renamed", affinity=-11.0),
    ]
    db.insert_many(changes)
    current = db.connection.execute("SELECT * FROM poses WHERE pose_id='renamed'").fetchone()
    assert current["pose_db_id"] == initial["P0"]["pose_db_id"]
    assert current["created_at"] == initial["P0"]["created_at"]
    assert db.get_pose(pose_id="P0") is None
    assert db.get_pose(pose_id="renamed").affinity == -11.0
    assert db.query_scores(pose_id="renamed")[0].pose_rank == 3
    assert db.count_poses() == 5
    assert_integrity(db)


@pytest.mark.parametrize("duplicate", ["external", "logical", "crossed"])
def test_conflicts_after_prior_chunks_roll_back_entire_call(db, duplicate):
    db.insert_many([pose(0), pose(1)])
    before = scientific_snapshot(db)
    rows = [pose(i) for i in range(2, 8)]
    if duplicate == "external":
        rows.append(pose(20, pose_id="P0"))
    elif duplicate == "logical":
        rows.append(pose(0, pose_id="different"))
    else:
        rows.append(pose(1, pose_id="P0"))
    with pytest.raises(sqlite3.IntegrityError):
        db.insert_many(rows, replace=duplicate == "crossed")
    assert scientific_snapshot(db) == before
    assert not db.connection.in_transaction


def test_strict_duplicates_spanning_chunks_are_not_deduplicated(db):
    rows = [pose(i) for i in range(7)] + [pose(0, affinity=-20)]
    with pytest.raises(sqlite3.IntegrityError):
        db.insert_many(rows, replace=False)
    assert db.count_poses() == 0
    assert sql_rows(db, "ligands") == []


def test_active_run_stamping_and_retention(db):
    first = db.create_run(name="first", config={"seed": 1})
    db.insert_many([pose(i) for i in range(5)])
    db.active_run_id = None
    db.insert_many([pose(i, affinity=-9) for i in range(5)])
    assert {row["run_id"] for row in sql_rows(db, "poses")} == {first}
    second = db.create_run(name="second", config={"seed": 2})
    db.insert_many([pose(i, affinity=-10) for i in range(5)])
    assert {row["run_id"] for row in sql_rows(db, "poses")} == {second}


def test_reference_nan_typed_values_do_not_erase_existing_values(db):
    rows = [pose(i, ligand_id="shared", pose_rank=i + 1) for i in range(5)]
    rows[0].update(
        ligand_metadata={"inchikey": "KEEP"}, receptor_metadata={"pdb_id": "KEEP", "receptor_name": "keep name"}
    )
    rows[-1].update(
        ligand_metadata={"inchikey": float("nan")},
        receptor_metadata={"pdb_id": float("nan"), "receptor_name": float("nan")},
    )
    db.insert_many(rows)
    assert sql_rows(db, "ligands")[0]["inchikey"] == "KEEP"
    receptor = sql_rows(db, "receptors")[0]
    assert receptor["pdb_id"] == "KEEP" and receptor["receptor_name"] == "keep name"


@pytest.mark.parametrize("operation", ["poses", "events"])
@pytest.mark.parametrize("exception", [ValueError, KeyboardInterrupt])
def test_failures_and_interrupts_after_multiple_chunks_are_atomic(db, operation, exception):
    db.insert_many([pose(0)])
    before = scientific_snapshot(db)

    class FailDuringNormalization:
        def __int__(self):
            raise exception("controlled failure after several prepared chunks")

    with pytest.raises(exception):
        if operation == "poses":
            rows = [pose(i) for i in range(1, 8)]
            rows.append(pose(8, pose_rank=FailDuringNormalization()))
            db.insert_many(rows)
        else:
            rows = [event(i) for i in range(8)]
            rows.append(event(8, occurrence_index=FailDuringNormalization()))
            db.insert_interactions(rows)
    assert scientific_snapshot(db) == before
    assert not db.connection.in_transaction
    assert_integrity(db)


@pytest.mark.parametrize("commit", [False, True])
def test_caller_transaction_survives_caught_failure_and_continuation(db, commit):
    db.insert_many([pose(0)])
    db.connection.execute("BEGIN")
    db.insert_many([pose(1)])
    with pytest.raises(ValueError):
        db.insert_many([pose(i) for i in range(2, 8)] + [pose(8, pose_rank=0)])
    assert db.connection.in_transaction
    assert db.count_poses() == 2
    db.insert_many([pose(9)])
    db.insert_interactions([event(0, pose_id="P9")])
    (db.connection.commit if commit else db.connection.rollback)()
    assert db.count_poses() == (3 if commit else 1)
    assert len(sql_rows(db, "interactions")) == (1 if commit else 0)
    assert_integrity(db)


def test_pose_generator_observes_prior_pose_and_score_before_next_yield(db):
    def rows():
        for index in range(6):
            if index:
                assert db.get_pose(pose_id=f"P{index - 1}").affinity == -7 - (index - 1) / 10
                assert db.connection.execute("SELECT COUNT(*) FROM pose_scores").fetchone()[0] == index
            yield pose(index)

    db.insert_many(rows())
    assert db.count_poses() == 6


def test_custom_mapping_rows_are_consumed_after_prior_write(db):
    class ObservingRow(UserDict):
        def __getitem__(self, key):
            if key == "receptor_id":
                assert db.get_pose(pose_id="P0") is not None
            return super().__getitem__(key)

    db.insert_many([pose(0), ObservingRow(pose(1))])
    assert db.count_poses() == 2


@pytest.mark.parametrize("exception", [RuntimeError, KeyboardInterrupt])
def test_iterator_exception_rolls_back_prior_writes(db, exception):
    def rows():
        for index in range(6):
            yield pose(index)
        assert db.count_poses() == 6
        raise exception("iterator failed after yielding six rows")

    with pytest.raises(exception):
        db.insert_many(rows())
    assert db.count_poses() == 0 and sql_rows(db, "ligands") == []


def test_interaction_generator_re_resolves_modified_external_id(db):
    db.insert_many([pose(0), pose(1)])
    first_id, second_id = [row["pose_db_id"] for row in sql_rows(db, "poses")]

    def rows():
        yield event(0)
        assert len(sql_rows(db, "interactions")) == 1
        db.connection.execute("UPDATE poses SET pose_id='old' WHERE pose_db_id=?", (first_id,))
        db.connection.execute("UPDATE poses SET pose_id='P0' WHERE pose_db_id=?", (second_id,))
        yield event(1)

    db.insert_interactions(rows())
    assert [row["pose_db_id"] for row in sql_rows(db, "interactions")] == [first_id, second_id]


def test_interaction_generator_deletion_is_not_hidden_by_cache_and_rolls_back(db):
    db.insert_many([pose(0)])
    before = scientific_snapshot(db)

    def rows():
        yield event(0)
        db.connection.execute("DELETE FROM poses WHERE pose_id='P0'")
        yield event(1)

    with pytest.raises(KeyError):
        db.insert_interactions(rows())
    assert scientific_snapshot(db) == before


def test_custom_interaction_mapping_observes_prior_events_and_re_resolves(db):
    db.insert_many([pose(0), pose(1)])
    first_id, second_id = [row["pose_db_id"] for row in sql_rows(db, "poses")]

    class MovingRow(UserDict):
        moved = False

        def __getitem__(self, key):
            if not self.moved:
                assert len(sql_rows(db, "interactions")) == 1
                db.connection.execute("UPDATE poses SET pose_id='old' WHERE pose_db_id=?", (first_id,))
                db.connection.execute("UPDATE poses SET pose_id='P0' WHERE pose_db_id=?", (second_id,))
                self.moved = True
            return super().__getitem__(key)

    db.insert_interactions([event(0), MovingRow(event(1))])
    assert [row["pose_db_id"] for row in sql_rows(db, "interactions")] == [first_id, second_id]


@pytest.mark.parametrize("replace", [False, True])
def test_interaction_selectors_occurrences_null_residues_and_geometry(db, replace):
    db.insert_many([pose(0), pose(1)])
    internal = sql_rows(db, "poses")[0]["pose_db_id"]
    rows = [event(i) for i in range(7)]
    rows[0].update(pose_db_id=internal, pose_id="ignored-invalid-id")
    rows[1].pop("pose_id")
    rows[1].update(receptor_id="R", ligand_id="L0", engine="vina", pose_rank=1)
    rows += [event(0, residue_id=None, distance=1.25), event(0, residue_id=None, distance=1.75)]
    db.insert_interactions(rows, replace=replace)
    stored = sql_rows(db, "interactions")
    assert len(stored) == 9
    assert [row["occurrence_index"] for row in stored[:7]] == list(range(7))
    assert [row["residue_id"] for row in stored[-2:]] == [None, None]
    assert [row["distance"] for row in stored[-2:]] == [1.25, 1.75]
    assert (stored[0]["residue_name"], stored[0]["residue_number"], stored[0]["chain_id"]) == ("ASP", -2, "A")
    assert json.loads(stored[0]["ligand_atom_indices_json"]) == [2, 1]
    assert json.loads(stored[0]["protein_parent_atom_indices_json"]) == [208]
    assert stored[0]["angle"] == 140.125
    assert_integrity(db)


def test_interaction_strict_duplicate_rolls_back_and_upsert_updates(db):
    db.insert_many([pose(0)])
    db.insert_interactions([event(0)])
    before = scientific_snapshot(db)
    with pytest.raises(sqlite3.IntegrityError):
        db.insert_interactions([event(i) for i in range(1, 8)] + [event(0)])
    assert scientific_snapshot(db) == before
    db.insert_interactions([event(i) for i in range(1, 8)] + [event(0, distance=1.125)], replace=True)
    stored = sql_rows(db, "interactions")
    assert len(stored) == 8 and stored[0]["distance"] == 1.125


@pytest.mark.parametrize(
    "selector,exception",
    [
        ({"pose_db_id": 999999}, KeyError),
        ({"pose_id": "unknown"}, KeyError),
        ({"receptor_id": "R", "ligand_id": "missing", "engine": "vina", "pose_rank": 1}, KeyError),
        ({"receptor_id": "R"}, ValueError),
    ],
)
def test_invalid_interaction_selector_rolls_back_prior_chunks(db, selector, exception):
    db.insert_many([pose(0)])
    invalid = event(8)
    invalid.pop("pose_id")
    invalid.update(selector)
    with pytest.raises(exception):
        db.insert_interactions([event(i) for i in range(8)] + [invalid])
    assert sql_rows(db, "interactions") == []


def test_oversized_single_interaction_retains_full_payload(db):
    db.insert_many([pose(0)])
    payload = {"large_evidence": "geometry" * 8192}
    db.insert_interactions([event(i) for i in range(4)] + [event(4, metadata=payload), event(5)])
    rows = sql_rows(db, "interactions")
    assert len(rows) == 6
    assert json.loads(rows[4]["metadata_json"]) == payload


@pytest.mark.parametrize("empty", [None, {}, {"Hydrophobic": []}])
@pytest.mark.parametrize("replace", [False, True])
def test_payload_empty_clears_only_when_replacing(db, empty, replace):
    db.insert_many([pose(0), pose(1)])
    db.insert_interactions([event(i) for i in range(7)] + [event(0, pose_id="P1")])
    db.upsert_interaction_payload({"P0": empty}, replace=replace)
    assert len(sql_rows(db, "interactions")) == (1 if replace else 8)


def test_payload_append_updates_matches_preserves_other_events_and_extra_fields(db):
    db.insert_many([pose(0)])
    db.insert_interactions([event(0), event(9)])
    details = [
        dict(
            distance=2.0 + i,
            angle=130 + i,
            indices={"ligand": [i], "protein": [20 + i]},
            parent_indices={"ligand": [100 + i], "protein": [200 + i]},
            custom_field={"ordinal": i},
        )
        for i in range(7)
    ]
    db.upsert_interaction_payload({"P0": {"HBDonor": {"ASP-2.A": details}}}, replace=False)
    stored = sql_rows(db, "interactions")
    assert len(stored) == 8
    matched = next(row for row in stored if row["occurrence_index"] == 0)
    assert matched["distance"] == 2.0
    assert json.loads(matched["metadata_json"])["extra_fields"] == {"custom_field": {"ordinal": 0}}
    assert json.loads(matched["protein_parent_atom_indices_json"]) == [200]
    assert next(row for row in stored if row["occurrence_index"] == 9)["distance"] == 3.4


def test_payload_failure_restores_deletes_and_prior_chunks(db):
    db.insert_many([pose(i) for i in range(7)])
    db.insert_interactions([event(0, pose_id=f"P{i}") for i in range(7)])
    before = scientific_snapshot(db)
    payload = {f"P{i}": {"Hydrophobic": [f"LEU{j}.A" for j in range(7)]} for i in range(7)}
    payload["missing"] = {}
    with pytest.raises(KeyError):
        db.upsert_interaction_payload(payload)
    assert scientific_snapshot(db) == before


def test_dataframe_and_payload_form_one_atomic_operation(db):
    before = scientific_snapshot(db)
    rows = [pose(i) for i in range(7)]
    payload = {f"P{i}": {"Hydrophobic": ["LEU23.A"]} for i in range(7)}
    payload["missing"] = {}
    with pytest.raises(KeyError):
        db.insert_dataframe(pd.DataFrame(rows), interactions_by_pose=payload)
    assert scientific_snapshot(db) == before


@pytest.mark.parametrize("compressed", [False, True])
def test_molecular_payload_reopen_preserves_properties_stereo_and_conformers(tmp_path, compressed):
    path = tmp_path / "molecules.sqlite"
    rows = [pose(i) for i in range(7)]
    # A single record exceeds the prepared-byte limit and must still be stored.
    rows[3]["mol"].SetProp("large_property", "evidence" * 4096)
    rows[3]["pose_metadata"] = {"large_source": "evidence" * 4096}
    with PoseDatabase(path, compress_mol=compressed) as database:
        database.insert_many(rows)
        assert {row["mol_is_compressed"] for row in sql_rows(database, "poses")} == {int(compressed)}
    with PoseDatabase(path, create=False) as database:
        for source in rows:
            restored = database.get_pose(pose_id=source["pose_id"], include_mol=True).mol
            original = source["mol"]
            assert Chem.MolToSmiles(restored) == Chem.MolToSmiles(original)
            assert restored.GetIntProp("integer") == 7
            assert restored.GetBoolProp("boolean") is True
            assert restored.GetDoubleProp("floating") == 3.125
            assert restored.GetProp("source") == original.GetProp("source")
            assert restored.GetAtomWithIdx(1).GetProp("atom_evidence") == "central"
            assert restored.GetBondWithIdx(0).GetDoubleProp("bond_evidence") == 2.5
            assert [conf.GetId() for conf in restored.GetConformers()] == [4, 9]
            for old, new in zip(original.GetConformers(), restored.GetConformers()):
                assert new.GetBoolProp("geometry_evidence") is True
                for atom in range(original.GetNumAtoms()):
                    for actual, expected in zip(new.GetAtomPosition(atom), old.GetAtomPosition(atom)):
                        assert actual == struct.unpack("f", struct.pack("f", expected))[0]
            if source["pose_id"] == "P3":
                assert restored.GetProp("large_property") == "evidence" * 4096
                assert database.get_pose(pose_id="P3").pose_metadata == rows[3]["pose_metadata"]
        assert_integrity(database)


def exercise_differential(database):
    database.create_run(name="source", config={"seed": 42}, prodock_version="frozen")
    rows = [pose(i, ligand_id="shared", pose_rank=i + 1) for i in range(7)]
    rows[0]["ligand_metadata"] = {"source": "first", "smiles": "OCC", "inchikey": "A"}
    rows[4]["ligand_metadata"] = {"source": "later", "inchikey": "B"}
    database.insert_dataframe(pd.DataFrame(rows), replace=False)
    database.insert_many(
        [
            pose(0, ligand_id="moved", pose_rank=3, affinity=-10),
            pose(8),
            pose(9),
            pose(0, ligand_id="moved", pose_rank=3, pose_id=None, affinity=-11),
        ]
    )
    database.insert_interactions([event(i) for i in range(7)] + [event(0, residue_id=None)] * 2)
    database.upsert_interaction_payload(
        {
            "P0": {
                "HBDonor": {
                    "ASP-2.A": [
                        {
                            "distance": 1.5 + i,
                            "angle": 135.5,
                            "indices": {"ligand": [1, 2]},
                            "parent_indices": {"protein": [99]},
                            "novel_evidence": i,
                        }
                        for i in range(5)
                    ]
                }
            },
            "P1": {"Hydrophobic": ["LEU2.A", "VAL3.B"]},
        },
        replace=False,
    )
    database.upsert_interaction_payload({"P1": None})
    before = scientific_snapshot(database)
    with pytest.raises(sqlite3.IntegrityError):
        database.insert_many([pose(i) for i in range(10, 17)] + [pose(8)], replace=False)
    assert scientific_snapshot(database) == before
    assert_integrity(database)


@pytest.mark.parametrize("compressed", [False, True])
def test_frozen_baseline_payloads_queries_and_reopen_are_identical(tmp_path, baseline_class, compressed):
    snapshots = []
    answers = []
    for name, cls in (("baseline", baseline_class), ("current", PoseDatabase)):
        path = tmp_path / f"{name}.sqlite"
        with cls(path, compress_mol=compressed) as database:
            exercise_differential(database)
        with cls(path, create=False, compress_mol=compressed) as database:
            snapshots.append(scientific_snapshot(database))
            answers.append(
                (
                    database.get_interaction_summary(),
                    database.get_interaction_details(),
                    database.interaction_fingerprint(mode="count", index_by="pose_id").to_dict(),
                    database.list_receptors(),
                    database.list_ligands(),
                    database.list_engines(),
                )
            )
            assert_integrity(database)
    assert snapshots[0] == snapshots[1]
    assert answers[0] == answers[1]


def test_candidate_appends_and_updates_frozen_version_two_database(tmp_path, baseline_class):
    path = tmp_path / "existing-v2.sqlite"
    with baseline_class(path) as database:
        database.insert_many([pose(i) for i in range(5)])
        database.insert_interactions([event(i) for i in range(5)])
        originals = {row["pose_id"]: row["pose_db_id"] for row in sql_rows(database, "poses")}
    with PoseDatabase(path, create=False) as database:
        database.insert_dataframe(pd.DataFrame([pose(i, affinity=-10) for i in range(5)]))
        database.insert_many([pose(i) for i in range(5, 9)], replace=False)
        database.upsert_interaction_payload({"P1": {"Hydrophobic": ["LEU23.A"]}})
        assert database.count_poses() == 9
        for external_id, internal_id in originals.items():
            restored = database.get_pose(pose_id=external_id)
            assert restored.pose_db_id == internal_id and restored.affinity == -10
        assert len(sql_rows(database, "interactions")) == 6
        assert_integrity(database)


@pytest.mark.parametrize("case", ["affinity_overflow", "late_rank_overflow", "invalid_run"])
def test_prepared_chunk_preserves_first_error(tmp_path, baseline_class, monkeypatch, case):
    from prodock.database import _bulk_poses

    monkeypatch.setattr(_bulk_poses, "POSE_BATCH_SIZE", 32)
    results = []
    for index, cls in enumerate([baseline_class, PoseDatabase]):
        with cls(tmp_path / f"error-order-{index}.db") as database:
            rows = [pose(0), pose(1)]
            if case == "affinity_overflow":
                rows[0]["affinity"] = 2**100
                rows[1]["mol"] = None
            elif case == "late_rank_overflow":
                rows[0]["mol"] = None
                rows[1]["pose_rank"] = 2**100
            else:
                database._active_run_id = 999
                rows[1]["mol"] = None
            with pytest.raises(Exception) as error:
                database.insert_many(rows, replace=False)
            results.append(type(error.value))
            assert database.count_poses() == 0
            assert list(database.connection.execute("SELECT * FROM ligands")) == []
    assert results[0] is results[1]


def test_sqlite_cancellation_during_later_pose_lookup_rolls_back_public_call(db, monkeypatch):
    """A one-shot cancellation must propagate even when a retry would succeed."""
    from prodock.database import _bulk_poses

    monkeypatch.setattr(_bulk_poses, "POSE_BATCH_SIZE", 2)
    monkeypatch.setattr(_bulk_poses, "MAX_PREPARED_BYTES", 64 * 1024**2)
    db.insert_many([pose(99)], replace=False)
    before = scientific_snapshot(db)
    state = {"lookups": 0, "armed": False, "interrupted": False}

    def trace(sql):
        # The first chunk resolves keys before and after writing. Interrupt
        # the next chunk's SELECT after those earlier writes have completed.
        if "WITH wanted(" in sql:
            state["lookups"] += 1
            if state["lookups"] == 3:
                state["armed"] = True

    def progress():
        if state["armed"] and not state["interrupted"]:
            state["interrupted"] = True
            return 1
        return 0

    db.connection.set_trace_callback(trace)
    db.connection.set_progress_handler(progress, 1)
    try:
        with pytest.raises(sqlite3.OperationalError, match="interrupted"):
            db.insert_many([pose(index) for index in range(6)], replace=False)
    finally:
        db.connection.set_progress_handler(None, 0)
        db.connection.set_trace_callback(None)

    assert state["interrupted"]
    assert scientific_snapshot(db) == before
    # A failed public operation leaves the connection available to the caller.
    db.insert_many([pose(100)], replace=False)
    assert db.count_poses() == 2
    assert_integrity(db)


@pytest.mark.parametrize("replace", [False, True])
def test_dataframe_object_missing_metadata_matches_baseline(tmp_path, baseline_class, replace):
    """to_dict's pd.NA boxing must precede the metadata fallback expression."""
    snapshots = []
    for label, cls in (("baseline", baseline_class), ("current", PoseDatabase)):
        frame = pd.DataFrame([pose(index) for index in range(3)])
        frame["pose_metadata"] = pd.Series(
            [pd.NA, None, {"direct": "kept"}],
            dtype=object,
        )
        frame["metadata"] = pd.Series(
            [{"fallback": 0}, {"fallback": 1}, {"fallback": "unused"}],
            dtype=object,
        )
        path = tmp_path / f"boxed-metadata-{label}.sqlite"
        with cls(path) as database:
            database.insert_dataframe(frame, replace=replace)
        with cls(path, create=False) as database:
            actual = [json.loads(row["metadata_json"]) for row in sql_rows(database, "poses")]
            assert actual == [{"fallback": 0}, {"fallback": 1}, {"direct": "kept"}]
            snapshots.append(scientific_snapshot(database))
            assert_integrity(database)
    assert snapshots[0] == snapshots[1]


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("dtype", [object, "Float32", "Int64"])
def test_dataframe_numeric_scalar_boxing_matches_baseline(tmp_path, baseline_class, replace, dtype):
    """Object/extension NumPy scalars keep the baseline SQLite REAL storage."""
    import numpy as np

    snapshots = []
    for label, cls in (("baseline", baseline_class), ("current", PoseDatabase)):
        frame = pd.DataFrame([pose(index) for index in range(3)])
        if dtype is object:
            values = [np.float32(-7.25), np.int64(-8), np.float64(-9.5)]
        elif dtype == "Float32":
            values = [-7.25, -8.0, pd.NA]
        else:
            values = [-7, -8, pd.NA]
        frame["affinity"] = pd.Series(values, dtype=dtype)
        # Force the object example to retain NumPy objects until import.
        if dtype is object:
            assert type(frame.loc[0, "affinity"]) is np.float32
            assert type(frame.loc[1, "affinity"]) is np.int64
        path = tmp_path / f"boxed-affinity-{label}.sqlite"
        with cls(path) as database:
            database.insert_dataframe(frame, replace=replace)
        with cls(path, create=False) as database:
            scores = database.connection.execute(
                "SELECT affinity, typeof(affinity) AS storage FROM pose_scores ORDER BY pose_db_id"
            ).fetchall()
            expected_types = ["real", "real", "real" if dtype is object else "null"]
            assert [row["storage"] for row in scores] == expected_types
            snapshots.append(scientific_snapshot(database))
            assert_integrity(database)
    assert snapshots[0] == snapshots[1]


@pytest.mark.parametrize("replace", [False, True])
def test_plain_pose_dict_custom_key_observes_prior_write(tmp_path, baseline_class, replace):
    """Ignored custom keys still retain row-ordered dictionary lookup effects."""
    snapshots = []
    for label, cls in (("baseline", baseline_class), ("current", PoseDatabase)):
        with cls(tmp_path / f"custom-key-{label}.sqlite") as database:
            observations = []

            class ObservingKey:
                def __hash__(self):
                    return hash("pose_id")

                def __eq__(self, other):
                    if type(other) is str and other == "pose_id":
                        prior_exists = database.get_pose(pose_id="P0") is not None
                        observations.append(prior_exists)
                        assert prior_exists, "The prior pose must be written before this lookup"
                    return False

            later = pose(1)
            later.pop("pose_id")
            later[ObservingKey()] = "ignored extra field"
            database.insert_many([pose(0), later], replace=replace)
            assert observations and all(observations)
            assert database.count_poses() == 2
            assert database.get_pose(ligand_id="L1").pose_id is None
            snapshots.append(scientific_snapshot(database))
            assert_integrity(database)
    assert snapshots[0] == snapshots[1]


@pytest.mark.parametrize("route", ["rows", "payload"])
def test_shared_interaction_graph_json_matches_frozen_baseline(tmp_path, baseline_class, route):
    """Shared arrays, tuples and non-ASCII evidence retain exact stored JSON."""
    snapshots = []
    for label, cls in (("baseline", baseline_class), ("current", PoseDatabase)):
        with cls(tmp_path / f"shared-json-{label}.sqlite") as database:
            database.insert_many([pose(0), pose(1)])
            atoms = [0, 1, 2]
            shared = {"atoms": atoms, "label": "Đặng — 🧪", "bytes": b"\x00\xff"}
            metadata = {
                "first": shared,
                "again": shared,
                "tuple": (1, True, None, float("nan"), 'é\nquoted"'),
                "keys": {False: "boolean", None: "missing", 1.5: "fraction"},
            }
            if route == "rows":
                database.insert_interactions(
                    [
                        event(index, ligand_atom_indices=atoms, protein_atom_indices=(3, 4), metadata=metadata)
                        for index in range(7)
                    ]
                )
            else:
                events = [
                    {
                        "indices": {"ligand": atoms, "protein": (3, 4)},
                        "parent_indices": {"ligand": atoms},
                        "distance": 2.5 + index / 10,
                        "metadata": metadata,
                    }
                    for index in range(7)
                ]
                database.upsert_interaction_payload(
                    {
                        "P0": {"HBDonor": {"ASP-2.A": events}},
                        "P1": {"HBDonor": {"ASP-2.A": events}},
                    }
                )
            stored = sql_rows(database, "interactions")
            assert all("Đặng — 🧪" in row["metadata_json"] for row in stored)
            assert all('"tuple": [1, true, null, NaN, "é\\nquoted\\""]' in row["metadata_json"] for row in stored)
            assert all(row["protein_atom_indices_json"] == "[3, 4]" for row in stored)
            snapshots.append(scientific_snapshot(database))
            assert_integrity(database)
    assert snapshots[0] == snapshots[1]


def test_custom_payload_conversion_observes_prior_write_and_current_clear(tmp_path, baseline_class):
    """A custom conversion mutates shared evidence only after prior SQL writes."""
    snapshots = []
    for label, cls in (("baseline", baseline_class), ("current", PoseDatabase)):
        with cls(tmp_path / f"custom-payload-{label}.sqlite") as database:
            database.insert_many([pose(index) for index in range(3)])
            database.insert_interactions([event(0, pose_id="P1")])
            shared = ["before"]
            observations = []

            class Observer:
                def __str__(self):
                    observations.append(
                        (
                            len(database.query_interactions(pose_id="P0")),
                            len(database.query_interactions(pose_id="P1")),
                        )
                    )
                    assert observations[-1] == (1, 0)
                    shared.append("after")
                    return "observed"

            database.upsert_interaction_payload(
                {
                    "P0": {"HBDonor": {"ASP-2.A": [{"metadata": {"shared": shared}}]}},
                    "P1": {"HBDonor": {"ASP-2.A": [{"metadata": {"observer": Observer()}}]}},
                    "P2": {"HBDonor": {"ASP-2.A": [{"metadata": {"shared": shared}}]}},
                },
                replace=True,
            )
            assert observations == [(1, 0)]
            assert database.query_interactions(pose_id="P0")[0].metadata["shared"] == ["before"]
            assert database.query_interactions(pose_id="P2")[0].metadata["shared"] == ["before", "after"]
            snapshots.append(scientific_snapshot(database))
            assert_integrity(database)
    assert snapshots[0] == snapshots[1]


@pytest.mark.parametrize("shape", ["cycle_after_wide_graph", "too_deep"])
def test_invalid_interaction_graph_rolls_back_like_baseline(tmp_path, baseline_class, shape):
    """A full memo or deep graph cannot bypass the baseline error/rollback path."""
    errors = []
    for label, cls in (("baseline", baseline_class), ("current", PoseDatabase)):
        with cls(tmp_path / f"invalid-graph-{label}.sqlite") as database:
            database.insert_many([pose(0), pose(1)])
            database.insert_interactions([event(0, pose_id="P1")])
            before = scientific_snapshot(database)
            if shape == "cycle_after_wide_graph":
                cycle = []
                cycle.append(cycle)
                metadata = {"wide": [[index] for index in range(5_000)], "cycle": cycle}
                expected = ValueError
            else:
                nested = "leaf"
                for _ in range(sys.getrecursionlimit() + 32):
                    nested = [nested]
                metadata = {"deep": nested}
                expected = RecursionError
            with pytest.raises(expected) as error:
                database.upsert_interaction_payload(
                    {
                        "P0": {"Hydrophobic": ["LEU3.A"]},
                        "P1": {"HBDonor": {"ASP-2.A": [{"metadata": metadata}]}},
                    },
                    replace=True,
                )
            errors.append(type(error.value))
            assert scientific_snapshot(database) == before
            assert_integrity(database)
    assert errors[0] is errors[1]


def test_deep_supported_interaction_metadata_retains_scalar_compatibility(tmp_path, baseline_class):
    """Depth-based fallback still accepts evidence within JSON's own limit."""
    snapshots = []
    for label, cls in (("baseline", baseline_class), ("current", PoseDatabase)):
        with cls(tmp_path / f"deep-supported-{label}.sqlite") as database:
            database.insert_many([pose(0)])
            nested = {"label": "retained", "indices": (1, 2)}
            for _ in range(200):
                nested = [nested]
            database.upsert_interaction_payload(
                {
                    "P0": {"HBDonor": {"ASP-2.A": [{"metadata": {"deep": nested}}]}},
                }
            )
            snapshots.append(scientific_snapshot(database))
            assert_integrity(database)
    assert snapshots[0] == snapshots[1]


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("outer_kind", [dict, UserDict])
def test_streamed_payload_dml_callbacks_follow_prior_event_writes(tmp_path, baseline_class, replace, outer_kind):
    """Nested conversions can issue DML and observe every preceding event."""
    snapshots, audits = [], []
    for label, cls in (("baseline", baseline_class), ("current", PoseDatabase)):
        with cls(tmp_path / f"stream-dml-{label}.sqlite") as database:
            database.insert_many([pose(0)])
            database.insert_interactions([event(0, residue_id="OLD1.A")])
            database.connection.execute("CREATE TABLE callback_audit (ordinal INTEGER, seen INTEGER)")
            database.connection.commit()
            observations = []

            class Observer:
                def __init__(self, ordinal):
                    self.ordinal = ordinal

                def __str__(self):
                    count = database.connection.execute("SELECT COUNT(*) FROM interactions").fetchone()[0]
                    observations.append(count)
                    database.connection.execute("INSERT INTO callback_audit VALUES (?, ?)", (self.ordinal, count))
                    database.connection.execute(
                        "UPDATE ligands SET inchikey=? WHERE ligand_id='L0'", (f"callback-{self.ordinal}",)
                    )
                    return f"seen-{count}"

            payload = {
                "P0": {
                    "HBDonor": {
                        "ASP-2.A": [
                            {"metadata": {"observer": Observer(index)}, "distance": 2.5 + index / 10}
                            for index in range(8)
                        ]
                    }
                }
            }
            database.upsert_interaction_payload(outer_kind(payload), replace=replace)
            offset = 0 if replace else 1
            assert observations == list(range(offset, offset + 8))
            actual_audit = [
                tuple(row) for row in database.connection.execute("SELECT * FROM callback_audit ORDER BY ordinal")
            ]
            assert actual_audit == list(enumerate(observations))
            audits.append(actual_audit)
            assert sql_rows(database, "ligands")[0]["inchikey"] == "callback-7"
            snapshots.append(scientific_snapshot(database))
            assert_integrity(database)
    assert snapshots[0] == snapshots[1] and audits[0] == audits[1]


def test_streamed_payload_keeps_json_dictionary_snapshot_semantics(tmp_path, baseline_class):
    """A default=str callback cannot add fields to the JSON snapshot in flight."""
    snapshots = []
    for label, cls in (("baseline", baseline_class), ("current", PoseDatabase)):
        with cls(tmp_path / f"stream-json-snapshot-{label}.sqlite") as database:
            database.insert_many([pose(0)])
            observations = []

            class Observer:
                target = None

                def __str__(self):
                    observations.append(
                        database.connection.execute("SELECT COUNT(*) FROM interactions").fetchone()[0]
                    )
                    self.target["added_during_encoding"] = "must remain outside this snapshot"
                    return "converted"

            original = database._flatten_one_pose_interaction_payload

            def flatten(payload):
                rows = original(payload)
                for row in rows:
                    row["metadata"]["observer"].target = row["metadata"]
                return rows

            database._flatten_one_pose_interaction_payload = flatten
            database.upsert_interaction_payload(
                {"P0": {"Hydrophobic": {"LEU3.A": [{"metadata": {"observer": Observer()}} for _ in range(4)]}}}
            )
            assert observations == [0, 1, 2, 3]
            for row in sql_rows(database, "interactions"):
                assert json.loads(row["metadata_json"]) == {"observer": "converted", "source_format": "detailed"}
            snapshots.append(scientific_snapshot(database))
    assert snapshots[0] == snapshots[1]


@pytest.mark.parametrize("failure", [ValueError, KeyboardInterrupt])
@pytest.mark.parametrize("caller_finish", ["commit", "rollback"])
def test_streamed_payload_conversion_failure_rolls_back_and_keeps_caller_transaction(
    tmp_path, baseline_class, failure, caller_finish
):
    """A later executemany iterator failure rolls back clears, events and DML."""
    outcomes = []
    for label, cls in (("baseline", baseline_class), ("current", PoseDatabase)):
        with cls(tmp_path / f"stream-failure-{label}.sqlite") as database:
            database.insert_many([pose(0), pose(1)])
            database.insert_interactions([event(0, residue_id="OLD1.A")])
            database.connection.execute("CREATE TABLE callback_audit (ordinal INTEGER)")
            database.connection.commit()
            before = scientific_snapshot(database)
            observations = []

            class Observer:
                def __init__(self, ordinal):
                    self.ordinal = ordinal

                def __str__(self):
                    observations.append(
                        database.connection.execute("SELECT COUNT(*) FROM interactions").fetchone()[0]
                    )
                    database.connection.execute("INSERT INTO callback_audit VALUES (?)", (self.ordinal,))
                    if self.ordinal == 6:
                        raise failure("stop during parameter conversion")
                    return str(self.ordinal)

            database.connection.execute("BEGIN")
            with pytest.raises(failure, match="stop during parameter conversion"):
                database.upsert_interaction_payload(
                    {
                        "P0": {
                            "HBDonor": {
                                "ASP-2.A": [{"metadata": {"observer": Observer(index)}} for index in range(9)]
                            }
                        }
                    }
                )
            assert observations == list(range(7))
            assert database.connection.in_transaction
            assert scientific_snapshot(database) == before
            assert list(database.connection.execute("SELECT * FROM callback_audit")) == []
            database.upsert_interaction_payload({"P1": {"Hydrophobic": ["LEU9.A"]}})
            if caller_finish == "rollback":
                database.connection.rollback()
                assert scientific_snapshot(database) == before
            else:
                database.connection.commit()
                assert len(database.query_interactions(pose_id="P1")) == 1
            outcomes.append(scientific_snapshot(database))
            assert_integrity(database)
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize("failure", [ValueError, KeyboardInterrupt])
def test_streamed_first_conversion_precedes_sql_prepare_error(tmp_path, baseline_class, failure):
    """The first tuple's conversion must win over an INSERT preparation denial."""
    outcomes = []
    for label, cls in (("baseline", baseline_class), ("current", PoseDatabase)):
        with cls(tmp_path / f"stream-first-error-{label}.sqlite") as database:
            database.insert_many([pose(0)])
            database.insert_interactions([event(0, residue_id="OLD1.A")])
            before = scientific_snapshot(database)
            called, denied = [], []

            class Observer:
                def __str__(self):
                    called.append("converted")
                    raise failure("first conversion failed")

            def authorizer(action, first, second, schema, trigger):
                if action == sqlite3.SQLITE_INSERT and first == "interactions":
                    denied.append("insert preparation")
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            database.connection.set_authorizer(authorizer)
            try:
                with pytest.raises(failure, match="first conversion failed"):
                    database.upsert_interaction_payload(
                        {"P0": {"HBDonor": {"ASP-2.A": [{"metadata": {"observer": Observer()}}]}}}, replace=True
                    )
            finally:
                database.connection.set_authorizer(None)
            assert called == ["converted"] and denied == []
            assert scientific_snapshot(database) == before
            outcomes.append((called, denied, scientific_snapshot(database)))
    assert outcomes[0] == outcomes[1]


def test_streamed_payload_resolution_clear_and_flatten_remain_pose_ordered(tmp_path, baseline_class):
    """Later poses stay untouched until prior conversion/write work completes."""
    observations_by_implementation = []
    for label, cls in (("baseline", baseline_class), ("current", PoseDatabase)):
        with cls(tmp_path / f"stream-pose-order-{label}.sqlite") as database:
            database.insert_many([pose(0), pose(1)])
            database.insert_interactions(
                [event(0, pose_id="P0", residue_id="OLD0.A"), event(0, pose_id="P1", residue_id="OLD1.A")]
            )
            before = scientific_snapshot(database)
            observations = []

            class ObservedPayload(UserDict):
                def items(self):
                    observations.append(
                        (
                            "flatten",
                            len(database.query_interactions(pose_id="P0")),
                            len(database.query_interactions(pose_id="P1")),
                        )
                    )
                    return super().items()

            class Observer:
                def __str__(self):
                    observations.append(
                        (
                            "convert",
                            len(database.query_interactions(pose_id="P0")),
                            len(database.query_interactions(pose_id="P1")),
                        )
                    )
                    return "observed"

            first = ObservedPayload(
                {
                    "HBDonor": {
                        "ASP-2.A": [{"metadata": {"observer": Observer()}}, {"metadata": {"observer": Observer()}}]
                    }
                }
            )
            # Invalid later pose must not be looked up or cleared in advance.
            with pytest.raises(KeyError, match="Unknown pose_id: missing"):
                database.upsert_interaction_payload({"P0": first, "missing": object(), "P1": None})
            assert observations == [("flatten", 0, 1), ("convert", 0, 1), ("convert", 1, 1)]
            assert scientific_snapshot(database) == before
            observations_by_implementation.append(observations)
    assert observations_by_implementation[0] == observations_by_implementation[1]


@pytest.mark.parametrize("empty", [None, {}])
def test_streamed_empty_append_does_not_prepare_insert(tmp_path, baseline_class, empty):
    """An empty non-replacing payload performs no INSERT preparation or clear."""
    for label, cls in (("baseline", baseline_class), ("current", PoseDatabase)):
        with cls(tmp_path / f"stream-empty-{label}.sqlite") as database:
            database.insert_many([pose(0)])
            database.insert_interactions([event(0)])
            before = scientific_snapshot(database)
            denied = []

            def authorizer(action, first, second, schema, trigger):
                if first == "interactions" and action in (sqlite3.SQLITE_INSERT, sqlite3.SQLITE_DELETE):
                    denied.append(action)
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            database.connection.set_authorizer(authorizer)
            try:
                database.upsert_interaction_payload({"P0": empty}, replace=False)
            finally:
                database.connection.set_authorizer(None)
            assert denied == []
            assert scientific_snapshot(database) == before


@pytest.mark.parametrize("late_failure", [False, True])
def test_streamed_payload_schema_callbacks_match_baseline(tmp_path, baseline_class, late_failure):
    """Later conversion callbacks can invalidate SQL statements or roll DDL back."""
    outcomes = []
    for label, cls in (("baseline", baseline_class), ("current", PoseDatabase)):
        with cls(tmp_path / f"stream-schema-{label}.sqlite") as database:
            database.insert_many([pose(0)])
            database.insert_interactions([event(0, residue_id="OLD1.A")])
            database.connection.execute("CREATE TABLE callback_audit (ordinal INTEGER)")
            database.connection.commit()
            before = scientific_snapshot(database)
            observations = []

            class Observer:
                def __init__(self, ordinal):
                    self.ordinal = ordinal

                def __str__(self):
                    observations.append(
                        database.connection.execute("SELECT COUNT(*) FROM interactions").fetchone()[0]
                    )
                    if self.ordinal == 1:
                        database.connection.execute(
                            "CREATE INDEX callback_event_distance ON interactions(distance)"
                        )
                        database.connection.execute(
                            "CREATE TRIGGER callback_event_audit AFTER INSERT ON interactions "
                            "BEGIN INSERT INTO callback_audit VALUES (NEW.occurrence_index); END"
                        )
                    if late_failure and self.ordinal == 3:
                        raise ValueError("late schema callback failure")
                    if self.ordinal == 4:
                        database.connection.execute("DROP TRIGGER callback_event_audit")
                        database.connection.execute("DROP INDEX callback_event_distance")
                    return f"schema-observer-{self.ordinal}"

            payload = {
                "P0": {"HBDonor": {"ASP-2.A": [{"metadata": {"observer": Observer(index)}} for index in range(8)]}}
            }
            if late_failure:
                with pytest.raises(ValueError, match="late schema callback failure"):
                    database.upsert_interaction_payload(payload, replace=True)
                assert observations == list(range(4))
                assert scientific_snapshot(database) == before
            else:
                database.upsert_interaction_payload(payload, replace=True)
                assert observations == list(range(8))
                assert len(database.query_interactions(pose_id="P0")) == 8
            audit = [
                tuple(row)
                for row in database.connection.execute("SELECT ordinal FROM callback_audit ORDER BY ordinal")
            ]
            assert audit == ([] if late_failure else [(1,), (2,), (3,)])
            assert (
                list(
                    database.connection.execute(
                        "SELECT name FROM sqlite_master WHERE name IN "
                        "('callback_event_audit', 'callback_event_distance')"
                    )
                )
                == []
            )
            assert not database.connection.in_transaction
            assert_integrity(database)
            outcomes.append((observations, audit, scientific_snapshot(database)))
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize("late_failure", [False, True])
def test_streamed_geometry_binding_adapters_match_baseline(tmp_path, baseline_class, late_failure):
    """Geometry adaptation follows prior writes and preserves binding-error rollback."""
    outcomes = []
    for label, cls in (("baseline", baseline_class), ("current", PoseDatabase)):
        with cls(tmp_path / f"stream-adapter-{label}.sqlite") as database:
            database.insert_many([pose(0)])
            database.insert_interactions([event(0, residue_id="OLD1.A")])
            database.connection.execute("CREATE TABLE callback_audit (ordinal INTEGER, field TEXT, seen INTEGER)")
            database.connection.commit()
            before = scientific_snapshot(database)
            observations = []

            class Geometry:
                def __init__(self, ordinal, field):
                    self.ordinal = ordinal
                    self.field = field

                def __conform__(self, protocol):
                    assert protocol is sqlite3.PrepareProtocol
                    count = database.connection.execute("SELECT COUNT(*) FROM interactions").fetchone()[0]
                    observed = (self.ordinal, self.field, count)
                    observations.append(observed)
                    database.connection.execute("INSERT INTO callback_audit VALUES (?, ?, ?)", observed)
                    if late_failure and self.ordinal == 5 and self.field == "angle":
                        raise ValueError("late geometry adapter failure")
                    return (2.5 if self.field == "distance" else 140.0) + self.ordinal / 10

            payload = {
                "P0": {
                    "HBDonor": {
                        "ASP-2.A": [
                            {"distance": Geometry(index, "distance"), "angle": Geometry(index, "angle")}
                            for index in range(8)
                        ]
                    }
                }
            }
            if late_failure:
                with pytest.raises(ValueError, match="late geometry adapter failure"):
                    database.upsert_interaction_payload(payload, replace=True)
                assert scientific_snapshot(database) == before
            else:
                database.upsert_interaction_payload(payload, replace=True)
                stored = sql_rows(database, "interactions")
                assert [row["distance"] for row in stored] == [2.5 + index / 10 for index in range(8)]
                assert [row["angle"] for row in stored] == [140.0 + index / 10 for index in range(8)]
            expected = [
                (index, field, index)
                for index in range(6 if late_failure else 8)
                for field in ("distance", "angle")
            ]
            assert observations == expected
            audit = [
                tuple(row)
                for row in database.connection.execute(
                    "SELECT ordinal, field, seen FROM callback_audit ORDER BY rowid"
                )
            ]
            assert audit == ([] if late_failure else expected)
            assert not database.connection.in_transaction
            assert_integrity(database)
            outcomes.append((observations, audit, scientific_snapshot(database)))
    assert outcomes[0] == outcomes[1]
