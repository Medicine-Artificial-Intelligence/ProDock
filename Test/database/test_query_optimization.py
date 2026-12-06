"""Result and resource-bound regressions for selective SQLite reads."""

import sqlite3

import pandas as pd
import pytest
from rdkit import Chem

from prodock.database import PoseDatabase, PoseQuery


@pytest.fixture(params=["database", "query"])
def client(request, tmp_path):
    path = tmp_path / "poses.db"
    db = PoseDatabase(path)
    for rank in range(1, 4):
        db.upsert_pose(
            receptor_id="R", ligand_id="L", engine="vina", pose_rank=rank,
            pose_id=f"pose{rank}", mol=Chem.MolFromSmiles("CCO"), affinity=-10 + rank,
        )
        for occurrence in range(2):
            db.add_interaction(
                pose_id=f"pose{rank}", interaction_type="Hydrophobic",
                residue_id="LEU23.A", occurrence_index=occurrence,
                ligand_atom_indices=[occurrence], protein_atom_indices=[10 + rank],
                distance=3.5 + occurrence, metadata={"rank": rank},
            )
    q = PoseQuery(path) if request.param == "query" else db
    names = ("poses", "interactions", "interaction_summary", "interaction_details", "fingerprint")
    methods = names if request.param == "query" else (
        "query_poses", "query_interactions", "get_interaction_summary",
        "get_interaction_details", "interaction_fingerprint",
    )
    yield q, dict(zip(names, (getattr(q, name) for name in methods)))
    if q is not db:
        q.close()
    db.close()


@pytest.mark.parametrize("selection", [[], [2], [3, 1, 3], [999], list(range(2, 2002))])
def test_selected_interactions_match_full_results(client, selection):
    q, api = client
    # An independent subset of the unfiltered public result is the oracle.
    all_events = api["interactions"]()
    expected = [event for event in all_events if event.pose_db_id in selection]
    assert api["interactions"](pose_db_id=selection) == expected
    for name in ("interaction_summary", "interaction_details"):
        full = api[name](return_by="pose_db_id")
        assert api[name](pose_db_id=selection, return_by="pose_db_id") == {
            key: value for key, value in full.items() if key in selection
        }
    full_fp = api["fingerprint"](mode="count", index_by="pose_db_id")
    result = api["fingerprint"](pose_db_id=selection, mode="count", index_by="pose_db_id")
    if expected:
        pd.testing.assert_frame_equal(result, full_fp.loc[full_fp.index.isin(selection)])
    else:
        assert result.empty


def test_large_selection_combines_filters_order_and_limit(client):
    q, api = client
    # Deliberately lower the connection's limit; large ID lists must still work.
    old_limit = q.connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 16)
    try:
        rows = api["interactions"](
            pose_db_id=list(range(1, 2002)), pose_rank=2, residue_id="LEU23.A",
            order_by=["-occurrence_index"], limit=1,
        )
        assert len(rows) == 1
        assert rows[0].pose_rank == 2 and rows[0].occurrence_index == 1
        assert api["interactions"](pose_db_id=[1, 2], receptor_id="absent") == []
        with pytest.raises((TypeError, ValueError)):
            api["interactions"](pose_db_id=["1); DROP TABLE poses; --"])
        assert len(api["poses"](include_mol=False)) == 3
    finally:
        q.connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, old_limit)


def test_metadata_queries_do_not_read_molecular_blob(client):
    q, api = client
    expected = api["poses"](include_mol=False, as_dataframe=True)

    def deny_molecular_reads(action, table, column, database, trigger):
        if action == sqlite3.SQLITE_READ and table == "poses" and column == "mol_blob":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    q.connection.set_authorizer(deny_molecular_reads)
    try:
        actual = api["poses"](include_mol=False, as_dataframe=True)
        pd.testing.assert_frame_equal(actual, expected)
        for mode in ("summary", "detailed"):
            rows = api["poses"](
                pose_rank=2, include_mol=False, include_interactions=True,
                interaction_mode=mode,
            )
            assert len(rows) == 1 and rows[0].mol is None
        with pytest.raises(sqlite3.DatabaseError):
            api["poses"](include_mol=True)
    finally:
        q.connection.set_authorizer(None)
    assert all(Chem.MolToSmiles(row.mol) == "CCO" for row in api["poses"]())


def test_unselected_events_are_not_decoded(client, tmp_path):
    q, api = client
    # A selected read must not touch irrelevant event payloads. This would fail
    # if the selection were applied only after reading/decoding the entire table.
    with sqlite3.connect(q.db_path) as writer:
        writer.execute("UPDATE interactions SET metadata_json = '{broken' WHERE pose_db_id = 3")
    for name in ("interaction_summary", "interaction_details"):
        assert set(api[name](pose_db_id=[1, 2], return_by="pose_db_id")) == {1, 2}
    assert len(api["fingerprint"](pose_db_id=[1, 2])) == 2
