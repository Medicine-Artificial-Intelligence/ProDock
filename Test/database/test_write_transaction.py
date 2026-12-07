"""The public batch scope composes safely with SQLite caller transactions."""

import sqlite3
import pytest
from prodock.database import PoseDatabase
from .test_bulk_import import pose, event


def test_grouped_writes_have_one_outer_release_and_persist(tmp_path):
    path = tmp_path / "group.db"
    with PoseDatabase(path) as db:
        statements = []
        db.connection.set_trace_callback(statements.append)
        with db.write_transaction() as writer:
            assert writer is db
            db.insert_many([pose(0)])
            db.insert_interactions([event(0, pose_id="P0")])
            assert db.connection.in_transaction
        assert not db.connection.in_transaction
        # Each inner operation releases only its own nested savepoint.
        assert statements[-1].startswith("RELEASE SAVEPOINT prodock_write_")
    with PoseDatabase(path, create=False) as db:
        assert db.count_poses() == 1
        assert len(db.query_interactions()) == 1


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_grouped_failure_rolls_back_poses_and_events(tmp_path, error):
    with PoseDatabase(tmp_path / "failure.db") as db:
        with pytest.raises(error):
            with db.write_transaction():
                db.insert_many([pose(0)])
                db.insert_interactions([event(0, pose_id="P0")])
                raise error()
        assert db.count_poses() == 0
        assert len(db.query_interactions()) == 0
        assert not db.connection.in_transaction


@pytest.mark.parametrize("commit", [True, False])
def test_nested_failure_and_caller_owned_outcome(tmp_path, commit):
    path = tmp_path / "caller.db"
    with PoseDatabase(path) as db:
        db.connection.execute("BEGIN")
        with db.write_transaction():
            db.insert_many([pose(0)])
            with pytest.raises(sqlite3.IntegrityError):
                with db.write_transaction():
                    db.insert_many([pose(1)])
                    db.insert_many([pose(0)], replace=False)
            db.insert_many([pose(2)])
        assert db.connection.in_transaction
        assert db.count_poses() == 2
        if commit:
            db.connection.commit()
        else:
            db.connection.rollback()
    with PoseDatabase(path, create=False) as db:
        assert db.count_poses() == (2 if commit else 0)
