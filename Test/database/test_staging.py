"""Fresh scratch publication never substitutes for a live SQLite update."""

import os
from pathlib import Path
import sqlite3
import pytest
from prodock.database._staging import build_fresh_database


def build(path):
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("CREATE TABLE evidence(value BLOB)")
    connection.execute("INSERT INTO evidence VALUES (?)", (bytes(range(256)),))
    connection.commit()
    connection.close()


def test_verified_closed_database_published_and_scratch_removed(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    target = tmp_path / "target.db"
    build_fresh_database(target, scratch, build)
    with sqlite3.connect(target) as con:
        assert con.execute("SELECT value FROM evidence").fetchone()[0] == bytes(range(256))
        assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert list(scratch.iterdir()) == []
    assert not list(tmp_path.glob(".target.db.import-*"))


@pytest.mark.parametrize("when", ["before", "during"])
def test_existing_destination_never_overwritten(tmp_path, when):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    target = tmp_path / "target.db"
    if when == "before":
        target.write_bytes(b"existing database")

    def racing(path):
        build(path)
        target.write_bytes(b"existing database")

    with pytest.raises(FileExistsError):
        build_fresh_database(target, scratch, racing)
    assert target.read_bytes() == b"existing database"
    assert list(scratch.iterdir()) == []
    assert not list(tmp_path.glob(".target.db.import-*"))


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_failed_build_keeps_destination_absent_and_cleans_scratch(tmp_path, failure):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    target = tmp_path / "target.db"

    def failed(path):
        build(path)
        raise failure("interrupted")

    with pytest.raises(failure):
        build_fresh_database(target, scratch, failed)
    assert not target.exists()
    assert list(scratch.iterdir()) == []


def test_nonempty_wal_refuses_publication(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    target = tmp_path / "target.db"

    def open_wal(path):
        build(path)
        Path(str(path) + "-wal").write_bytes(b"not checkpointed")

    with pytest.raises(RuntimeError, match="WAL"):
        build_fresh_database(target, scratch, open_wal)
    assert not target.exists()
    assert list(scratch.iterdir()) == []


def test_copy_failure_cleans_staging_and_preserves_destination(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    target = tmp_path / "target.db"

    def fail(_):
        raise OSError("storage failure")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="storage failure"):
        build_fresh_database(target, scratch, build)
    assert not target.exists()
    assert list(scratch.iterdir()) == []
    assert not list(tmp_path.glob(".target.db.import-*"))


def test_public_builder_publishes_only_after_successful_exit(tmp_path):
    from prodock.database import PoseDatabase
    from .test_bulk_import import pose, event

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    target = tmp_path / "project" / "prodock.db"
    with PoseDatabase.build_fresh(target, scratch_dir=scratch) as db:
        with db.write_transaction():
            db.insert_many([pose(0)])
            db.insert_interactions([event(0, pose_id="P0")])
        assert db.count_poses() == 1
        assert not target.exists()
    with PoseDatabase(target, create=False) as db:
        assert db.count_poses() == 1
        assert len(db.query_interactions()) == 1
        assert db.connection.execute("PRAGMA foreign_key_check").fetchall() == []
    assert list(scratch.iterdir()) == []


def test_pipeline_scratch_opt_in_only_applies_to_fresh_database(tmp_path, monkeypatch):
    import pandas as pd
    from prodock.core import ProDockPipeline
    from prodock.database import PoseDatabase
    from .test_bulk_import import pose

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("PRODOCK_IMPORT_SCRATCH", str(scratch))
    pipeline = ProDockPipeline(tmp_path / "project", engines=["smina"], progress=False, log_colored=False)
    path = pipeline.save_database(
        df=pd.DataFrame([pose(0)]), interactions_by_pose={"P0": {"Hydrophobic": ["LEU1.A"]}}
    )
    assert list(scratch.iterdir()) == []
    # No scratch directory is needed for later append/update operations.
    scratch.rmdir()
    pipeline.save_database(df=pd.DataFrame([pose(1)]))
    updated = pose(0)
    updated["affinity"] = -99.0
    pipeline.save_database(df=pd.DataFrame([updated]))
    with PoseDatabase(path, create=False) as db:
        assert db.count_poses() == 2
        assert len(db.query_interactions()) == 1
        assert (
            db.connection.execute(
                "SELECT affinity FROM pose_scores JOIN poses USING(pose_db_id) WHERE pose_id='P0'"
            ).fetchone()[0]
            == -99.0
        )
        assert db.connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 3


def test_pipeline_failed_scratch_import_has_no_partial_destination(tmp_path, monkeypatch):
    import pandas as pd
    from prodock.core import ProDockPipeline
    from .test_bulk_import import pose

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("PRODOCK_IMPORT_SCRATCH", str(scratch))
    pipeline = ProDockPipeline(tmp_path / "project", engines=["smina"], progress=False, log_colored=False)
    with pytest.raises(KeyError):
        pipeline.save_database(
            df=pd.DataFrame([pose(0)]), interactions_by_pose={"missing": {"Hydrophobic": ["LEU1.A"]}}
        )
    assert not (pipeline.project_dir / "prodock.db").exists()
    assert list(scratch.iterdir()) == []


def test_corrupt_copy_is_rejected_before_publication(tmp_path, monkeypatch):
    from contextlib import contextmanager
    import prodock.database._staging as staging

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    target = tmp_path / "target.db"
    original = staging.tempfile.NamedTemporaryFile

    @contextmanager
    def corrupted(*args, **kwargs):
        with original(*args, **kwargs) as file:

            class CorruptWriter:
                changed = False

                def __getattr__(self, name):
                    return getattr(file, name)

                def write(self, data):
                    if data and not self.changed:
                        data = bytes([data[0] ^ 1]) + data[1:]
                        self.changed = True
                    return file.write(data)

            yield CorruptWriter()

    monkeypatch.setattr(staging.tempfile, "NamedTemporaryFile", corrupted)
    with pytest.raises(OSError, match="SHA-256"):
        build_fresh_database(target, scratch, build)
    assert not target.exists()
    assert list(scratch.iterdir()) == []
    assert not list(tmp_path.glob(".target.db.import-*"))
