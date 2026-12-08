"""Filesystem-only publication contracts; runtime qualification runs on Slurm."""

from concurrent.futures import ThreadPoolExecutor
import errno
import json
import sys
from pathlib import Path

import pytest

from prodock import reuse


def staged(root, name="staged", nested=True):
    folder = root / name
    folder.mkdir()
    (folder / "one").write_text("first complete payload")
    (folder / "two").write_text("second complete payload")
    if nested:
        (folder / "nested").mkdir()
        (folder / "nested" / "three").write_text("nested complete payload")
        (folder / "empty").mkdir()
    return folder


def unsupported(*args, **kwargs):
    raise OSError(errno.EINVAL, "RENAME_NOREPLACE unsupported by test filesystem")


def test_committed_real_directory_requires_exact_complete_payload(tmp_path):
    source = staged(tmp_path)
    target = tmp_path / "published"
    result = reuse.publish_committed_directory(source, target)
    assert target.is_dir() and not target.is_symlink() and source.is_dir()
    assert result["mode"] == "committed_directory" and result["atomic_directory_visibility"] is False
    assert result["atomic_file_visibility"] is True and result["crash_durability"] == "not_asserted"
    assert (target / reuse.PUBLICATION_PENDING).read_bytes() == (target / reuse.PUBLICATION_MANIFEST).read_bytes()
    assert reuse.verify_publication(target, expected_manifest_sha256=result["manifest"]["sha256"]) == result
    assert reuse.verify_managed_publication(target) == result


def test_auto_fallback_is_explicit_and_strict_remains_strict(tmp_path, monkeypatch):
    monkeypatch.setattr(reuse, "publish_directory", unsupported)
    source = staged(tmp_path)
    target = tmp_path / "published"
    result = reuse.publish_artifact_directory(source, target)
    assert result["mode"] == "committed_directory"
    operation = "renamex_np_RENAME_EXCL" if sys.platform == "darwin" else "renameat2_RENAME_NOREPLACE"
    assert result["fallback"]["operation"] == operation
    assert result["fallback"]["errno"] == errno.EINVAL
    other = staged(tmp_path, "other")
    with pytest.raises(OSError) as caught:
        reuse.publish_artifact_directory(other, tmp_path / "strict", policy="strict")
    assert caught.value.errno == errno.EINVAL and not (tmp_path / "strict").exists()
    assert not (other / reuse.PUBLICATION_MANIFEST).exists()


@pytest.mark.parametrize("code", [errno.EACCES, errno.EIO, errno.ENOSPC, errno.EXDEV])
def test_unrelated_errors_never_enter_compatibility_mode(tmp_path, monkeypatch, code):
    def fail(*args):
        raise OSError(code, "not unsupported")

    monkeypatch.setattr(reuse, "publish_directory", fail)
    source = staged(tmp_path)
    before = reuse._directory_inventory(source)
    with pytest.raises(OSError):
        reuse.publish_artifact_directory(source, tmp_path / "published")
    assert reuse._directory_inventory(source) == before and not (tmp_path / "published").exists()


@pytest.mark.parametrize("kind", ["empty", "nonempty", "file", "symlink", "dangling"])
@pytest.mark.parametrize("policy", ["auto", "committed"])
def test_every_existing_destination_is_preserved(tmp_path, kind, policy):
    source = staged(tmp_path)
    before = reuse._directory_inventory(source)
    target = tmp_path / "published"
    if kind in {"empty", "nonempty"}:
        target.mkdir()
        if kind == "nonempty":
            (target / "sentinel").write_text("untouched")
    elif kind == "file":
        target.write_text("untouched")
    else:
        target.symlink_to(source if kind == "symlink" else tmp_path / "absent", target_is_directory=True)
    function = reuse.publish_committed_directory if policy == "committed" else reuse.publish_artifact_directory
    with pytest.raises(FileExistsError):
        function(source, target)
    assert reuse._directory_inventory(source) == before
    if kind == "nonempty":
        assert (target / "sentinel").read_text() == "untouched"
    elif kind == "empty":
        assert list(target.iterdir()) == []
    elif kind == "file":
        assert target.read_text() == "untouched"
    else:
        assert target.is_symlink()


def test_racing_directory_after_unsupported_operation_is_not_adopted(tmp_path, monkeypatch):
    source = staged(tmp_path)
    target = tmp_path / "published"
    before = reuse._directory_inventory(source)

    def race(*args):
        target.mkdir()
        raise OSError(errno.EINVAL, "unsupported")

    monkeypatch.setattr(reuse, "publish_directory", race)
    with pytest.raises(FileExistsError):
        reuse.publish_artifact_directory(source, target)
    assert list(target.iterdir()) == [] and reuse._directory_inventory(source) == before


def test_concurrent_reservation_has_one_winner_without_clobber(tmp_path):
    sources = [staged(tmp_path, "source" + str(i)) for i in range(4)]
    target = tmp_path / "published"

    def publish(source):
        try:
            return reuse.publish_committed_directory(source, target)
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(publish, sources))
    assert sum(item is not None for item in results) == 1
    assert reuse.verify_publication(target)["mode"] == "committed_directory"
    assert all(source.is_dir() for source in sources)


def test_interrupted_directory_never_becomes_ready_or_implicitly_reused(tmp_path, monkeypatch):
    source = staged(tmp_path)
    target = tmp_path / "published"
    link = reuse.os.link

    def interrupt(src, dst, **options):
        if str(dst) == "two":
            raise KeyboardInterrupt("controlled interrupted copy")
        return link(src, dst, **options)

    monkeypatch.setattr(reuse.os, "link", interrupt)
    with pytest.raises(KeyboardInterrupt):
        reuse.publish_committed_directory(source, target)
    assert target.is_dir() and (target / reuse.PUBLICATION_PENDING).is_file()
    assert not (target / reuse.PUBLICATION_MANIFEST).exists()
    assert (source / "one").read_text() == "first complete payload"
    with pytest.raises(FileNotFoundError):
        reuse.verify_managed_publication(target)
    with pytest.raises(FileExistsError):
        reuse.publish_committed_directory(source, target)


@pytest.mark.parametrize("change", ["mutation", "missing", "extra", "symlink", "malformed", "pending_missing"])
def test_completion_never_overrides_missing_or_changed_payload(tmp_path, change):
    source = staged(tmp_path)
    target = tmp_path / "published"
    result = reuse.publish_committed_directory(source, target)
    if change == "mutation":
        (target / "one").write_text("changed")
    elif change == "missing":
        (target / "one").unlink()
    elif change == "extra":
        (target / "extra").write_text("unexpected")
    elif change == "symlink":
        (target / "one").unlink()
        (target / "one").symlink_to(source / "two")
    elif change == "pending_missing":
        (target / reuse.PUBLICATION_PENDING).unlink()
    else:
        path = target / reuse.PUBLICATION_MANIFEST
        record = json.loads(path.read_text())
        record["publication_id"] = "z" * 32
        path.write_text(json.dumps(record))
    with pytest.raises((OSError, ValueError)):
        reuse.verify_publication(target, expected_manifest_sha256=result["manifest"]["sha256"])


def test_retained_completion_digest_rejects_an_internally_valid_stale_record(tmp_path):
    source = staged(tmp_path)
    target = tmp_path / "published"
    result = reuse.publish_committed_directory(source, target)
    marker = target / reuse.PUBLICATION_MANIFEST
    record = json.loads(marker.read_text())
    record["publication_id"] = "0" * 32
    marker.write_text(json.dumps(record))
    assert reuse.verify_publication(target)["publication_id"] == "0" * 32
    with pytest.raises(ValueError):
        reuse.verify_publication(target, expected_manifest_sha256=result["manifest"]["sha256"])


def test_invalid_staging_does_not_invoke_unsupported_fallback(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(reuse, "publish_directory", lambda *args: calls.append(args))
    source = staged(tmp_path)
    with pytest.raises(ValueError):
        reuse.publish_artifact_directory(source, source / "inside")
    link = tmp_path / "source-link"
    link.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError):
        reuse.publish_artifact_directory(link, tmp_path / "published")
    (source / "invalid-link").symlink_to(tmp_path / "missing")
    with pytest.raises((OSError, ValueError)):
        reuse.publish_artifact_directory(source, tmp_path / "published")
    assert not calls and not (tmp_path / "published").exists()


def test_exclusive_final_file_is_complete_and_independent(tmp_path):
    source = tmp_path / "retained.pdbqt"
    source.write_text("retained complete payload")
    target = tmp_path / "public.pdbqt"
    reuse.atomic_copy_exclusive(source, target)
    assert source.stat().st_ino != target.stat().st_ino and target.read_text() == source.read_text()
    target.write_text("user edit")
    assert source.read_text() == "retained complete payload"
    with pytest.raises(FileExistsError):
        reuse.atomic_copy_exclusive(source, target)
    assert target.read_text() == "user edit"
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "absent")
    with pytest.raises(FileExistsError):
        reuse.atomic_copy_exclusive(source, dangling)
    assert dangling.is_symlink()


def test_legacy_unmarked_directory_does_not_claim_new_qualification(tmp_path):
    legacy = staged(tmp_path)
    assert reuse.verify_managed_publication(legacy) is None
    with pytest.raises(FileNotFoundError):
        reuse.verify_publication(legacy)


def test_special_file_staging_is_rejected_before_open(tmp_path, monkeypatch):
    source = staged(tmp_path)
    reuse.os.mkfifo(source / "pipe")
    with pytest.raises(ValueError):
        reuse.publish_committed_directory(source, tmp_path / "published")
    assert not (tmp_path / "published").exists()


def test_public_ligand_and_cache_exports_use_verified_completion(tmp_path, monkeypatch):
    from prodock.preprocess.ligand import LigandPrep
    from prodock.preprocess.ligand.reuse import prepare_cached

    monkeypatch.setattr(reuse, "publish_directory", unsupported)
    with LigandPrep(tmp_path / "public") as preparation:
        preparation.from_smiles_list(["CCO"], names=["ethanol"]).process_all()
        record = preparation.records[0]
        assert record["status"] == "ok"
        publication = record["preparation"]["publication"]
        assert publication["mode"] == "committed_directory"
        assert preparation.select_engine_inputs("vina")["counts"] == {"ready": 1}
        retained = Path(record["preparation"]["paths"]["ligand.pdbqt"])
        retained_hash = reuse.file_hash(retained)
        Path(record["out_path"]).write_text("public file edited independently")
        assert reuse.file_hash(retained) == retained_hash
        edited = preparation.select_engine_inputs("vina")
        assert not edited["paths"] and edited["records"][0]["publication_error"]
        retained.write_text("retained artifact corrupted")
        ledger = preparation.select_engine_inputs("vina")
        assert not ledger["paths"] and ledger["records"][0]["status"] == "failed"
        assert ledger["records"][0]["publication_error"]
    first = prepare_cached("CCO", tmp_path / "first", cache_dir=tmp_path / "cache", name="ethanol")
    second = prepare_cached("CCO", tmp_path / "second", cache_dir=tmp_path / "cache", name="ethanol")
    assert not first["reuse"]["hit"] and second["reuse"]["hit"]
    assert first["publication"]["manifest"]["path"] != second["publication"]["manifest"]["path"]
    assert (
        reuse.verify_publication(
            tmp_path / "second", expected_manifest_sha256=second["publication"]["manifest"]["sha256"]
        )
        == second["publication"]
    )


def test_publication_io_failure_is_not_a_chemical_rejection(tmp_path, monkeypatch):
    from prodock.preprocess.ligand import LigandPrep

    monkeypatch.setattr(reuse, "publish_directory", unsupported)
    link = reuse.os.link

    def fail_payload(source, destination, **options):
        if str(destination) == "ligand.pdbqt":
            raise OSError(errno.EIO, "controlled filesystem failure")
        return link(source, destination, **options)

    monkeypatch.setattr(reuse.os, "link", fail_payload)
    with LigandPrep(tmp_path / "public") as preparation:
        preparation.from_smiles_list(["CCO"], names=["ethanol"]).process_all()
        record = preparation.records[0]
        assert record["status"] == "failed" and record["failure_class"] == "infrastructure_or_unclassified"
        assert preparation.select_engine_inputs("vina")["counts"] == {"failed": 1}
        destination = tmp_path / "public" / "ethanol.preparation"
        assert (destination / reuse.PUBLICATION_PENDING).exists()
        assert not (destination / reuse.PUBLICATION_MANIFEST).exists()


@pytest.mark.parametrize("name", [reuse.PUBLICATION_MANIFEST, reuse.PUBLICATION_PENDING])
@pytest.mark.parametrize("kind", ["file", "directory"])
def test_reserved_marker_names_are_rejected_before_publication(tmp_path, monkeypatch, name, kind):
    source = staged(tmp_path)
    reserved = source / name
    if kind == "directory":
        reserved.mkdir()
    else:
        reserved.write_text("caller-owned reserved name")
    before = reuse._directory_inventory(source)
    calls = []
    monkeypatch.setattr(reuse, "publish_directory", lambda *args: calls.append(args))
    for function in (reuse.publish_artifact_directory, reuse.publish_committed_directory):
        with pytest.raises(ValueError):
            function(source, tmp_path / "published")
        assert reuse._directory_inventory(source) == before
        assert not (tmp_path / "published").exists()
    assert not calls


def test_unreadable_staging_scan_cannot_omit_payload(tmp_path, monkeypatch):
    source = staged(tmp_path)
    called = []

    def unreadable(*args, **kwargs):
        kwargs["onerror"](PermissionError(errno.EACCES, "controlled inaccessible subtree"))
        yield str(source), [], []

    monkeypatch.setattr(reuse.os, "walk", unreadable)
    monkeypatch.setattr(reuse, "publish_directory", lambda *args: called.append(args))
    with pytest.raises(PermissionError):
        reuse.publish_artifact_directory(source, tmp_path / "published")
    assert not called and not (tmp_path / "published").exists()
