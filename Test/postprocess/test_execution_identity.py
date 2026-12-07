"""Software-only controls: no docking or learned model evaluation."""

import contextlib
import os
from pathlib import Path
import sys

import pandas as pd
import pytest
from rdkit import Chem

from prodock.postprocess._execution_identity import ExecutableIdentity
from prodock.postprocess.gnina_rescore import GninaRescorer, RescoringError
from prodock.postprocess.rescoring import RescoringPipeline
from prodock.reuse import ArtifactCache


@pytest.fixture
def executable(tmp_path):
    path = tmp_path / "gnina"
    path.write_text(
        f"#!{sys.executable}\n"
        + """
import sys,pathlib
args=sys.argv[1:]
if args==['--version']:
 print('fake');sys.exit(0)
data=pathlib.Path(args[args.index('--ligand')+1]).read_text()
for record in data.split('$$$$')[:-1]:
 token=record.strip().splitlines()[0]
 print('Affinity: -5\\nCNNscore: .5\\nCNNaffinity: 6\\n## '+token+' 0 1')
"""
    )
    path.chmod(0o755)
    return path


def frame():
    molecule = Chem.MolFromSmiles("CCO")
    conformer = Chem.Conformer(3)
    conformer.Set3D(True)
    for i in range(3):
        conformer.SetAtomPosition(i, (i, 0.5, 1.25))
    molecule.AddConformer(conformer)
    return pd.DataFrame(
        [
            dict(pose_id=f"p{i:03d}", receptor_id="R", ligand_id="L", engine="vina", mol=Chem.Mol(molecule))
            for i in range(16)
        ]
    )


@pytest.fixture
def receptor(tmp_path):
    path = tmp_path / "receptor.pdb"
    path.write_text("synthetic receptor for execution controls\n")
    return path


def count_hashes(monkeypatch, executable):
    import prodock.postprocess._execution_identity as identity

    original, calls = identity.file_hash, []

    def counted(path):
        if Path(path) == executable:
            calls.append(path)
        return original(path)

    monkeypatch.setattr(identity, "file_hash", counted)
    return calls


def test_cached_miss_hashes_executable_twice_not_per_pose(tmp_path, executable, receptor, monkeypatch):
    calls = count_hashes(monkeypatch, executable)
    scorer = GninaRescorer(executable, batch_size=8, reuse_cache_dir=tmp_path / "cache")
    poses = frame()
    before = [mol.ToBinary(Chem.PropertyPickleOptions.AllProps) for mol in poses.mol]
    cold = scorer.rescore(poses, {"R": receptor})
    assert len(calls) == 2
    warm = scorer.rescore(poses, {"R": receptor})
    assert len(calls) == 4
    assert cold.pose_id.tolist() == warm.pose_id.tolist()
    assert cold.gnina_cnnscore.tolist() == warm.gnina_cnnscore.tolist()
    assert all(row["reuse"]["hit"] for row in warm.attrs["gnina_provenance"]["poses"].values())
    assert before == [mol.ToBinary(Chem.PropertyPickleOptions.AllProps) for mol in poses.mol]


def test_rescoring_pipeline_shares_public_identity(tmp_path, executable, receptor, monkeypatch):
    calls = count_hashes(monkeypatch, executable)
    pipeline = RescoringPipeline(
        ["gnina_cnnscore"],
        executables={"gnina": str(executable)},
        gnina_batch_size=8,
        reuse_cache_dir=tmp_path / "cache",
    )
    result = pipeline.rescore(frame(), {"R": receptor})
    assert len(calls) == 2
    assert result.scores.status.eq("ok").all()


@pytest.mark.parametrize("change", ["write", "replace", "delete", "mtime_restore"])
def test_mutation_invalidates_identity(tmp_path, change):
    path = tmp_path / "exe"
    path.write_bytes(b"original")
    before = path.stat()
    identity = ExecutableIdentity(path)
    if change == "replace":
        replacement = tmp_path / "new"
        replacement.write_bytes(b"original")
        replacement.replace(path)
    elif change == "delete":
        path.unlink()
    else:
        path.write_bytes(b"modified")
        if change == "mtime_restore":
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(RescoringError, match="changed"):
        identity.validate()


@pytest.mark.parametrize("restore", [False, True])
def test_symlink_retarget_same_bytes_rejected(tmp_path, restore):
    first, second, link = (tmp_path / name for name in ("a", "b", "link"))
    first.write_bytes(b"same")
    second.write_bytes(b"same")
    link.symlink_to(first)
    identity = ExecutableIdentity(link)
    link.unlink()
    link.symlink_to(second)
    if restore:
        link.unlink()
        link.symlink_to(first)
    with pytest.raises(RescoringError, match="changed"):
        identity.finish()


def test_mutation_before_cache_commit_publishes_nothing(tmp_path, executable, receptor, monkeypatch):
    original = ArtifactCache.lock

    @contextlib.contextmanager
    def changing_lock(self, key):
        with original(self, key):
            executable.write_text(executable.read_text() + "\n# changed after inference\n")
            yield

    monkeypatch.setattr(ArtifactCache, "lock", changing_lock)
    scorer = GninaRescorer(executable, batch_size=16, reuse_cache_dir=tmp_path / "cache")
    with pytest.raises(RescoringError, match="changed"):
        scorer.rescore(frame(), {"R": receptor})
    assert not list((tmp_path / "cache").rglob("manifest.json"))


def test_end_hash_is_fresh(tmp_path, monkeypatch):
    import prodock.postprocess._execution_identity as module

    path = tmp_path / "exe"
    path.write_bytes(b"unchanged")
    identity = ExecutableIdentity(path)
    monkeypatch.setattr(module, "file_hash", lambda _: "different")
    with pytest.raises(RescoringError, match="changed"):
        identity.finish()
