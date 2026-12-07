import json
from pathlib import Path
import sys
import types

import pandas as pd
import pytest
from rdkit import Chem

from prodock.reuse import ArtifactCache, content_key
from prodock.postprocess.gnina_batch import parse_named_scores
from prodock.postprocess.gnina_rescore import RescoringError, GninaRescorer
from prodock.postprocess.quality import check_pose_quality
from prodock.dock import vina_cache


def molecule():
    m = Chem.MolFromSmiles("CCO")
    c = Chem.Conformer(3)
    for i in range(3):
        c.SetAtomPosition(i, (i, 0.5, 1.2))
    m.AddConformer(c)
    m.SetProp("_Name", "original")
    return m


def frame():
    return pd.DataFrame(
        [
            dict(pose_id=f"p{i}", receptor_id="R", ligand_id="L", engine="vina", pose_rank=i + 1, mol=molecule())
            for i in range(3)
        ]
    )


def test_cache_integrity_and_interruption(tmp_path):
    c = ArtifactCache(tmp_path / "cache")
    k = content_key({"a": 1})
    f = tmp_path / "file"
    f.write_text("complete")
    with c.lock(k):
        c.put(k, {"successful_empty": []}, {"file": f})
    assert c.get(k)[0] == {"successful_empty": []}
    (c.root / k / "file").write_text("damaged")
    assert c.get(k) is None
    with c.lock(k):
        c.put(k, {"successful_empty": []}, {"file": f})
    manifest = c.root / k / "manifest.json"
    data = json.loads(manifest.read_text())
    data["payload"]["evil"] = True
    manifest.write_text(json.dumps(data))
    assert c.get(k) is None
    with pytest.raises(TypeError):
        with c.lock(k):
            c.put(k, {"bad": object()})
    assert not list(c.root.glob(".pending-*"))
    for bad in ("../file", "..", "manifest.json"):
        with pytest.raises(ValueError):
            c.put(k, {}, {bad: f})


def block(token, value=0.5):
    return f"Affinity: -5\nCNNscore: {value}\nCNNaffinity: 6\n## {token} 0 1\n"


def test_named_scores_reordered():
    values = parse_named_scores("## Name terms\n" + block("b", 0.8) + block("a", 0.2), ["a", "b"])
    assert values["a"]["gnina_cnnscore"] == 0.2


@pytest.mark.parametrize(
    "output",
    [block("a"), block("a") + block("a"), block("a") + block("x"), block("a") + block("b") + "CNNscore: .4\n"],
)
def test_named_scores_reject_ambiguous(output):
    with pytest.raises(RescoringError):
        parse_named_scores(output, ["a", "b"])


def test_named_batch_and_reuse(tmp_path):
    exe = tmp_path / "gnina"
    exe.write_text(
        f"#!{sys.executable}\n"
        + """
import sys,pathlib
args=sys.argv[1:]
if args==['--version']:
 print('fake');sys.exit(0)
assert '--score_only' in args and '--no_gpu' in args and '--out' not in args
s=pathlib.Path(args[args.index('--ligand')+1]).read_text()
for record in reversed(s.split('$$$$')[:-1]):
 name=record.strip().splitlines()[0]
 print('Affinity: -5\\nCNNscore: .5\\nCNNaffinity: 6\\n## '+name+' 0 1')
"""
    )
    exe.chmod(0o755)
    rec = tmp_path / "receptor.pdb"
    rec.write_text("fake")
    f = frame()
    before = [m.ToBinary(Chem.PropertyPickleOptions.AllProps) for m in f.mol]
    scorer = GninaRescorer(exe, batch_size=2, reuse_cache_dir=tmp_path / "cache")
    cold = scorer.rescore(f, {"R": rec})
    warm = scorer.rescore(f, {"R": rec})
    assert cold.columns.tolist() == warm.columns.tolist()
    assert cold.gnina_cnnscore.tolist() == warm.gnina_cnnscore.tolist() == [0.5] * 3
    assert len(cold.attrs["gnina_provenance"]["calls"]) == 2
    assert not warm.attrs["gnina_provenance"]["calls"]
    assert all(p["reuse"]["hit"] for p in warm.attrs["gnina_provenance"]["poses"].values())
    f.at[0, "mol"].GetConformer().SetAtomPosition(0, (9, 9, 9))
    changed = scorer.rescore(f, {"R": rec})
    assert len(changed.attrs["gnina_provenance"]["calls"]) == 1
    assert before[1:] == [m.ToBinary(Chem.PropertyPickleOptions.AllProps) for m in f.mol][1:]
    rec.write_text("changed")
    changed = scorer.rescore(f, {"R": rec})
    assert len(changed.attrs["gnina_provenance"]["calls"]) == 2


def test_quality_report_reuse_and_policy(tmp_path, monkeypatch):
    calls = []

    class Fake:
        def __init__(self, config):
            self.config = {"preset": config}

        def bust(self, **kwargs):
            calls.append(kwargs)
            return pd.DataFrame([{"good": True, "clash": False, "distance": 1.234, "missing": float("nan")}])

    monkeypatch.setitem(sys.modules, "posebusters", types.SimpleNamespace(PoseBusters=Fake))
    f = frame()
    rec = tmp_path / "r.pdb"
    rec.write_text("receptor")
    a = check_pose_quality(f, {"R": rec}, reuse_cache_dir=tmp_path / "cache")
    assert a.select(["good"]) == ["p0", "p1", "p2"]
    assert a.select(["clash"]) == a.select(["missing"]) == a.select(["unknown"]) == []
    assert len(calls) == 1  # identical molecules share diagnostics, preserve distinct IDs
    b = check_pose_quality(f, {"R": rec}, reuse_cache_dir=tmp_path / "cache")
    assert len(calls) == 1 and all(r["reuse"]["hit"] for r in b.records)
    assert b.records[0]["diagnostics"]["distance"] == 1.234
    b.export(tmp_path / "full.json")
    assert json.loads((tmp_path / "full.json").read_text())["records"][0]["diagnostics"]["missing"] is None
    rec.write_text("different")
    check_pose_quality(f, {"R": rec}, reuse_cache_dir=tmp_path / "cache")
    assert len(calls) == 2
    f.at[0, "mol"] = None
    error = check_pose_quality(f, {"R": rec}, reuse_cache_dir=tmp_path / "cache", on_error="record")
    assert error.records[0]["status"] == "error" and "p0" not in error.select(["good"])


def test_vina_context_keys_eviction_and_failure(tmp_path):
    vina_cache.clear_contexts()

    class Fake:
        created = []

        def __init__(self, **kw):
            self.kw = kw
            self.maps = 0
            Fake.created.append(self)

        def set_receptor(self, receptor):
            self.receptor = Path(receptor).read_bytes()

        def compute_vina_maps(self, **kw):
            self.maps += 1

    r = tmp_path / "r.pdbqt"
    r.write_text("receptor")
    opts = dict(center=[1, 2, 3], size=[10, 10, 10], sf_name="vina", cpu=1, seed=42, verbosity=0, no_refine=False)
    with vina_cache.context(Fake, r, **opts) as (a, meta):
        assert not meta["hit"]
    with vina_cache.context(Fake, r, **opts) as (b, meta):
        assert meta["hit"] and a is b and b.maps == 1
    with pytest.raises(RuntimeError):
        with vina_cache.context(Fake, r, **opts):
            raise RuntimeError("interrupted")
    with vina_cache.context(Fake, r, **opts) as (b, meta):
        assert not meta["hit"]
    for seed in [43, 44, 45]:
        with vina_cache.context(Fake, r, **{**opts, "seed": seed}):
            pass
    assert len(vina_cache._CONTEXTS) == 2
    with pytest.raises(ValueError):
        with vina_cache.context(Fake, r, **{**opts, "seed": 0}):
            pass
    vina_cache.clear_contexts()


def test_namespace_isolation(tmp_path):
    from prodock.core import ProDockPipeline

    a = ProDockPipeline(tmp_path, run_namespace="seed42", log_colored=False)
    b = ProDockPipeline(tmp_path, run_namespace="seed43", log_colored=False)
    assert a.project_dir != b.project_dir
    assert a.project_dir == tmp_path / "runs" / "seed42"
    with pytest.raises(ValueError):
        ProDockPipeline(tmp_path, run_namespace="../bad")


def test_preparation_reuse(tmp_path):
    from prodock.preprocess.ligand.reuse import prepare_cached
    from prodock.reuse import file_hash

    a = prepare_cached("CCO", tmp_path / "a", name="ethanol", seed=42, cache_dir=tmp_path / "cache")
    b = prepare_cached("CCO", tmp_path / "b", name="ethanol", seed=42, cache_dir=tmp_path / "cache")
    assert not a["reuse"]["hit"] and b["reuse"]["hit"]
    assert a["hashes"] == b["hashes"]
    assert all(file_hash(p) == b["hashes"][n] for n, p in b["paths"].items())
    c = prepare_cached("CCN", tmp_path / "c", name="ethanol", seed=42, cache_dir=tmp_path / "cache")
    assert not c["reuse"]["hit"]
    with pytest.raises(FileExistsError):
        prepare_cached("CCO", tmp_path / "a", name="x", cache_dir=tmp_path / "cache")


def test_docking_reuse_dependencies_and_failures(tmp_path):
    from prodock.dock.reuse import run_cached_task

    r = tmp_path / "r.pdbqt"
    ligand_path = tmp_path / "l.pdbqt"
    r.write_text("r")
    ligand_path.write_text("l")
    task = dict(
        job_id="R:vina:L",
        receptor_id="R",
        ligand_id="L",
        engine_name="vina",
        receptor=str(r),
        ligand=str(ligand_path),
        seed=42,
        cpu=1,
        center=[0, 0, 0],
        size=[10, 10, 10],
        out_path=str(tmp_path / "output.pdbqt"),
        log_path=str(tmp_path / "log"),
        reuse_cache_dir=str(tmp_path / "cache"),
    )
    calls = []

    def runner(request):
        calls.append(request)
        Path(request["out_path"]).write_text(Path(request["ligand"]).read_text() + " poses")
        return {"success": True, "metadata": {}, "out_path": request["out_path"]}

    a = run_cached_task(task, runner)
    b = run_cached_task(task, runner)
    assert len(calls) == 1 and not a["metadata"]["reuse"]["hit"] and b["metadata"]["reuse"]["hit"]
    ligand_path.write_text("other")
    run_cached_task(task, runner)
    assert len(calls) == 2
    run_cached_task({**task, "seed": 43}, runner)
    assert len(calls) == 3
    run_cached_task({**task, "engine_options": {"seed": 0}}, runner)
    run_cached_task({**task, "engine_options": {"seed": 0}}, runner)
    assert len(calls) == 5

    def failed(request):
        calls.append(request)
        return {"success": False, "metadata": {}}

    failtask = {**task, "seed": 99}
    assert not run_cached_task(failtask, failed)["success"]
    assert not run_cached_task(failtask, failed)["success"]
    assert len(calls) == 7


def test_current_run_crawl_excludes_stale_files(tmp_path, monkeypatch):
    from prodock.core import ProDockPipeline
    import prodock.core as core
    from prodock.dock.batch import DockResult

    pipeline = ProDockPipeline(tmp_path, run_namespace="run", log_colored=False)
    seen = []

    class Crawler:
        def __init__(self, roots, engine=None):
            seen.append((roots, engine))

        def crawl_mols(self, **kw):
            return pd.DataFrame([dict(mol=molecule(), pose_rank=1)])

    monkeypatch.setattr(core, "PoseCrawler", Crawler)
    pipeline._current_pose_results = [
        DockResult("a", "R", "vina", "L", True, "ok.pdbqt", None),
        DockResult("b", "R", "vina", "OLD", False, "stale.pdbqt", None),
    ]
    result = pipeline.crawl_poses()
    assert seen == [(["ok.pdbqt"], "vina")]
    assert result.ligand_id.tolist() == ["L"] and result.receptor_id.tolist() == ["R"]


def test_interaction_successful_empty_and_failure_reuse(tmp_path):
    from prodock.postprocess.interaction.reuse import cached_interactions
    from prodock.postprocess.interaction.models import PoseInteractionTableResult
    from prodock.postprocess.interaction.flatten import POSE_EVENT_COLUMNS, POSE_SUMMARY_COLUMNS

    calls = []
    fail = [False]

    def runner(*, poses, receptor_pdb_by_id, **opts):
        calls.append(len(poses))
        ev = [dict(zip(POSE_EVENT_COLUMNS, [pid, None, None, False])) for pid in poses.pose_id]
        sm = [dict(zip(POSE_SUMMARY_COLUMNS, [pid, None, None, None, None, False])) for pid in poses.pose_id]
        errors = [{"batch_pose_ids": poses.pose_id.tolist(), "message": "failed"}] if fail[0] else []
        return PoseInteractionTableResult(
            merged_df=poses,
            interaction_df=pd.DataFrame(ev),
            summary_df=pd.DataFrame(sm),
            settings={"count": True},
            errors=errors,
        )

    rec = tmp_path / "r.pdb"
    rec.write_text("r")
    f = frame()
    # Logical identities must remain unique, including repeated same-molecule poses.
    for mol in f.mol:
        mol.SetProp("source_file", "/run/old/pose.pdbqt")
    a = cached_interactions(runner, poses=f, receptor_pdb_by_id={"R": rec}, cache_dir=tmp_path / "cache")
    for mol in f.mol:
        mol.SetProp("source_file", "/run/new/pose.pdbqt")
    b = cached_interactions(runner, poses=f, receptor_pdb_by_id={"R": rec}, cache_dir=tmp_path / "cache")
    assert calls == [3] and b.settings["reuse"]["hits"] == 3
    assert all(m.GetProp("source_file") == "/run/new/pose.pdbqt" for m in b.merged_df.mol)
    pd.testing.assert_frame_equal(a.interaction_df, b.interaction_df)
    rec.write_text("changed")
    fail[0] = True
    for _ in range(2):
        error = cached_interactions(runner, poses=f, receptor_pdb_by_id={"R": rec}, cache_dir=tmp_path / "cache")
        assert error.errors and error.settings["reuse"]["hits"] == 0
    assert calls == [3, 3, 3]


def test_interaction_float_rank_and_nonstandard_index(tmp_path):
    from prodock.postprocess.interaction.reuse import cached_interactions
    from prodock.postprocess.interaction.models import PoseInteractionTableResult

    calls = []

    def runner(*, poses, **kwargs):
        calls.append(poses.copy())
        return PoseInteractionTableResult(
            merged_df=poses,
            summary_df=pd.DataFrame(columns=["pose_id"]),
            interaction_df=pd.DataFrame(columns=["pose_id"]),
        )

    f = frame()
    f["pose_rank"] = f.pose_rank.astype(float)
    rec = tmp_path / "r.pdb"
    rec.write_text("r")
    cached_interactions(runner, poses=f, receptor_pdb_by_id={"R": rec}, cache_dir=tmp_path / "cache")
    assert calls[0].pose_id.tolist() == ["R__L__vina__pose1.0", "R__L__vina__pose2.0", "R__L__vina__pose3.0"]
    f.index = [2, 1, 0]
    result = cached_interactions(runner, poses=f, receptor_pdb_by_id={"R": rec}, cache_dir=tmp_path / "cache")
    assert calls[1].index.tolist() == [2, 1, 0] and result.merged_df is f


def test_cache_preserves_and_checks_payload_order(tmp_path):
    cache = ArtifactCache(tmp_path / "cache")
    key = content_key({"test": "order"})
    payload = {"z": [{"last": 1, "first": 2}], "a": 3}
    with cache.lock(key):
        cache.put(key, payload)
    value = cache.get(key)[0]
    assert list(value) == ["z", "a"] and list(value["z"][0]) == ["last", "first"]
    path = cache.root / key / "manifest.json"
    record = json.loads(path.read_text())
    record["payload"] = {"a": 3, "z": [{"last": 1, "first": 2}]}
    path.write_text(json.dumps(record))
    assert cache.get(key) is None
