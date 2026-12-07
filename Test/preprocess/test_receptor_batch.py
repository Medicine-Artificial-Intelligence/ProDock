from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import pytest
from prodock.preprocess.receptor import batch


def task(tmp_path, name="one", **options):
    return {
        "task_id": name,
        "input_pdb": str(tmp_path / "input.pdb"),
        "output_directory": str(tmp_path / name),
        "options": {"threads": 1, **options},
    }


@pytest.fixture(autouse=True)
def allocation(monkeypatch):
    import prodock.dock.runtime as runtime

    monkeypatch.setattr(runtime, "cpu_allocation", lambda explicit: 4 if explicit is None else min(4, explicit))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"workers": 0},
        {"workers": True},
        {"workers": 5},
        {"workers": 2, "max_pending": 1},
        {"meeko": "yes"},
        {"meeko_timeout": 0},
        {"workers": 2, "cpu_budget": 1},
    ],
)
def test_invalid_batch_settings_prevent_outputs(tmp_path, kwargs):
    with pytest.raises(ValueError):
        batch.prepare_preserved_batch([task(tmp_path)], cache_dir=tmp_path / "cache", **kwargs)
    assert not (tmp_path / "one").exists()


@pytest.mark.parametrize(
    "options",
    [
        {"platform": "CUDA"},
        {"threads": 0},
        {"threads": True},
        {"threads": 3},
        {"platform_properties": {"Threads": "4"}},
        {"output_directory": "elsewhere"},
    ],
)
def test_resource_and_path_bypass_rejected(tmp_path, options):
    with pytest.raises(ValueError):
        batch.prepare_preserved_batch([task(tmp_path, **options)], cache_dir=tmp_path / "cache", workers=2)
    assert not (tmp_path / "one").exists()


def test_duplicate_identity_or_overlapping_paths(tmp_path):
    a = task(tmp_path)
    b = task(tmp_path, "two")
    b["task_id"] = "one"
    with pytest.raises(ValueError, match="task_id"):
        batch.prepare_preserved_batch([a, b], cache_dir=tmp_path / "cache")
    b["task_id"] = "two"
    b["output_directory"] = str(tmp_path / "one/child")
    with pytest.raises(ValueError, match="separate"):
        batch.prepare_preserved_batch([a, b], cache_dir=tmp_path / "cache")
    with pytest.raises(ValueError, match="separate"):
        batch.prepare_preserved_batch([a], cache_dir=tmp_path / "one/cache")
    assert not (tmp_path / "one").exists()


def test_existing_directory_not_overwritten(tmp_path):
    (tmp_path / "one").mkdir()
    (tmp_path / "one/keep").write_text("old")
    with pytest.raises(FileExistsError):
        batch.prepare_preserved_batch([task(tmp_path)], cache_dir=tmp_path / "cache")
    assert (tmp_path / "one/keep").read_text() == "old"


def test_order_bounded_submission_and_worker_failure(tmp_path, monkeypatch):
    events = []
    outstanding = [0]
    peak = [0]

    class Pool(ThreadPoolExecutor):
        def __init__(self, *, max_workers, mp_context, initializer):
            super().__init__(max_workers=max_workers)

        def submit(self, fn, request):
            outstanding[0] += 1
            peak[0] = max(peak[0], outstanding[0])
            f = super().submit(fn, request)
            f.add_done_callback(lambda _: outstanding.__setitem__(0, outstanding[0] - 1))
            return f

    def run(r):
        time.sleep(0.04 if r["task_id"] == "0" else 0.005)
        events.append(r["task_id"])
        return {"task_id": r["task_id"], "status": "failed" if r["task_id"] == "3" else "prepared"}

    monkeypatch.setattr(batch, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(batch, "_run_request", run)
    result = batch.prepare_preserved_batch(
        [task(tmp_path, str(i)) for i in range(12)], cache_dir=tmp_path / "cache", workers=2, max_pending=3
    )
    assert [r["task_id"] for r in result] == list(map(str, range(12)))
    assert result[3]["status"] == "failed" and result[-1]["status"] == "prepared"
    assert peak[0] <= 3 and events[0] != "0"


def test_conversion_failure_preserves_preparation(tmp_path, monkeypatch):
    from prodock.preprocess.receptor import reuse, meeko_templates

    src = tmp_path / "input.pdb"
    src.write_text("test")

    def prepare(source, dest, **kw):
        dest.mkdir()
        (dest / "receptor.pdb").write_text("prepared")
        return {"receptor_pdb": str(dest / "receptor.pdb")}

    def convert(*a, **k):
        raise ValueError("unsupported template")

    monkeypatch.setattr(reuse, "prepare_preserved_cached", prepare)
    monkeypatch.setattr(meeko_templates, "prepare_meeko_receptor", convert)
    r = batch._requests([task(tmp_path)], tmp_path / "cache", 1, 4, True)[0]
    r["meeko_timeout"] = 600
    result = batch._run_request(r)
    assert result["status"] == "failed" and result["failed_stage"] == "conversion"
    assert Path(result["preparation"]["receptor_pdb"]).read_text() == "prepared"


def test_bad_input_hash_does_not_publish(tmp_path):
    (tmp_path / "input.pdb").write_text("wrong bytes")
    r = batch._requests([{**task(tmp_path), "input_sha256": "0" * 64}], tmp_path / "cache", 1, 4, False)[0]
    result = batch._run_request(r)
    assert result["status"] == "failed" and "digest" in result["error"]
    assert not (tmp_path / "one").exists()


def test_interrupt_shuts_down_pool(tmp_path, monkeypatch):
    shutdown = []

    class Pool(ThreadPoolExecutor):
        def __init__(self, **kw):
            super().__init__(max_workers=1)

        def shutdown(self, **kw):
            shutdown.append(kw)
            return super().shutdown(**kw)

    def interrupted(r):
        raise KeyboardInterrupt()

    monkeypatch.setattr(batch, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(batch, "_run_request", interrupted)
    with pytest.raises(KeyboardInterrupt):
        batch.prepare_preserved_batch([task(tmp_path)], cache_dir=tmp_path / "cache")
    assert shutdown == [{"wait": True, "cancel_futures": True}]


def test_largest_first_uses_file_size_and_returns_input_order(tmp_path, monkeypatch):
    submitted = []

    class Pool(ThreadPoolExecutor):
        def __init__(self, **kw):
            super().__init__(max_workers=1)

        def submit(self, fn, request):
            submitted.append(request["task_id"])
            return super().submit(fn, request)

    monkeypatch.setattr(batch, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(batch, "_run_request", lambda r: {"task_id": r["task_id"]})
    tasks = []
    for index, size in enumerate([1, 20, 5, 20]):
        p = tmp_path / f"input{index}.pdb"
        p.write_text("X" * size)
        tasks.append({**task(tmp_path, str(index)), "input_pdb": str(p)})
    tasks.append({**task(tmp_path, "missing"), "input_pdb": str(tmp_path / "missing.pdb")})
    result = batch.prepare_preserved_batch(
        tasks, cache_dir=tmp_path / "cache", workers=1, max_pending=2, scheduling="largest_first"
    )
    assert submitted == ["1", "3", "2", "0", "missing"]
    assert [r["task_id"] for r in result] == ["0", "1", "2", "3", "missing"]


def test_unknown_scheduling_rejected_before_dispatch(tmp_path):
    with pytest.raises(ValueError, match="scheduling"):
        batch.prepare_preserved_batch([task(tmp_path)], cache_dir=tmp_path / "cache", scheduling="fastest_result")
    assert not (tmp_path / "one").exists()
