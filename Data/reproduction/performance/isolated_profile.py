"""Parallel profiling with plain RDKit binary transport and serial ProLIF workers.

No ProLIF molecules, fingerprints or bound methods cross a process boundary.
Inputs retain double-precision coordinates and all RDKit properties. Each worker
constructs its own profiler; only ordinary Python event/summary records return.
"""

import os
import atexit
import concurrent.futures
import hashlib
import pandas as pd
from rdkit import Chem
from prodock.postprocess.interaction.core import extract_pose_table_interactions as serial_extract

_POOL = None
_WORKERS = None


def close_pool():
    global _POOL, _WORKERS
    if _POOL is not None:
        _POOL.shutdown(wait=True)
        _POOL = None
        _WORKERS = None


atexit.register(close_pool)


def _work(task):
    rows, receptors, kwargs = task
    for row in rows:
        blob = row.pop("_rdkit_binary")
        digest = row.pop("_coordinate_digest")
        row["mol"] = Chem.Mol(blob)
        assert (
            hashlib.sha256(row["mol"].GetConformer().GetPositions().tobytes()).hexdigest() == digest
        ), "Coordinate transport changed"
    kwargs = dict(kwargs)
    kwargs.update(n_jobs=1, ultra_safe=False)
    result = serial_extract(pd.DataFrame(rows), receptors, **kwargs)
    assert result.settings["effective_n_jobs"] == 1 and result.settings["ultra_safe"] is False
    return {
        "events": result.interaction_dict(),
        "details": result.summary_dict(kind="detail"),
        "summary_ids": list(result.summary_df.pose_id),
        "errors": result.errors,
        "pid": os.getpid(),
    }


class Result:
    def __init__(self, events, details, summaries, errors, workers, batch_size, pids):
        self.events = events
        self.details = details
        self.summary_df = pd.DataFrame({"pose_id": summaries})
        self.errors = errors
        self.batch_size = batch_size
        self.settings = {
            "effective_n_jobs": workers,
            "ultra_safe": False,
            "parallel_backend": "external_processes_plain_binary_transport",
            "internal_prolif_workers": 1,
            "worker_pids": sorted(pids),
        }

    def interaction_dict(self):
        return self.events

    def summary_dict(self, kind="detail"):
        assert kind == "detail"
        return self.details


def extract(poses, receptors, **kwargs):
    global _POOL, _WORKERS
    workers = kwargs.get("n_jobs", 1)
    size = kwargs.get("batch_size", 64)
    if kwargs.get("ultra_safe", True) or workers == 1:
        return serial_extract(poses, receptors, **kwargs)
    assert workers >= 1 and size >= 1
    if _POOL is None or _WORKERS != workers:
        close_pool()
        _POOL = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
        _WORKERS = workers
    flags = int(Chem.PropertyPickleOptions.AllProps) | int(Chem.PropertyPickleOptions.CoordsAsDouble)
    rows = []
    for row in poses.to_dict(orient="records"):
        mol = row.pop("mol")
        row["_rdkit_binary"] = mol.ToBinary(flags)
        row["_coordinate_digest"] = hashlib.sha256(mol.GetConformer().GetPositions().tobytes()).hexdigest()
        rows.append(row)
    tasks = [(rows[i : i + size], receptors, dict(kwargs)) for i in range(0, len(rows), size)]
    futures = {_POOL.submit(_work, t): [row["pose_id"] for row in t[0]] for t in tasks}
    events = {}
    details = {}
    summary = []
    errors = []
    pids = set()
    for future in concurrent.futures.as_completed(futures):
        ids = futures[future]
        try:
            value = future.result()
        except Exception as e:
            errors.append(
                {"batch_pose_ids": ids, "message": repr(e), "scope": "isolated profiling worker failed"}
            )
            continue
        assert not set(events) & set(value["events"]) and set(value["events"]) <= set(ids)
        events.update(value["events"])
        details.update(value["details"])
        summary.extend(value["summary_ids"])
        errors.extend(value["errors"])
        pids.add(value["pid"])
    assert len(set(summary)) == len(summary)
    return Result(events, details, summary, errors, workers, size, pids)
