"""Optional bounded CPU execution for the preserved receptor recipe.

Preparation and conversion retain their existing scientific settings. A prepared
or converted record is not a claim of chemical suitability or docking quality.
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from copy import deepcopy
import hashlib
import multiprocessing
import os
from pathlib import Path
import time


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _overlap(first, second):
    return first == second or first in second.parents or second in first.parents


def _requests(tasks, cache_dir, workers, cpu_budget, meeko):
    from prodock.dock.runtime import cpu_allocation

    allocation = cpu_allocation(cpu_budget)
    if workers > allocation:
        raise ValueError("workers exceeds allocated CPUs")
    cache = Path(cache_dir).resolve()
    result, identities, destinations = [], set(), []
    for item in tasks:
        if not isinstance(item, Mapping):
            raise TypeError("Each receptor task must be a mapping")
        unknown = set(item) - {"task_id", "input_pdb", "output_directory", "options", "input_sha256"}
        if unknown:
            raise ValueError(f"Unknown task fields: {sorted(unknown)}")
        task_id = item["task_id"]
        if not isinstance(task_id, str) or not task_id or task_id in identities:
            raise ValueError("task_id must be a unique nonempty string")
        source = Path(item["input_pdb"]).resolve()
        destination = Path(item["output_directory"]).absolute()
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        destination = destination.resolve()
        if _overlap(destination, cache) or any(_overlap(destination, p) for p in destinations):
            raise ValueError("Output directories must be separate from each other and the cache")
        options = deepcopy(dict(item.get("options") or {}))
        if set(options) & {"input_pdb", "output_directory", "cache_dir"}:
            raise ValueError("Managed paths must be task fields, not preparation options")
        if options.get("platform", "CPU") != "CPU":
            raise ValueError("Receptor batch execution currently supports CPU only")
        threads = _positive(options.get("threads", 2), "threads")
        properties = options.get("platform_properties") or {}
        actual_threads = properties.get("Threads", threads)
        if (
            isinstance(actual_threads, bool)
            or str(actual_threads) != str(int(actual_threads))
            or int(actual_threads) < 1
        ):
            raise ValueError("Platform Threads must be a positive integer")
        if workers * max(threads, int(actual_threads)) > allocation:
            raise ValueError("workers times receptor threads exceeds allocated CPUs")
        digest = item.get("input_sha256")
        if digest is not None and (
            not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("input_sha256 must be a lowercase SHA256 digest")
        identities.add(task_id)
        destinations.append(destination)
        result.append(
            {
                "task_id": task_id,
                "input_pdb": str(source),
                "output_directory": str(destination),
                "cache_dir": str(cache),
                "options": options,
                "input_sha256": digest,
                "meeko": meeko,
            }
        )
    for item in result:
        if any(_overlap(Path(item["input_pdb"]), p) for p in destinations):
            raise ValueError("Input structures must be outside every output directory")
    return result


def _worker_init():
    # PDBFixer creates auxiliary CPU contexts separately from the final minimizer.
    os.environ["OPENMM_CPU_THREADS"] = "1"


def _run_request(request):
    from .reuse import prepare_preserved_cached
    from .meeko_templates import prepare_meeko_receptor

    start = time.monotonic()
    result = {
        "task_id": request["task_id"],
        "input_pdb": request["input_pdb"],
        "output_directory": request["output_directory"],
        "status": "failed",
    }
    stage = "preparation"
    try:
        source = Path(request["input_pdb"])
        expected = request["input_sha256"]
        if expected is not None and hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError("Input digest differs from declared task")
        folder = Path(request["output_directory"])
        # Reserve exclusively even when another campaign targets this directory.
        folder.mkdir(parents=True, exist_ok=False)
        preparation = prepare_preserved_cached(
            source, folder / "prepared", cache_dir=request["cache_dir"], **request["options"]
        )
        result["preparation"] = preparation
        result["status"] = "prepared"
        if request["meeko"]:
            stage = "conversion"
            result["conversion"] = prepare_meeko_receptor(
                preparation["receptor_pdb"], folder / "meeko", timeout=request["meeko_timeout"]
            )
            result["status"] = "converted"
        if expected is not None and hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError("Input digest changed during task")
    except Exception as exc:
        result.update(status="failed", failed_stage=stage, error_type=type(exc).__name__, error=str(exc))
    result["elapsed_seconds"] = time.monotonic() - start
    return result


def prepare_preserved_batch(
    tasks,
    *,
    cache_dir,
    workers=1,
    max_pending=None,
    cpu_budget=None,
    meeko=False,
    meeko_timeout=600,
    scheduling="input",
):
    """Run independent receptor requests with reusable spawned CPU workers.

    Tasks contain unique ``task_id``, ``input_pdb``, ``output_directory`` and
    optional ``options``/``input_sha256``. Each output directory contains
    ``prepared/`` and, when requested, ``meeko/``. Existing directories are never
    reused. Options pass unchanged to :func:`prepare_preserved_cached`.

    Returns one record per request, in input order, including failures. Successful
    preparation is retained if later conversion fails. Cache verification remains
    active on every call. No implicit chain selection or scientific fallback is
    added. Invalid identities/resource settings fail before dispatch.

    At most ``max_pending`` tasks are submitted (default twice ``workers``).
    Metadata are collected before dispatch; molecular data stay in workers/files.
    ``scheduling="largest_first"`` optionally dispatches larger input files first
    (stable ties), using file size only, never observed outcomes or reference
    ligands. Returned records retain input order. The default is input order.
    Workers live for this call only. On interruption queued work is cancelled;
    already-running preparations finish before pool shutdown. Completed artifacts
    and valid cache entries remain available. Call from a guarded main entrypoint
    when using Python's spawn-based multiprocessing.
    """
    workers = _positive(workers, "workers")
    pending_limit = 2 * workers if max_pending is None else _positive(max_pending, "max_pending")
    if pending_limit < workers:
        raise ValueError("max_pending must be at least workers")
    if type(meeko) is not bool:
        raise ValueError("meeko must be a boolean")
    _positive(meeko_timeout, "meeko_timeout")
    if scheduling not in {"input", "largest_first"}:
        raise ValueError("scheduling must be input or largest_first")
    requests = _requests(tasks, cache_dir, workers, cpu_budget, meeko)
    if not requests:
        return []
    for request in requests:
        request["meeko_timeout"] = meeko_timeout
    dispatch_order = list(range(len(requests)))
    if scheduling == "largest_first":

        def priority(index):
            try:
                size = Path(requests[index]["input_pdb"]).stat().st_size
            except OSError:
                # Keep inaccessible inputs in the ledger; workers report errors.
                size = -1
            return (-size, index)

        dispatch_order.sort(key=priority)
    outputs = [None] * len(requests)
    pool = ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=_worker_init
    )
    pending, position = {}, 0
    try:
        while position < len(requests) or pending:
            while position < len(requests) and len(pending) < pending_limit:
                index = dispatch_order[position]
                pending[pool.submit(_run_request, requests[index])] = index
                position += 1
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                index = pending.pop(future)
                outputs[index] = future.result()
    except BaseException:
        for future in pending:
            future.cancel()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return outputs
