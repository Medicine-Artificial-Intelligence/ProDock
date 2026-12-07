"""Opt-in CPU preparation/docking overlap with a single parent resource owner.

The chemistry worker and docking worker are the normal public implementations.
Only dispatch order changes. Every original input is declared before work and
every engine request ends as completed, failed, unsupported or interrupted.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import copy
from dataclasses import asdict, is_dataclass
from importlib import metadata
import fcntl
import hashlib
import json
import math
import multiprocessing
import time
from pathlib import Path
import uuid

from prodock.dock.batch import (
    DockResult,
    DockTask,
    cancellable_worker_batch,
    prepare_execution_payload,
    validate_worker_result,
)
from prodock.dock.pool_control import cancelling_pool, worker_cancellation
from prodock.dock.runtime import (
    Checkpoint,
    IdentitySnapshot,
    atomic_json,
    cpu_allocation,
    gpu_device,
    task_identity,
)


def _json_value(value):
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return _json_value(asdict(value))
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported streaming recipe value: {type(value).__name__}")


def _hash(value):
    return hashlib.sha256(
        json.dumps(_json_value(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _preparation_worker(config, record, receipt_path, identity):
    from prodock.preprocess.ligand.prep import _process_record_task

    with worker_cancellation():
        started = time.monotonic()
        result = _process_record_task(config, record)
        # Persist before returning to the parent: a killed scheduler can recover
        # completed preparation without depending on future delivery.
        atomic_json(
            receipt_path,
            {"identity": identity, "record": _json_value(result), "elapsed_seconds": time.monotonic() - started},
        )
        return result


class StreamingExecution:
    """One allocation, one process pool, and an explicit CPU token count.

    Ordinary preparation reserves one CPU. Speculative fallback embeddings
    acquire additional capacity without waiting, or run serially in seed order.
    Docking and fallback threads share the same process-safe reservations.
    """

    CPU_ENGINES = {
        "vina",
        "smina",
        "qvina",
        "qvina-w",
        "gnina",
        "gnina-1.3.3",
        "gnina-1.3.3-fast",
        "gnina-1.3.3-default1.0",
    }
    EXECUTION_OPTIONS = {"cpu_budget", "checkpoint_path", "resume", "manifest_path", "ordered", "timeout"}

    def __init__(self, pipeline, receptor_specs):
        self.pipeline = pipeline
        self.receptors = list(receptor_specs)
        self.options = dict(pipeline.docking_execution)
        unknown = set(self.options) - self.EXECUTION_OPTIONS
        if unknown:
            raise ValueError(f"Streaming does not support execution options: {sorted(unknown)}")
        if "resume" in self.options and type(self.options["resume"]) is not bool:
            raise ValueError("Streaming resume must be a boolean")
        timeout = self.options.get("timeout")
        if timeout is not None and (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("Streaming timeout must be finite and positive")
        if pipeline.ligand_states and pipeline.ligand_states.get("policy", "input") != "input":
            raise ValueError("Streaming currently supports only the supplied chemical state")
        if self.options.get("ordered", True) is not True:
            raise ValueError("Streaming returns canonical campaign order; ordered must be true")
        self.allocation = cpu_allocation(self.options.get("cpu_budget"))
        for name in ("ligand_workers", "ligand_embedding_workers", "n_jobs"):
            if type(getattr(pipeline, name)) is not int or getattr(pipeline, name) < 1:
                raise ValueError(f"Streaming {name} must be a positive integer")
        self.prep_tokens = 1
        if pipeline.ligand_embedding_workers > self.allocation:
            raise ValueError("Preparation embedding workers exceed the shared CPU allocation")
        self.max_prep = min(pipeline.ligand_workers, self.allocation)
        from prodock.preprocess.ligand.capacity import CpuReservations

        self.budget = CpuReservations(self.allocation, multiprocessing.get_context("spawn"))
        self.max_dock = min(pipeline.n_jobs, self.allocation)
        self.ready_limit = max(2, 2 * self.max_dock)
        self.root = pipeline.project_dir / ".streaming"
        self.manifest_path = Path(self.options.get("manifest_path") or self.root / "execution.json")
        self.checkpoint_path = Path(self.options.get("checkpoint_path") or self.root / "docking.sqlite")
        self.resume = self.options.get("resume", True)
        self.results = []
        self.lock = None
        self.entries = []
        self.parents = []
        self.started = time.monotonic()
        self.finalized = False
        self.declaration_complete = False
        self.peak_tokens = 0
        self.submitted_task_seconds = {"preparation": 0.0, "docking": 0.0}

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = (self.root / "owner.lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            self.lock = None
            raise RuntimeError("Another streaming coordinator owns this project") from None
        return self

    def __exit__(self, kind, error, tb):
        try:
            if self.parents and not self.finalized:
                for row in self.parents:
                    if row["status"] in {"pending", "running"}:
                        row["status"] = "interrupted"
                for row in self.entries:
                    if row["status"] in {"pending", "awaiting_preparation", "running"}:
                        row["status"] = "interrupted"
                self._save(error=repr(error) if error else None)
        finally:
            if self.lock is not None:
                fcntl.flock(self.lock, fcntl.LOCK_UN)
                self.lock.close()
        return False

    def _save(self, **extra):
        atomic_json(
            self.manifest_path,
            _json_value({
                "schema": "prodock.pipeline-stream.v1",
                "declaration_complete": self.declaration_complete,
                "execution_finalized": self.finalized,
                "cpu_allocation": self.allocation,
                "peak_reserved_cpus": self.budget.snapshot()[1],
                "current_reserved_cpus": self.budget.snapshot()[0],
                "reservation_policy": "one_base_cpu_plus_nonblocking_retry_capacity",
                "elapsed_seconds": time.monotonic() - self.started,
                "submitted_task_seconds": self.submitted_task_seconds,
                "timing_note": (
                    "Submission-to-observed-completion intervals include startup and queue overhead; these are"
                    " neither CPU time nor additive wall time"
                ),
                "parents": self.parents,
                "tasks": self.entries,
                **extra,
            }),
        )

    def reserve(self, preparer, selected):
        """Freeze names, recipes and all parent/task identities before effects."""
        from prodock.preprocess.ligand.prep import _sanitize_filename

        if self.lock is None:
            raise RuntimeError("StreamingExecution must own its project lock")
        if preparer.output_dir is None or preparer._output_format not in {"sdf", "pdbqt"}:
            raise ValueError("Streaming requires published SDF or PDBQT preparation")
        if not (
            preparer._preparation_profile == "robust"
            and preparer._embed3d
            and preparer._optimize
            and preparer._add_hs
            and preparer._embed_algorithm == "ETKDGv3"
            and preparer._opt_method.upper() == "MMFF94"
        ):
            raise ValueError("Streaming currently requires the audited preparation recipe")
        self.config = {
            k: v
            for k, v in preparer.__dict__.items()
            if k not in {"_records", "_executor", "_processing_dispatch"}
        }
        self.snapshot = IdentitySnapshot()
        package = Path(__file__).resolve().parent
        self.prep_sources = {str(p): self.snapshot.digest(p) for p in sorted(package.rglob("*.py"))}
        versions = {}
        for name in ("rdkit", "meeko", "numpy", "openbabel-wheel"):
            try:
                versions[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                versions[name] = None
        self.recipe = _hash(
            {"config": self.config, "sources": self.prep_sources, "versions": versions, "inputs": selected}
        )
        header_path = self.root / "preparation-declaration.json"
        previous = json.loads(header_path.read_text()) if header_path.exists() else None
        if previous and previous["recipe"] != self.recipe:
            raise ValueError(
                "Streaming preparation recipe/input/source changed; use a new project or run_namespace"
            )
        if previous and not self.resume:
            raise ValueError("Existing streaming declaration requires resume or a new run_namespace")
        prior = previous["parents"] if previous else None
        reserved = set()
        for position, rec in enumerate(selected):
            raw = _sanitize_filename(rec["name"]) if rec["name"] else str(rec["index"]).zfill(preparer.index_pad)
            base, suffix = (prior[position]["base"] if prior else raw), 0
            if not prior:
                while (
                    base in reserved
                    or (preparer.output_dir / f"{base}.{preparer._output_format}").exists()
                    or (preparer.output_dir / f"{base}.preparation").exists()
                ):
                    suffix += 1
                    base = f"{raw}_{suffix}"
            if base in reserved:
                raise ValueError("Duplicate reserved preparation output")
            reserved.add(base)
            rec["_reserved_base"] = base
            rec["execution"] = {
                "workers": preparer._preparation_workers,
                "filename_policy": "deterministic_input_reservation",
                "chemistry_threads_per_worker": 1,
            }
            self.parents.append({
                "position": position,
                "index": rec["index"],
                "name": rec["name"],
                "base": base,
                "path": str((preparer.output_dir / f"{base}.{preparer._output_format}").resolve()),
                "identity": _hash({"recipe": self.recipe, "position": position, "record": rec}),
                "status": "pending",
            })
        self.payloads = []
        self.by_parent = {i: [] for i in range(len(selected))}
        declared_ids, destinations = set(), set()
        # Match Campaign.scan_ligands canonical lexical order exactly.
        ordered_parents = sorted(enumerate(self.parents), key=lambda item: item[1]["path"])
        for receptor in self.receptors:
            for engine in self.pipeline.engines:
                if engine not in self.CPU_ENGINES:
                    raise ValueError(f"Streaming currently supports independent CPU engines, not {engine!r}")
                for parent_position, parent in ordered_parents:
                    base = self.pipeline.project_dir / receptor.receptor_id / "results"
                    task = DockTask(
                        job_id=f"{receptor.receptor_id}:{engine}:{parent['base']}",
                        receptor_id=receptor.receptor_id,
                        ligand_id=parent["base"],
                        engine_name=engine,
                        receptor=str(receptor.receptor_pdbqt),
                        ligand=parent["path"],
                        center=receptor.center,
                        size=receptor.size,
                        cpu=self.pipeline.cpu,
                        seed=self.pipeline.seed,
                        exhaustiveness=self.pipeline.exhaustiveness,
                        n_poses=self.pipeline.n_poses,
                        executable=self.pipeline.engine_executables.get(engine),
                        engine_options=dict(self.pipeline.engine_options.get(engine, {})),
                        out_path=str(
                            base
                            / "docked"
                            / engine
                            / (parent["base"] + "_docked." + self.pipeline.docking_output_format)
                        ),
                        log_path=str(base / "logs" / engine / (parent["base"] + ".log")),
                        timeout=self.options.get("timeout"),
                        reuse_cache_dir=self.pipeline.reuse_cache_dir,
                    )
                    payload = prepare_execution_payload(asdict(task), 1, self.allocation)
                    if gpu_device(payload) is not None:
                        raise ValueError("Streaming CPU mode requires explicit CPU-only engine options")
                    if self.pipeline.vina_reuse_maps and engine == "vina":
                        payload["engine_options"] = {**payload["engine_options"], "reuse_maps": True}
                    if task.job_id in declared_ids:
                        raise ValueError(f"Duplicate docking identity: {task.job_id}")
                    declared_ids.add(task.job_id)
                    for key in ("out_path", "log_path"):
                        destination = str(Path(payload[key]).resolve())
                        if destination in destinations:
                            raise ValueError(f"Duplicate docking destination: {destination}")
                        destinations.add(destination)
                    number = len(self.payloads)
                    self.payloads.append(payload)
                    self.by_parent[parent_position].append(number)
                    self.entries.append({
                        "index": number,
                        "parent_position": parent_position,
                        "job_id": task.job_id,
                        "ligand_id": task.ligand_id,
                        "receptor_id": task.receptor_id,
                        "engine_name": engine,
                        "cpu": payload["cpu"],
                        "seed": payload["engine_options"].get("seed", task.seed),
                        "out_path": task.out_path,
                        "status": "awaiting_preparation",
                    })
        if not previous:
            atomic_json(header_path, {"recipe": self.recipe, "parents": self.parents})
        self.declaration_complete = True
        self._save()

    def _receipt(self, position):
        return self.root / "preparation" / f"{position:08d}.json"

    def _verify_sources(self):
        for path in self.prep_sources:
            self.snapshot.digest(path)

    def _selection(self, preparer, record, engine):
        local = copy(preparer)
        local._records = [record]
        return local.select_engine_inputs(engine)["records"][0]

    def _restore(self, preparer, position):
        path = self._receipt(position)
        if not self.resume or not path.exists():
            return None
        value = json.loads(path.read_text())
        if value.get("identity") != self.parents[position]["identity"]:
            return None
        record = value["record"]
        if record.get("status") == "ok":
            if str(Path(record.get("out_path", "")).resolve()) != self.parents[position]["path"]:
                return None
            check = self._selection(preparer, record, self.pipeline.engines[0])
            if check.get("publication_error"):
                return None
        elif record.get("failure_class") != "chemical_rejection":
            return None
        return record

    def _quarantine_unverified(self, position):
        """Preserve owned, uncertified remnants before retrying the same name."""
        parent = self.parents[position]
        artifact = Path(parent["path"])
        for path in (artifact, artifact.parent / (parent["base"] + ".preparation")):
            if path.exists():
                destination = self.root / "orphans" / (uuid.uuid4().hex + "-" + path.name)
                destination.parent.mkdir(parents=True, exist_ok=True)
                path.rename(destination)

    def __call__(self, preparer, selected):
        pending, ready = {}, deque()
        prep_queue = deque(
            sorted(range(len(selected)), key=lambda i: (-len(selected[i]["smiles"]), selected[i]["index"]))
        )
        results = [None] * len(self.payloads)
        used = active_prep = active_dock = 0
        journal = Checkpoint(self.checkpoint_path)

        def accept_preparation(position, record, resumed=False):
            self._verify_sources()
            if (record.get("index"), record.get("name"), record.get("smiles")) != tuple(
                selected[position].get(k) for k in ("index", "name", "smiles")
            ):
                raise RuntimeError("Preparation worker returned a different original input")
            if (
                record.get("status") == "ok"
                and str(Path(record.get("out_path", "")).resolve()) != self.parents[position]["path"]
            ):
                raise RuntimeError("Preparation worker changed the reserved output path")
            selected[position].update(record)
            self.parents[position].update(
                status="complete" if record.get("status") == "ok" else "failed",
                resumed=resumed,
                failure_class=record.get("failure_class"),
            )
            for index in self.by_parent[position]:
                payload = self.payloads[index]
                check = self._selection(preparer, record, payload["engine_name"])
                if check["status"] not in {"ready", "unassessed"}:
                    self.entries[index].update(
                        status="preparation_failed" if check["status"] == "failed" else "not_engine_ready",
                        readiness=check,
                    )
                    continue
                identity = task_identity(payload, self.snapshot)
                self.entries[index].update(status="pending", identity=identity, readiness=check)
                cached = journal.get(payload["job_id"], identity) if self.resume else None
                if cached is not None:
                    accept_docking(index, identity, cached, resumed=True)
                else:
                    ready.append((index, identity))

        def accept_docking(index, identity, raw, resumed=False):
            payload = self.payloads[index]
            validate_worker_result(payload, raw)
            self._verify_sources()
            if task_identity(payload, self.snapshot) != identity:
                raise RuntimeError("Docking input or executable changed during execution")
            if not resumed:
                journal.put(payload["job_id"], identity, raw)
            result = DockResult(**raw)
            results[index] = result
            self.entries[index].update(
                status="complete" if result.success else "failed",
                resumed=resumed,
                error=result.error,
                elapsed=result.elapsed,
            )

        try:
            from functools import partial
            from prodock.preprocess.ligand.capacity import initialize_worker

            pool = ProcessPoolExecutor(
                max_workers=self.allocation,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=partial(initialize_worker, self.budget),
            )
            with cancelling_pool(pool):
                while prep_queue or ready or pending:
                    # Drain ready native work first; each submitted future owns
                    # its complete CPU reservation until completion.
                    # Keep a producer slot when the bounded ready queue needs
                    # replenishment. Otherwise three long one-CPU docking jobs
                    # can leave one idle CPU that cannot admit two-CPU
                    # preparation, repeatedly starving the producer.
                    feeder_reservation = (
                        self.prep_tokens
                        if prep_queue and active_prep == 0 and len(ready) < self.ready_limit
                        else 0
                    )
                    while ready and active_dock < self.max_dock:
                        index, identity = ready[0]
                        tokens = self.payloads[index]["cpu"]
                        if used + tokens > self.allocation - feeder_reservation:
                            break
                        if not self.budget.acquire(tokens):
                            break
                        ready.popleft()
                        future = pool.submit(cancellable_worker_batch, [self.payloads[index]])
                        pending[future] = ("docking", index, tokens, identity, time.monotonic())
                        self.entries[index]["status"] = "running"
                        used += tokens
                        active_dock += 1
                    # The ready queue grows by at most one declared receptor/
                    # engine fanout per completed preparation. It retains task
                    # indices, not additional molecule copies or file contents.
                    while (
                        prep_queue
                        and active_prep < self.max_prep
                        and len(ready) < self.ready_limit
                        and used + self.prep_tokens <= self.allocation
                    ):
                        position = prep_queue.popleft()
                        cached = self._restore(preparer, position)
                        if cached is not None:
                            accept_preparation(position, cached, resumed=True)
                            # Give cached ready work the same docking priority.
                            break
                        if not self.budget.acquire(self.prep_tokens):
                            prep_queue.appendleft(position)
                            break
                        self._quarantine_unverified(position)
                        future = pool.submit(
                            _preparation_worker,
                            self.config,
                            dict(selected[position]),
                            self._receipt(position),
                            self.parents[position]["identity"],
                        )
                        pending[future] = ("preparation", position, self.prep_tokens, None, time.monotonic())
                        self.parents[position]["status"] = "running"
                        used += self.prep_tokens
                        active_prep += 1
                    self.peak_tokens = self.budget.snapshot()[1]
                    if used > self.allocation:
                        raise RuntimeError("Shared CPU budget exceeded")
                    next_feeder_reservation = (
                        self.prep_tokens
                        if prep_queue and active_prep == 0 and len(ready) < self.ready_limit
                        else 0
                    )
                    if (
                        ready
                        and active_dock < self.max_dock
                        and self.budget.snapshot()[0] + self.payloads[ready[0][0]]["cpu"]
                        <= self.allocation - next_feeder_reservation
                    ):
                        continue
                    if not pending:
                        if ready or prep_queue:
                            continue
                        break
                    self._save()
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        kind, index, tokens, identity, started = pending.pop(future)
                        used -= tokens
                        self.budget.release(tokens)
                        self.submitted_task_seconds[kind] += time.monotonic() - started
                        if kind == "preparation":
                            active_prep -= 1
                            accept_preparation(index, future.result())
                        else:
                            active_dock -= 1
                            raw = future.result()
                            if len(raw) != 1:
                                raise RuntimeError("Independent CPU worker returned the wrong result count")
                            accept_docking(index, identity, raw[0])
            self.results = [result for result in results if result is not None]
            if any(
                row["status"] not in {"complete", "failed", "preparation_failed", "not_engine_ready"}
                for row in self.entries
            ):
                raise RuntimeError("Streaming execution did not finalize every declared request")
            self.finalized = True
            self._save()
        finally:
            journal.close()
