"""Bounded scheduling support, durable restart records, and resource ownership.

This module never interprets or modifies molecular structures. Checkpoint
identity includes file contents and configuration; a filename alone is not proof
that an earlier calculation can be reused.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
from typing import Any, Iterator

_GPU_LEASE = threading.local()


def approved_slurm_allocation(environment):
    """Return whether the Slurm allocation is on a site-approved qualification node."""
    node = environment.get("SLURMD_NODENAME")
    allowed = environment.get("PRODOCK_QUALIFICATION_NODES", "").split(",")
    return bool(environment.get("SLURM_JOB_ID") and node and node in {name.strip() for name in allowed})


@contextlib.contextmanager
def _gpu_lease_scope(uuid, handles):
    previous = getattr(_GPU_LEASE, "value", None)
    signatures = [(h.fileno(), os.fstat(h.fileno()).st_dev, os.fstat(h.fileno()).st_ino) for h in handles]
    _GPU_LEASE.value = (os.getpid(), uuid, signatures)
    try:
        yield
    finally:
        _GPU_LEASE.value = previous


def backend_gpu_owner(backend, engine):
    """Use actual backend options for direct as well as scheduled calls."""
    return gpu_owner(
        gpu_device({
            "engine_name": engine,
            "engine_options": {
                "device": getattr(backend, "device", None) or 0,
                "no_gpu": getattr(backend, "no_gpu", False),
                "cnn_scoring": getattr(backend, "cnn_scoring", None),
            },
        })
    )


def file_digest(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def cpu_allocation(explicit: int | None = None) -> int:
    """Respect the most restrictive explicit, Slurm, and affinity allocation."""
    limits = [os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"):
        limits.append(len(os.sched_getaffinity(0)))
    for key in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        if os.environ.get(key):
            try:
                value = int(os.environ[key])
            except ValueError as exc:
                raise ValueError(f"Invalid {key}: {os.environ[key]!r}") from exc
            if value < 1:
                raise ValueError(f"{key} must be positive")
            limits.append(value)
    if explicit is not None:
        if isinstance(explicit, bool) or int(explicit) != explicit or explicit < 1:
            raise ValueError("cpu_budget must be a positive integer")
        limits.append(int(explicit))
    return min(limits)


def prepare_payload(task: dict[str, Any], workers: int, allocation: int) -> dict[str, Any]:
    payload = {**task, "engine_options": dict(task.get("engine_options") or {})}
    options = payload["engine_options"]
    if any(str(key).startswith("_") for key in options):
        raise ValueError("Private backend attributes cannot bypass the batch resource contract")
    reserved = {"receptor", "ligand", "out", "log", "executable", "exe_name", "flag_map", "timeout"}
    if set(options) & reserved:
        raise ValueError(f"Use task fields for managed options: {sorted(set(options) & reserved)}")
    raw = options.get("extra_args") or []
    if isinstance(raw, str):
        raw = [raw]
    if any(
        str(arg).split("=", 1)[0] in {"--cpu", "--out", "--log", "--receptor", "--ligand", "--config"}
        for arg in raw
    ):
        raise ValueError("Raw engine arguments cannot override managed resources or task identity")
    requested = options.get("cpu", payload.get("cpu"))
    # Automatic engine thread detection often uses the entire host, including
    # CPUs outside the Slurm allocation. Always resolve it before dispatch.
    threads = allocation // workers if requested in (None, 0) else requested
    if isinstance(threads, bool) or int(threads) != threads or threads < 1:
        raise ValueError("Each docking task needs a positive integer CPU count")
    if workers * threads > allocation:
        raise ValueError(f"workers ({workers}) * engine threads ({threads}) exceeds CPU allocation ({allocation})")
    payload["cpu"] = int(threads)
    if "cpu" in options:
        options["cpu"] = int(threads)
    if payload.get("timeout") is not None and payload["timeout"] <= 0:
        raise ValueError("timeout must be positive")
    return payload


def gpu_device(payload: dict[str, Any]) -> str | None:
    """Return the physical allocation token used to serialize GPU ownership."""
    options = payload.get("engine_options") or {}
    engine = payload["engine_name"].lower()
    if options.get("no_gpu") or (engine.startswith("gnina") and options.get("cnn_scoring") == "none"):
        return None
    if engine not in {"unidock", "vina-gpu", "gnina", "gnina-1.3.3", "gnina-1.3.3-fast", "gnina-1.3.3-default1.0"}:
        return None
    logical = str(options.get("device", 0))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        tokens = [v.strip() for v in visible.split(",") if v.strip()]
        if not tokens or tokens == ["-1"]:
            raise ValueError(f"{engine} requested a GPU but CUDA_VISIBLE_DEVICES is empty")
        if logical.isdigit():
            index = int(logical)
            if index >= len(tokens):
                raise ValueError(f"GPU device {logical} is outside CUDA_VISIBLE_DEVICES")
            return tokens[index]
        if logical not in tokens:
            raise ValueError(f"GPU device {logical!r} is outside CUDA_VISIBLE_DEVICES")
    return logical


def compatibility_key(payload: dict[str, Any]) -> str:
    """Conservative grouping: receptor, box, model, device and all run settings."""
    excluded = {"job_id", "ligand_id", "ligand", "out_path", "log_path", "retries", "reuse_cache_dir"}
    return json.dumps({k: v for k, v in payload.items() if k not in excluded}, sort_keys=True, default=str)


def _gpu_uuid(device: str) -> str | None:
    """Canonicalize allocation indices/UUIDs without initializing CUDA."""
    import subprocess

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        matches = []
        for line in result.stdout.splitlines():
            index, uuid = [part.strip() for part in line.split(",", 1)]
            if device == index or (device.startswith("GPU-") and uuid.startswith(device)):
                matches.append(uuid)
        return matches[0] if len(matches) == 1 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


@contextlib.contextmanager
def gpu_owner(device: str | None) -> Iterator[None]:
    """One process per GPU, including concurrent ProDock scheduler instances.

    POSIX advisory locks are released by the OS on crash. The directory is
    shared by processes of this user on the node; no CUDA context is created.
    """
    if device is None:
        yield
        return
    import fcntl

    # TMPDIR is commonly job-specific under Slurm; /tmp is node-shared.
    root = Path("/tmp") / f"prodock-gpu-{os.getuid()}"
    root.mkdir(mode=0o700, exist_ok=True)
    uuid = _gpu_uuid(device)
    held = getattr(_GPU_LEASE, "value", None)
    if held is not None:
        pid, owned_uuid, signatures = held
        if pid != os.getpid():
            raise RuntimeError("GPU ownership inherited across fork is not valid; start outside the parent lease")
        for fd, dev, inode in signatures:
            stat = os.fstat(fd)
            if (stat.st_dev, stat.st_ino) != (dev, inode):
                raise RuntimeError("GPU ownership descriptor changed")
        if owned_uuid is not None and owned_uuid != uuid:
            raise RuntimeError("Nested GPU call cannot verify the same owned device")
        # The unknown-device guard is exclusive across all cooperating owners.
        # A verified same-thread lease is reused; no nested flock deadlock.
        yield
        return
    # Every resolved device holds the shared guard. If inventory lookup fails,
    # preserve CPU-capable legacy binaries by serializing against ALL GPU owners
    # with the exclusive guard; do not create a conflicting token-based lock.
    with (root / "inventory-guard.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_SH if uuid else fcntl.LOCK_EX)
        try:
            if uuid is None:
                with _gpu_lease_scope(None, (guard,)):
                    yield
            else:
                name = hashlib.sha256(uuid.encode()).hexdigest()
                with (root / (name + ".lock")).open("a") as handle:
                    fcntl.flock(handle, fcntl.LOCK_EX)
                    try:
                        with _gpu_lease_scope(uuid, (guard, handle)):
                            yield
                    finally:
                        fcntl.flock(handle, fcntl.LOCK_UN)
        finally:
            fcntl.flock(guard, fcntl.LOCK_UN)


def _dependencies(value: Any, prefix: str = "", digest=file_digest) -> dict[str, str]:
    result: dict[str, str] = {}
    # A validated native search policy is an enum, not a filesystem dependency.
    # Its value is already included in task settings/identity. A same-named
    # local file or directory must not change or break that identity.
    if (
        prefix == "/search_policy"
        and isinstance(value, str)
        and value in {"legacy", "custom", "fast", "balanced", "detailed"}
    ):
        return result
    if isinstance(value, dict):
        for key, item in value.items():
            result.update(_dependencies(item, prefix + "/" + str(key), digest))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            result.update(_dependencies(item, prefix + "/" + str(index), digest))
    elif isinstance(value, (str, Path)):
        try:
            path = Path(value)
            if path.is_file():
                result[prefix] = digest(path)
            elif path.is_dir():
                if prefix == "/opencl_binary_path":
                    result.update({
                        prefix + "/" + name: digest(path / name) for name in ("Kernel1_Opt.bin", "Kernel2_Opt.bin")
                    })
                else:
                    raise ValueError(f"Checkpoint engine dependency must be a file: {path}")
        except OSError:
            pass
    return result


class IdentitySnapshot:
    """Run-local immutable fingerprints, guarded by inode/size/time checks.

    Shared receptor, executable, model and source bytes are hashed once per
    run. A changed file is rejected within that run. A fresh scheduler call
    hashes all inputs afresh, even when a checkpoint database is reused.
    """

    def __init__(self):
        self.files = {}
        self.source = {p.name: self.digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}

    @staticmethod
    def signature(path):
        stat = path.stat()
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def digest(self, path):
        path = Path(path).resolve()
        signature = self.signature(path)
        previous = self.files.get(path)
        if previous is not None:
            if previous[0] != signature:
                raise RuntimeError(f"Docking input or executable changed during execution: {path}")
            return previous[1]
        value = file_digest(path)
        if signature != self.signature(path):
            raise RuntimeError(f"Docking dependency changed while hashing: {path}")
        self.files[path] = (signature, value)
        return value

    def verify_source(self):
        for name in self.source:
            self.digest(Path(__file__).parent / name)


def task_identity(payload: dict[str, Any], snapshot: IdentitySnapshot | None = None) -> str:
    from .registry import factory

    backend = factory(payload["engine_name"])()
    if payload.get("executable"):
        backend.set_executable(payload["executable"])
    digest = snapshot.digest if snapshot else file_digest
    inputs = {key: digest(payload[key]) for key in ("receptor", "ligand", "autobox_ref") if payload.get(key)}
    executable = digest(backend._resolve_executable()) if hasattr(backend, "_resolve_executable") else None
    try:
        vina_version = importlib.metadata.version("vina") if payload["engine_name"] == "vina" else None
    except importlib.metadata.PackageNotFoundError:
        vina_version = None
    settings = {k: v for k, v in payload.items() if k not in {"retries", "timeout", "reuse_cache_dir"}}
    if snapshot:
        snapshot.verify_source()
    source = (
        snapshot.source if snapshot else {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    )
    recipe = {
        "schema": 1,
        "settings": settings,
        "inputs": inputs,
        "executable": executable,
        "dependencies": _dependencies(payload.get("engine_options", {}), digest=digest),
        "source": source,
        "vina_version": vina_version,
        "cuda_visibility": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, default=str).encode()).hexdigest()


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + "-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


class Checkpoint:
    """Parent-owned SQLite journal, committed after each completed task."""

    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(path), timeout=30)
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS results (job_id TEXT PRIMARY KEY, identity TEXT NOT NULL, result TEXT NOT"
            " NULL, artifacts TEXT NOT NULL)"
        )

    def close(self) -> None:
        self.connection.close()

    def get(self, job_id: str, identity: str, *, include_failed: bool = False) -> dict[str, Any] | None:
        """Read verified results; opt in to retaining terminal scientific failures.

        Ordinary BatchDock restart behavior still retries failed tasks. Fixed
        experimental denominators can request terminal failures explicitly.
        """
        row = self.connection.execute(
            "SELECT result, artifacts FROM results WHERE job_id=? AND identity=?", (job_id, identity)
        ).fetchone()
        if row is None:
            return None
        result, artifacts = json.loads(row[0]), json.loads(row[1])
        if not result["success"]:
            return result if include_failed else None
        if not artifacts or not result.get("out_path"):
            return None
        try:
            if any(file_digest(path) != digest for path, digest in artifacts.items()):
                return None
        except OSError:
            return None
        result["metadata"] = {**result.get("metadata", {}), "checkpoint": {"hit": True, "identity": identity}}
        return result

    def put(self, job_id: str, identity: str, result: dict[str, Any]) -> None:
        artifacts = {}
        if result["success"]:
            for key in ("out_path", "log_path"):
                value = result.get(key)
                if value and Path(value).is_file() and Path(value).stat().st_size:
                    artifacts[value] = file_digest(value)
            if not result.get("out_path") or result["out_path"] not in artifacts:
                raise RuntimeError(f"Successful task {job_id!r} produced no nonempty pose artifact")
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO results VALUES (?, ?, ?, ?)",
                (job_id, identity, json.dumps(result, sort_keys=True), json.dumps(artifacts, sort_keys=True)),
            )
