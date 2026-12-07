"""Contracts shared by opt-in external GPU engines (no bundled engine code)."""

from __future__ import annotations

from functools import lru_cache
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import tempfile

from .runtime import file_digest


@lru_cache(maxsize=32)
def _version(executable: str, size: int, modified: int) -> str:
    result = subprocess.run([executable, "--version"], capture_output=True, text=True, timeout=15, check=True)
    return (result.stdout + result.stderr).strip()


def require_version(executable: str, expected: str) -> str:
    stat = Path(executable).stat()
    version = _version(executable, stat.st_size, stat.st_mtime_ns)
    if not re.search(r"(?<![\d.])" + re.escape(expected) + r"(?![\d.])", version):
        raise ValueError(f"Expected external engine {expected}; executable reports {version!r}")
    return version


@lru_cache(maxsize=8)
def _process_fingerprints(records):
    hashes = [file_digest(row[0]) for row in records]
    if records != _process_source_records():
        raise RuntimeError("Process supervisor source/runtime mutated while fingerprinting")
    return hashes


def _process_source_records():
    records = []
    for path in (
        Path(__file__).with_name("_process_guard.py"),
        Path(__file__),
        Path(sys.executable),
        Path(__file__).with_name("benchmark_guard.py"),
    ):
        stat = path.stat()
        records.append((str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return tuple(records)


def process_tree_signature() -> dict:
    """Exact host/runtime/source boundary for separately run Linux controls."""
    guard, client, interpreter, wrapper = _process_fingerprints(_process_source_records())
    if sys.platform.startswith("linux"):
        from ._process_guard import pidfd_backend

        api = pidfd_backend()
    else:
        api = {"pidfd_open": "unavailable", "pidfd_send_signal": "unavailable"}
    return {
        "guard_sha256": guard,
        "client_sha256": client,
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "host": platform.node(),
        "python_version": sys.version,
        "python_sha256": interpreter,
        "benchmark_wrapper_sha256": wrapper,
        "pidfd_api": api,
    }


def _strict_context(env: dict) -> dict:
    if not sys.platform.startswith("linux"):
        raise RuntimeError(
            "Strict descendant cleanup requires Linux pidfds; portable cleanup remains process-group-only"
        )
    from ._process_guard import require_pidfds

    require_pidfds()
    signature = process_tree_signature()
    bootstrap = env.get("PRODOCK_PROCESS_TREE_BOOTSTRAP") == "1"
    if bootstrap:
        return {
            "signature": signature,
            "qualification": "synthetic_bootstrap_unqualified",
            "session_nonce": env.get("PRODOCK_GUARD_SESSION_NONCE"),
        }
    path = env.get("PRODOCK_PROCESS_TREE_QUALIFICATION")
    if not path:
        raise ValueError("Strict descendant cleanup requires an actual Linux process qualification receipt")
    receipt = json.loads(Path(path).read_text())
    controls = {
        "normal_io",
        "leader_exit",
        "timeout",
        "interrupt",
        "caller_death",
        "unrelated_survives",
        "stale_pidfd",
        "outer_environment",
    }
    if (
        receipt.get("signature") != signature
        or receipt.get("passed") is not True
        or not controls.issubset(set(receipt.get("controls", [])))
        or receipt.get("failures") != 0
        or receipt.get("skipped") != 0
        or receipt.get("tests_run") != len(controls)
        or receipt.get("source_unchanged") is not True
    ):
        raise ValueError(
            "Process qualification does not cover this exact runtime/source and all required controls"
        )
    for field in ("evidence", "tests"):
        evidence = receipt.get(field, {})
        if not evidence.get("path") or file_digest(evidence["path"]) != evidence.get("sha256"):
            raise ValueError("Process qualification evidence/tests are missing or changed")
    return {
        "signature": signature,
        "qualification": {"path": str(Path(path).absolute()), "sha256": file_digest(path)},
        "session_nonce": env.get("PRODOCK_GUARD_SESSION_NONCE"),
    }


def _run_strict(command, *, log, timeout, env, clear_control_env=False, stderr_log=None):
    context = _strict_context(env)
    from ._process_guard import open_pidfd

    receipt_path = log.with_name(log.name + ".process.json")
    # Remove stale proof before launch. A failed guard cannot reuse old success.
    receipt_path.unlink(missing_ok=True)
    read_fd, write_fd = os.pipe()
    caller_fd = None
    try:
        caller_fd = open_pidfd(os.getpid())
        wrapper = [
            sys.executable,
            "-I",
            str(Path(__file__).with_name("_process_guard.py")),
            "--lifeline",
            str(read_fd),
            "--caller-pidfd",
            str(caller_fd),
            "--receipt",
            str(receipt_path.absolute()),
            "--context-json",
            json.dumps(context),
            "--command-json",
            json.dumps([os.fspath(part) for part in command]),
        ]
        if timeout is not None:
            wrapper += ["--timeout", str(timeout)]
        if clear_control_env:
            wrapper += ["--clear-control-env"]
        with ExitStack() as streams:
            handle = streams.enter_context(log.open("w"))
            error_handle = (
                streams.enter_context(stderr_log.open("w")) if stderr_log is not None else subprocess.STDOUT
            )
            guard = subprocess.Popen(
                wrapper,
                stdout=handle,
                stderr=error_handle,
                env=env,
                start_new_session=True,
                pass_fds=(read_fd, caller_fd),
            )
            os.close(read_fd)
            read_fd = None
            os.close(caller_fd)
            caller_fd = None
            try:
                guard.wait()
            except BaseException:
                # Never kill the supervisor: it must survive caller/group death
                # and finish reaping escaped sessions. Repeated interrupts may
                # interrupt this wait, but the lifeline remains closed.
                os.close(write_fd)
                write_fd = None
                guard.wait()
                raise
        result = json.loads(receipt_path.read_text())
        if not result.get("cleanup_complete"):
            raise RuntimeError(f"Strict process cleanup did not complete: {result}")
        if result.get("timed_out"):
            raise subprocess.TimeoutExpired(command, timeout)
        if result.get("error"):
            error = result["error"]
            if error.get("errno") is not None:
                raise OSError(error["errno"], error["message"])
            raise RuntimeError(f"Guarded engine failed to start: {error}")
        if result.get("cancelled"):
            raise RuntimeError("Guarded engine was cancelled")
        if not isinstance(result.get("returncode"), int):
            raise RuntimeError("Strict supervisor did not return the engine exit status")
        return result["returncode"]
    finally:
        for fd in (read_fd, write_fd, caller_fd):
            if fd is not None:
                os.close(fd)


def run_captured(
    command: list[str],
    *,
    log: Path,
    timeout: float | None,
    env: dict | None = None,
    stderr_log: Path | None = None,
) -> int:
    """Capture diagnostics, preserving portable API and timeout/interrupt types.

    ``stderr_log`` optionally preserves a separate stderr stream. Its default
    keeps the established combined log behavior. The two paths must differ.
    Default cleanup owns the original process group only. Benchmark callers
    must opt in with PRODOCK_STRICT_PROCESS_TREE=1 and an exact qualified Linux
    receipt. Synthetic qualification may explicitly set the BOOTSTRAP variable;
    its execution receipts are marked unqualified. See PROCESS_CLEANUP.md.
    """
    if stderr_log is not None:
        stderr_log = Path(stderr_log)
        if Path(log).resolve() == stderr_log.resolve():
            raise ValueError("stdout and stderr logs must use different paths")
    effective_env = os.environ if env is None else env
    if effective_env.get("PRODOCK_STRICT_PROCESS_TREE") == "1":
        return _run_strict(command, log=log, timeout=timeout, env=effective_env, stderr_log=stderr_log)
    # This is an explicit weaker-contract receipt, never full descendant proof.
    try:
        log.with_name(log.name + ".process.json").write_text(
            json.dumps({"contract": "owned_process_group_only", "qualified_full_descendant_cleanup": False}) + "\n"
        )
    except OSError:
        # Diagnostics are additive in compatibility mode; inability to create
        # a sidecar must not break a previously valid legacy engine invocation.
        import warnings

        warnings.warn("Could not record portable process-group-only cleanup contract", RuntimeWarning)
    with ExitStack() as streams:
        handle = streams.enter_context(log.open("w"))
        error_handle = streams.enter_context(stderr_log.open("w")) if stderr_log is not None else subprocess.STDOUT
        process = subprocess.Popen(command, stdout=handle, stderr=error_handle, start_new_session=True, env=env)
        try:
            return process.wait(timeout=timeout)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise


def atomic_copy(source: Path, destination: Path) -> None:
    import shutil

    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + destination.name + "-", dir=destination.parent)
    os.close(fd)
    try:
        shutil.copyfile(source, temporary)
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)


def gpu_memory_budget(device: int, headroom: float = 0.20) -> dict:
    """MiB available to this run after reserving at least 20% of total VRAM."""
    if not 0.20 <= headroom < 1:
        raise ValueError("GPU headroom must be at least 0.20 and less than 1")
    physical = str(device)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        devices = [v.strip() for v in visible.split(",") if v.strip()]
        if device < 0 or device >= len(devices) or devices == ["-1"]:
            raise ValueError("GPU is outside CUDA_VISIBLE_DEVICES")
        physical = devices[device]
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    matches = []
    for line in query.stdout.splitlines():
        index, uuid, total, free = [part.strip() for part in line.split(",")]
        if physical == index or (physical.startswith("GPU-") and uuid.startswith(physical)):
            matches.append((uuid, int(total), int(free)))
    if len(matches) != 1:
        raise ValueError(f"Allocated GPU {physical!r} did not uniquely match nvidia-smi inventory")
    uuid, total_mib, free_mib = matches[0]
    if total_mib <= 0 or not 0 <= free_mib <= total_mib:
        raise ValueError("Invalid GPU memory inventory")
    budget = math.floor(free_mib - total_mib * headroom)
    if budget <= 0:
        raise MemoryError("Insufficient free VRAM to retain required headroom")
    return {
        "device_uuid": uuid,
        "total_mib": total_mib,
        "free_mib": free_mib,
        "headroom": headroom,
        "budget_mib": budget,
    }


def verify_capability_receipt(path: str | Path | None, executable: str, capability: str) -> dict:
    if path is None:
        raise ValueError(
            f"External engine requires a capability receipt for {capability}; see prodock/dock/GPU_ENGINES.md"
        )
    receipt = json.loads(Path(path).read_text())
    if receipt.get("binary_sha256") != file_digest(executable):
        raise ValueError("External engine capability receipt does not match executable SHA-256")
    if capability not in receipt.get("capabilities", []):
        raise ValueError(f"External engine receipt does not verify {capability}")
    return receipt


def validate_pdbqt(path: Path, *, allow_macrocycles: bool = False) -> list[tuple[str, str, str]]:
    """Validate the adapter's input envelope; never retype or repair chemistry."""
    if path.suffix.lower() != ".pdbqt":
        raise ValueError("GPU adapter requires prepared PDBQT; conversion is a separate preparation stage")
    atoms = []
    for line in path.read_text().splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            kind = line.split()[-1]
            if kind == "B":
                raise ValueError("Boron is unsupported by this GPU adapter; ligand was not modified")
            if kind.startswith(("CG", "G")) and not allow_macrocycles:
                raise ValueError("Macrocycle glue atoms are not qualified by this GPU adapter")
            if len(line) < 54 or not all(
                math.isfinite(float(line[a:b])) for a, b in ((30, 38), (38, 46), (46, 54))
            ):
                raise ValueError("PDBQT contains invalid coordinates")
            atoms.append((line[6:11].strip(), line[12:16].strip(), kind))
        if line.startswith("BEGIN_RES"):
            raise ValueError("Flexible receptor input is not qualified by this GPU adapter")
    if not atoms:
        raise ValueError("PDBQT has no atom records")
    return sorted(atoms)


def complete_pdbqt_output(path: Path, expected_atoms: list) -> bool:
    """Only complete models with the submitted atom identity can be published."""
    if not path.is_file():
        return False
    try:
        models, current, in_model = [], [], False
        for line in path.read_text().splitlines():
            if line.startswith("MODEL"):
                if in_model:
                    return False
                current, in_model = [], True
            elif line.startswith("ENDMDL"):
                if not in_model or sorted(current) != expected_atoms:
                    return False
                models.append(current)
                in_model = False
            elif line.startswith(("ATOM  ", "HETATM")):
                if not in_model or not all(
                    math.isfinite(float(line[a:b])) for a, b in ((30, 38), (38, 46), (46, 54))
                ):
                    return False
                current.append((line[6:11].strip(), line[12:16].strip(), line.split()[-1]))
        return bool(models) and not in_model
    except (OSError, ValueError, IndexError):
        return False
