"""Shared scorer subprocess execution with owned cleanup and separate streams."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import signal
import tempfile
import threading
import time

from ..dock.executable_env import native_engine_env


@contextmanager
def cancellation_scope():
    """Default main-thread SIGTERM runs the same cleanup as KeyboardInterrupt.

    Explicit caller handlers remain untouched. Strict Linux execution also owns
    escaped descendants when the caller is killed; portable mode owns its group.
    """
    previous = None
    if (
        threading.current_thread() is threading.main_thread()
        and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    ):

        def interrupt(signum, frame):
            raise KeyboardInterrupt("Scorer execution terminated")

        previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


def capture_scorer(command, *, timeout, device=None, log_directory=None, calls=None, output_limit_bytes=None):
    """Return exit code/stdout/stderr after the owned engine has been reaped.

    The legacy unlimited text-return behavior is retained unless an output cap
    is explicitly selected. Persistent log directories retain per-call cleanup
    receipts; otherwise temporary logs are removed after copying their receipt.
    This helper does not parse molecular data, scores, models or configurations.
    """
    from ..dock.gpu_common import run_captured
    from ..dock.runtime import atomic_json, file_digest, gpu_owner

    if output_limit_bytes is not None and (
        isinstance(output_limit_bytes, bool) or not isinstance(output_limit_bytes, int) or output_limit_bytes < 1
    ):
        raise ValueError("execution_output_limit_bytes must be a positive integer or None")
    if log_directory is not None:
        parent = Path(log_directory)
        parent.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="call-", dir=parent))
        temporary = None
    else:
        temporary = tempfile.TemporaryDirectory(prefix="prodock-scorer-")
        directory = Path(temporary.name)
    stdout_path, stderr_path = directory / "stdout.log", directory / "stderr.log"
    record = {
        "command": [str(arg) for arg in command],
        "logs_retained": temporary is None,
        "directory": str(directory),
        "returncode": None,
        "status": "not_started",
    }
    began = time.monotonic()
    failure = None
    try:
        with cancellation_scope(), gpu_owner(device):
            code = run_captured(
                command, log=stdout_path, stderr_log=stderr_path, timeout=timeout, env=native_engine_env(command[0])
            )
        record.update(returncode=code, status="completed" if code == 0 else "command_failed")
        if (
            output_limit_bytes is not None
            and stdout_path.stat().st_size + stderr_path.stat().st_size > output_limit_bytes
        ):
            raise RuntimeError("Scorer diagnostic output exceeds the explicitly selected output byte limit")
        # subprocess.run(text=True) and Path.read_text both retain locale-based,
        # strict text decoding and universal-newline semantics.
        return code, stdout_path.read_text(), stderr_path.read_text()
    except BaseException as error:
        failure = error
        record.update(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "execution_failed",
            error={"type": type(error).__name__, "message": str(error)},
        )
        raise
    finally:
        record["seconds"] = time.monotonic() - began
        try:
            record["logs"] = {
                name: {"path": str(path), "bytes": path.stat().st_size, "sha256": file_digest(path)}
                for name, path in (("stdout", stdout_path), ("stderr", stderr_path))
                if path.is_file()
            }
            receipt = stdout_path.with_name(stdout_path.name + ".process.json")
            record["process_receipt"] = json.loads(receipt.read_text()) if receipt.is_file() else None
            if calls is not None:
                calls.append(record)
            if temporary is None:
                atomic_json(directory / "execution.json", record)
        except Exception as evidence_error:
            if failure is None:
                raise
            if hasattr(failure, "add_note"):
                failure.add_note("Scorer receipt could not be saved: " + str(evidence_error))
        finally:
            if temporary is not None:
                temporary.cleanup()
