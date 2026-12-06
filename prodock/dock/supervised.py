"""Hard deadlines for native Python backends that cannot be interrupted safely."""
from __future__ import annotations

import multiprocessing
import os
import signal
import subprocess
import traceback


def _child(backend, kwargs, connection):
    if os.name == "posix":
        os.setsid()
    backend._timeout = None
    try:
        backend.run(**kwargs)
        connection.send({"success": True, "metadata": backend.metadata, "called": backend.called})
    except BaseException as exc:
        connection.send({"success": False, "error": str(exc), "traceback": traceback.format_exc()})
    finally:
        connection.close()


def run_backend(backend, kwargs, timeout):
    """Use spawn so initialized native libraries are never inherited by fork."""
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    context = multiprocessing.get_context("spawn")
    receiving, sending = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(backend, kwargs, sending))
    process.start()
    sending.close()
    try:
        if not receiving.poll(timeout):
            raise subprocess.TimeoutExpired(type(backend).__name__, timeout)
        try:
            result = receiving.recv()
        except EOFError as exc:
            raise RuntimeError("Native docking child exited without a result") from exc
        process.join(timeout=5)
        if not result["success"]:
            raise RuntimeError(result["error"] + "\n" + result["traceback"])
        return result
    finally:
        receiving.close()
        if process.is_alive():
            if os.name == "posix":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    process.kill()
            else:  # pragma: no cover
                process.kill()
            process.join(timeout=5)
        process.close()
