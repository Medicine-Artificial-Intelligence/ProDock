"""Reusable Vina process owned by the existing Linux pidfd/subreaper guard.

An opt-in cache survives between requests; hard deadlines still cover every
request. Portable runtimes retain the original fresh-process implementation.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import inspect
import json
import math
from multiprocessing.util import Finalize
import os
from pathlib import Path
import pickle
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid

_MAX_MESSAGE = 16 * 1024 * 1024


def _source_bindings(backend):
    bindings = []
    for cls in type(backend).__mro__:
        module = inspect.getmodule(cls)
        path = getattr(module, "__file__", None)
        if path is not None:
            path = Path(path).resolve()
            bindings.append(
                {
                    "class": cls.__qualname__,
                    "module": cls.__module__,
                    "path": str(path),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    return bindings


def _remaining(deadline):
    if deadline is None:
        return None
    value = deadline - time.monotonic()
    if value <= 0:
        raise TimeoutError("Native request deadline expired")
    return value


def _send(channel, value, deadline=None):
    payload = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    if len(payload) > _MAX_MESSAGE:
        raise ValueError("Native worker control message exceeds16MiB")
    channel.settimeout(_remaining(deadline))
    channel.sendall(struct.pack("!Q", len(payload)) + payload)


def _receive(channel, deadline=None):
    def exact(size):
        chunks = bytearray()
        while len(chunks) < size:
            channel.settimeout(_remaining(deadline))
            data = channel.recv(min(size - len(chunks), 65536))
            if not data:
                raise EOFError("Native worker connection ended")
            chunks.extend(data)
        return chunks

    (size,) = struct.unpack("!Q", exact(8))
    if size > _MAX_MESSAGE:
        raise ValueError("Native worker control message exceeds16MiB")
    return pickle.loads(exact(size))


def _serve_socket(address, bootstrap, bootstrap_sha256):
    # The private0700 directory and existing guard own this local RPC endpoint.
    payload = Path(bootstrap).read_bytes()
    if hashlib.sha256(payload).hexdigest() != bootstrap_sha256:
        raise ValueError("Native worker bootstrap changed")
    settings = json.loads(payload)
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != settings["server_sha256"]:
        raise ValueError("Native worker source changed")
    sys.path[:] = settings["import_paths"]
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        channel.connect(address)
        _send(channel, {"ready": os.getpid()})
        while True:
            try:
                token, backend, kwargs, source_bindings = _receive(channel)
            except EOFError:
                return
            backend._timeout = None
            try:
                if _source_bindings(backend) != source_bindings:
                    raise RuntimeError("Native backend defining source differs from caller")
                backend.run(**kwargs)
                _send(
                    channel,
                    {
                        "token": token,
                        "pid": os.getpid(),
                        "success": True,
                        "metadata": backend.metadata,
                        "called": backend.called,
                    },
                )
            except BaseException as exc:
                _send(
                    channel,
                    {
                        "token": token,
                        "pid": os.getpid(),
                        "success": False,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    },
                )
                return


class _Worker:
    def __init__(self):
        from .native_worker_guard import GuardOwner

        # Assign this unstarted owner before any resource/process creation.
        self.guard = GuardOwner()
        self.directory = None
        self.channel = self.listener = None
        self.pid = None
        self.calls = 0
        self.retiring = False

    def start(self, backend, deadline):
        self.directory = Path(tempfile.mkdtemp(prefix="pd-rpc-", dir="/tmp"))
        self.directory.chmod(0o700)
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        address = str(self.directory / "rpc")
        self.listener.bind(address)
        self.listener.listen(1)
        output = getattr(backend, "_out", None) or getattr(backend, "_log", None)
        evidence = (
            Path(output).absolute().parent / (".native-worker-" + uuid.uuid4().hex)
            if output
            else Path(tempfile.mkdtemp(prefix="prodock-native-evidence-"))
        )
        evidence.mkdir(mode=0o700, parents=True, exist_ok=not bool(output))
        bootstrap = evidence / "bootstrap.json"
        settings = {
            "import_paths": [str(Path(p or os.getcwd()).absolute()) for p in sys.path],
            "server_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        bootstrap.write_text(json.dumps(settings, sort_keys=True) + "\n")
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--socket",
            address,
            "--bootstrap",
            str(bootstrap),
            "--bootstrap-sha256",
            hashlib.sha256(bootstrap.read_bytes()).hexdigest(),
        ]
        self.guard.start(command, env=dict(os.environ), logdir=evidence / "guard")
        while self.channel is None:
            if self.guard.poll() is not None:
                raise RuntimeError("Native server exited before connecting; inspect " + str(evidence))
            self.listener.settimeout(min(0.1, _remaining(deadline)))
            try:
                self.channel, _ = self.listener.accept()
            except TimeoutError:
                _remaining(deadline)
        self.listener.close()
        self.listener = None
        hello = _receive(self.channel, deadline)
        if set(hello) != {"ready"} or type(hello["ready"]) is not int or hello["ready"] <= 0:
            raise RuntimeError("Unexpected native worker startup identity")
        self.pid = hello["ready"]

    def run(self, backend, kwargs, deadline):
        if self.retiring:
            raise RuntimeError("Prior native-worker cleanup is unconfirmed; no new request can start")
        if self.channel is None:
            self.start(backend, deadline)
        token = uuid.uuid4().hex
        try:
            _send(self.channel, (token, backend, kwargs, _source_bindings(backend)), deadline)
            result = _receive(self.channel, deadline)
        except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
            raise RuntimeError("Native worker exited without a complete result") from exc
        if result.get("token") != token or result.get("pid") != self.pid:
            raise RuntimeError("Native worker result belongs to another request")
        if not result.get("success"):
            raise RuntimeError(result["error"] + "\n" + result["traceback"])
        result["worker_reused"] = self.calls > 0
        result["worker_evidence"] = {
            "owner": str(self.guard.logdir / "owner.json"),
            "cleanup": str(self.guard.receipt_path),
        }
        self.calls += 1
        return result

    def close(self):
        self.retiring = True
        for channel in (self.channel, self.listener):
            if channel is not None:
                channel.close()
        self.channel = self.listener = None
        # No new owner is permitted until guard cleanup is independently proven.
        proof = self.guard.stop()
        if self.directory is not None:
            shutil.rmtree(self.directory)
            self.directory = None
        return proof

    def release_inherited(self):
        for channel in (self.channel, self.listener):
            if channel is not None:
                channel.close()
        self.guard.release_inherited()


_PID = os.getpid()
_LOCK = threading.RLock()
_WORKER = None
_ENVIRONMENT = None
_FINALIZER = None


def _owner():
    global _PID, _LOCK, _WORKER, _ENVIRONMENT, _FINALIZER
    if _PID != os.getpid():
        # Do not signal a parent's owner or acquire an inherited locked mutex.
        if _WORKER is not None:
            _WORKER.release_inherited()
        _PID = os.getpid()
        _LOCK = threading.RLock()
        _WORKER = _ENVIRONMENT = _FINALIZER = None


def close_reusable_worker():
    """Retain the owner and proof paths on unconfirmed cleanup; never relaunch."""
    global _WORKER, _ENVIRONMENT
    _owner()
    with _LOCK:
        if _WORKER is not None:
            _WORKER.close()
            _WORKER = _ENVIRONMENT = None


def run_reusable_backend(backend, kwargs, timeout):
    """Run serial native requests in one guarded process per caller process."""
    global _WORKER, _ENVIRONMENT, _FINALIZER
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    if not sys.platform.startswith("linux"):
        from .supervised import run_backend

        result = run_backend(backend, kwargs, timeout)
        return {**result, "pid": None, "worker_reused": False, "worker_contract": "portable_fresh_process"}
    _owner()
    deadline = time.monotonic() + timeout
    if not _LOCK.acquire(timeout=timeout):
        raise subprocess.TimeoutExpired(type(backend).__name__, timeout)
    try:
        environment = (os.getcwd(), tuple(sorted(os.environ.items())), tuple(sys.path))
        if _WORKER is not None and _ENVIRONMENT != environment:
            close_reusable_worker()
        if _WORKER is None:
            _WORKER = _Worker()
            _ENVIRONMENT = environment
            if _FINALIZER is None:
                _FINALIZER = Finalize(None, close_reusable_worker, exitpriority=20)
        try:
            return {**_WORKER.run(backend, kwargs, deadline), "worker_contract": "linux_subreaper_pidfd"}
        except TimeoutError as exc:
            raise subprocess.TimeoutExpired(type(backend).__name__, timeout) from exc
    except BaseException:
        close_reusable_worker()
        raise
    finally:
        _LOCK.release()


atexit.register(close_reusable_worker)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--bootstrap", required=True)
    parser.add_argument("--bootstrap-sha256", required=True)
    args = parser.parse_args()
    _serve_socket(args.socket, args.bootstrap, args.bootstrap_sha256)
