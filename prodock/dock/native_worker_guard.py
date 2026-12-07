"""Lifetime ownership for an opt-in persistent native RPC server on Linux.

The unchanged process guard owns the server and every descendant. RPC transport
and per-request deadlines belong to the caller. Never replace an owner until
stop()/confirm_cleanup() returns: an observation timeout does not kill the
detached supervisor, and kernel-blocked tasks have no hard cleanup wall bound.
"""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid

from .runtime import file_digest


class UnconfirmedWorkerCleanup(RuntimeError):
    """The owner must remain retained; launching a replacement is forbidden."""


class GuardOwner:
    """Create an unstarted owner, retain it, then call start exactly once."""

    def __init__(self):
        self.owner_pid = os.getpid()
        self.process = None
        self.context = None
        self.logdir = None
        self.receipt_path = None
        self._lifeline = None
        self._start_called = False
        self._launch_attempted = False
        self._confirmed = None

    def _owned(self):
        if os.getpid() != self.owner_pid:
            raise RuntimeError("A forked caller must not control its parent's native worker")

    def release_inherited(self):
        """Close only this fork's duplicate lifeline; never signal/wait a parent owner."""
        if os.getpid() == self.owner_pid:
            raise RuntimeError("release_inherited is only for a forked copy")
        if self._lifeline is not None:
            os.close(self._lifeline)
            self._lifeline = None

    def start(self, command, *, env, logdir):
        self._owned()
        if self._start_called or self._confirmed is not None:
            raise RuntimeError("A native guard owner cannot be started twice")
        self._start_called = True
        if not sys.platform.startswith("linux"):
            raise RuntimeError("Persistent descendant ownership requires Linux")
        if not command or any(not isinstance(value, str) for value in command):
            raise ValueError("A nonempty native-server command is required")
        environment = dict(env)
        if "PRODOCK_PROCESS_TREE_BOOTSTRAP" in environment:
            raise ValueError("Synthetic BOOTSTRAP is forbidden for a persistent native server")
        from .gpu_common import _strict_context, process_tree_signature
        from ._process_guard import open_pidfd

        context = (
            _strict_context(environment)
            if environment.get("PRODOCK_STRICT_PROCESS_TREE") == "1"
            else {"signature": process_tree_signature(), "qualification": None}
        )
        # This is lifecycle evidence; ordinary public use does not invent a
        # benchmark qualification. Strict mode retains its existing exact check.
        self.context = {
            **context,
            "session_nonce": uuid.uuid4().hex,
            "boundary": "persistent_native_server_lifetime",
            "qualification_required": environment.get("PRODOCK_STRICT_PROCESS_TREE") == "1",
            "command": list(command),
            "owner_pid": self.owner_pid,
            "lifecycle_source": {"path": str(Path(__file__).absolute()), "sha256": file_digest(__file__)},
        }
        self.logdir = Path(logdir).absolute()
        self.logdir.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.receipt_path = self.logdir / "process.json"
        (self.logdir / "owner.json").write_text(json.dumps(self.context, sort_keys=True) + "\n")
        read_fd = caller_fd = None
        try:
            reader, writer = socket.socketpair()
            read_fd, self._lifeline = reader.detach(), writer.detach()
            caller_fd = open_pidfd(self.owner_pid)
            command = [
                sys.executable,
                "-I",
                str(Path(__file__).with_name("_process_guard.py")),
                "--lifeline",
                str(read_fd),
                "--caller-pidfd",
                str(caller_fd),
                "--receipt",
                str(self.receipt_path),
                "--context-json",
                json.dumps(self.context),
                "--command-json",
                json.dumps(self.context["command"]),
            ]
            with (self.logdir / "guard.log").open("x") as stream:
                # Set before Popen: interruption during construction still
                # retains the lifeline and receipt location on this owner.
                self._launch_attempted = True
                self.process = subprocess.Popen(
                    command,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    pass_fds=(read_fd, caller_fd),
                    env=environment,
                )
        except BaseException:
            self._cancel()
            raise
        finally:
            for fd in (read_fd, caller_fd):
                if fd is not None:
                    os.close(fd)
        return self

    def _cancel(self):
        if self._lifeline is not None:
            channel = socket.socket(fileno=self._lifeline)
            self._lifeline = None
            with channel:
                # shutdown affects inherited duplicates too: an unrelated
                # fork cannot postpone cancellation by retaining this FD.
                # Unlike writing a pipe, this cannot deliver SIGPIPE.
                try:
                    channel.shutdown(socket.SHUT_WR)
                except OSError as exc:
                    if exc.errno != errno.ENOTCONN:
                        raise

    def poll(self):
        """Guard exit status only; an exited guard is not cleanup confirmation."""
        self._owned()
        return self.process.poll() if self.process is not None else None

    def stop(self, *, timeout=60):
        self._owned()
        self._cancel()
        return self.confirm_cleanup(timeout=timeout)

    def confirm_cleanup(self, *, timeout=60):
        """Observe exact cleanup evidence, without terminating the supervisor."""
        self._owned()
        if self._confirmed is not None:
            return self._confirmed
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not 0 <= timeout < float("inf"):
            raise ValueError("Cleanup observation timeout must be finite and nonnegative")
        if not self._launch_attempted:
            self._confirmed = {"launched": False, "cleanup_complete": True}
            return self._confirmed
        deadline = time.monotonic() + timeout
        while not self.receipt_path.is_file():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise UnconfirmedWorkerCleanup(
                    "No native-worker cleanup receipt; retain this owner and do not relaunch"
                )
            time.sleep(min(0.02, remaining))
        try:
            result = json.loads(self.receipt_path.read_text())
            if not isinstance(result, dict):
                raise ValueError("Native-worker cleanup proof must be a record")
            cleanup = result.get("cleanup", {})
            if (
                not isinstance(cleanup, dict)
                or result.get("context") != self.context
                or result.get("contract") != "linux_subreaper_pidfd"
                or result.get("cleanup_complete") is not True
                or cleanup.get("all_owned_children_reaped") is not True
                or cleanup.get("signaling") != "pidfd_only"
                or cleanup.get("ownership") != "isolated_subreaper_ancestry"
            ):
                raise ValueError("Native-worker cleanup identity/ownership proof is incomplete")
            if self.process is not None:
                # Never kill the supervisor on observation timeout. It may be
                # finishing durable publication after reaping every descendant.
                self.process.wait(timeout=max(0, deadline - time.monotonic()))
            self._confirmed = {
                "launched": True,
                "cleanup_complete": True,
                "result": result,
                "evidence": {"path": str(self.receipt_path), "sha256": file_digest(self.receipt_path)},
            }
            self._cancel()
            return self._confirmed
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            raise UnconfirmedWorkerCleanup(
                "Native-worker cleanup is unconfirmed; retain owner and proof paths"
            ) from exc
