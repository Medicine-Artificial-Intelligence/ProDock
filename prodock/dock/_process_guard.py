"""Standalone Linux descendant supervisor; deliberately imports no ProDock code.

The guard has its own session and survives cancellation of its caller's group.
PR_SET_CHILD_SUBREAPER retains double-fork/setsid orphans. Only descendants
proven through live owned parent handles are registered, and all signaling uses
pidfds, never numeric PIDs or guessed process groups. A caller pidfd plus a
private pipe cover both caller death and explicit cancellation.
"""

from __future__ import annotations

import argparse
import ctypes
from functools import lru_cache
import json
import os
import operator
from pathlib import Path
import select
import resource
import signal
import subprocess
import sys
import time


@lru_cache(maxsize=1)
def _pidfd_libc():
    """Named glibc interfaces only; never guess architecture syscall numbers.

    CPython may be built against older headers even when the runtime exports
    these functions. The ABI is declared in glibc's sys/pidfd.h: pid_t/int,
    unsigned flags, and a nullable siginfo_t pointer. No syscall is issued by
    discovery. Actual availability/semantics require the Linux control suite.
    """
    if not sys.platform.startswith("linux"):
        return None
    try:
        library = ctypes.CDLL(None, use_errno=True)
    except OSError:
        return None
    signatures = {
        "pidfd_open": [ctypes.c_int, ctypes.c_uint],
        "pidfd_send_signal": [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint],
    }
    for name, arguments in signatures.items():
        function = getattr(library, name, None)
        if function is not None:
            function.argtypes = arguments
            function.restype = ctypes.c_int
    return library


def _pidfd_function(name):
    if not sys.platform.startswith("linux"):
        return None, "unavailable"
    module = os if name == "pidfd_open" else signal
    function = getattr(module, name, None)
    if callable(function):
        return function, "python"
    library = _pidfd_libc()
    function = getattr(library, name, None) if library is not None else None
    return (function, "libc") if callable(function) else (None, "unavailable")


def pidfd_backend():
    """Discovery metadata, never proof that kernel operations are qualified."""
    return {name: _pidfd_function(name)[1] for name in ("pidfd_open", "pidfd_send_signal")}


def require_pidfds():
    if "unavailable" in pidfd_backend().values():
        raise RuntimeError("Strict descendants require Linux pidfds via Python or named libc functions")


def _c_int(value, *, minimum):
    value = operator.index(value)
    if not minimum <= value <= 2147483647:
        raise ValueError("pidfd argument is outside the nonnegative Linux int range")
    return value


def open_pidfd(pid):
    pid = _c_int(pid, minimum=1)
    function, backend = _pidfd_function("pidfd_open")
    if function is None:
        raise RuntimeError("Linux pidfds are unavailable; numeric PID fallback is forbidden")
    result = function(pid, 0)
    if backend == "libc" and result == -1:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return result


def send_pidfd(fd, sig):
    fd, sig = _c_int(fd, minimum=0), _c_int(sig, minimum=0)
    function, backend = _pidfd_function("pidfd_send_signal")
    if function is None:
        raise RuntimeError("Linux pidfds are unavailable; numeric PID fallback is forbidden")
    # NULL siginfo and zero flags retain single-process pidfd signaling.
    result = function(fd, sig, None, 0)
    if backend == "libc" and result == -1:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


def exited(fd):
    return bool(select.select([fd], [], [], 0)[0])


def process_parent(pid):
    # comm can contain spaces and parentheses; fields after its final ')' are
    # state, ppid, ... . Opening a pidfd before this read pins the signaled task.
    return int((Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[1])


def children(pid):
    result = set()
    for task in (Path("/proc") / str(pid) / "task").iterdir():
        try:
            result.update(int(value) for value in (task / "children").read_text().split())
        except (FileNotFoundError, ProcessLookupError):
            pass
    return result


class OwnedTree:
    def __init__(self):
        require_pidfds()
        libc = ctypes.CDLL(None, use_errno=True)
        # linux/prctl.h PR_SET_CHILD_SUBREAPER; configuration affects this
        # isolated guard only, never the application's unrelated children.
        if libc.prctl(36, ctypes.c_ulong(1), ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0)):
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        # An inherited SIG_IGN would auto-reap children and remove the stable
        # unreaped-leader interval used to acquire its first pidfd safely.
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        self.pid = os.getpid()
        self.self_fd = open_pidfd(self.pid)
        self.handles = {}
        self.reaped = {}
        self.discovered = 0
        # Cleanup uses bounded waves. Killing an owned ancestor reparents its
        # not-yet-registered descendants here for the next wave.
        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        self.handle_limit = min(256, soft - 32) if soft != resource.RLIM_INFINITY else 256
        if self.handle_limit < 16:
            raise RuntimeError("Strict cleanup requires at least 48 open-file slots")

    def register(self, pid, parent_fd, parent_pid):
        previous = self.handles.get(pid)
        if previous is not None:
            if not exited(previous):
                return False
            os.close(previous)
            del self.handles[pid]
        try:
            fd = open_pidfd(pid)
        except ProcessLookupError:
            return False
        try:
            ppid = process_parent(pid)
            # Check AFTER reading ppid. A live parent handle proves that this
            # parent's numeric PID has not been recycled during the read. If
            # orphaning raced, the subreaper will discover the child next pass.
            if ppid != parent_pid or exited(parent_fd) or exited(fd):
                os.close(fd)
                return False
        except (FileNotFoundError, ProcessLookupError):
            os.close(fd)
            return False
        self.handles[pid] = fd
        self.discovered += 1
        return True

    @staticmethod
    def send(fd, sig):
        try:
            send_pidfd(fd, sig)
        except ProcessLookupError:
            pass

    def discover(self, *, stop=False):
        pending = [(self.pid, self.self_fd)]
        seen, added = set(), 0
        while pending:
            parent_pid, parent_fd = pending.pop()
            if parent_pid in seen or exited(parent_fd):
                continue
            seen.add(parent_pid)
            if stop and parent_pid != self.pid:
                self.send(parent_fd, signal.SIGSTOP)
            try:
                candidates = children(parent_pid)
            except (FileNotFoundError, ProcessLookupError):
                continue
            for pid in candidates:
                if len(self.handles) >= self.handle_limit and pid not in self.handles:
                    return added
                added += self.register(pid, parent_fd, parent_pid)
                if pid in self.handles:
                    pending.append((pid, self.handles[pid]))
        return added

    def reap(self):
        while True:
            try:
                pid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return False
            if not pid:
                return True
            # Do not overwrite a leader's saved result if a numeric PID is
            # reused later. Signals never consult this numeric result index.
            self.reaped.setdefault(pid, os.waitstatus_to_exitcode(status))

    def cleanup(self):
        passes = 0
        # Freeze forks before walking deeper, then kill through stable pidfds.
        # Repeat after reparenting: a child created during a STOP race remains
        # in this subreaper's ancestry even if it changed session/double-forked.
        while True:
            for pid, fd in list(self.handles.items()):
                if exited(fd):
                    os.close(fd)
                    del self.handles[pid]
            self.discover(stop=True)
            for fd in tuple(self.handles.values()):
                self.send(fd, signal.SIGKILL)
            remaining = self.reap()
            passes += 1
            if not remaining:
                break
            time.sleep(0.01)
        return {
            "descendants_discovered": self.discovered,
            "cleanup_passes": passes,
            "all_owned_children_reaped": True,
            "signaling": "pidfd_only",
            "ownership": "isolated_subreaper_ancestry",
        }

    def close(self):
        for fd in [self.self_fd, *self.handles.values()]:
            os.close(fd)


def supervise(command, *, lifeline, caller_pidfd, timeout, child_env=None):
    tree = OwnedTree()
    process, result = None, {"contract": "linux_subreaper_pidfd", "cleanup_complete": False}
    start = time.monotonic()
    cancelled = False

    def request_stop(*_):
        nonlocal cancelled
        cancelled = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        if exited(caller_pidfd) or select.select([lifeline], [], [], 0)[0]:
            result["cancelled"] = "caller_gone_before_launch"
            return result
        process = subprocess.Popen(command, start_new_session=True, close_fds=True, env=child_env)
        # Popen has not waited/reaped this PID; pidfd acquisition cannot address
        # an unrelated recycled leader, including an immediately exiting one.
        leader_fd = open_pidfd(process.pid)
        tree.handles[process.pid] = leader_fd
        tree.discovered += 1
        while not exited(leader_fd):
            if cancelled or exited(caller_pidfd) or select.select([lifeline], [], [], 0.02)[0]:
                result["cancelled"] = "caller_cancelled_or_died"
                break
            if timeout is not None and time.monotonic() - start >= timeout:
                result["timed_out"] = True
                break
        if not result.get("cancelled") and not result.get("timed_out"):
            # Cleanup will reap the leader together with any orphan descendants.
            result["leader_exited"] = True
    except BaseException as exc:
        result["error"] = {"type": type(exc).__name__, "message": str(exc), "errno": getattr(exc, "errno", None)}
    finally:
        result["cleanup"] = tree.cleanup()
        result["cleanup_complete"] = True
        if process is not None:
            result["returncode"] = tree.reaped.get(process.pid)
            process.returncode = result["returncode"]
        result["elapsed_s"] = time.monotonic() - start
        tree.close()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lifeline", type=int, required=True)
    parser.add_argument("--caller-pidfd", type=int, required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--context-json", required=True)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--command-json", required=True)
    parser.add_argument("--clear-control-env", action="store_true")
    args = parser.parse_args()
    try:
        child_env = None
        if args.clear_control_env:
            child_env = dict(os.environ)
            for name in (
                "PRODOCK_STRICT_PROCESS_TREE",
                "PRODOCK_PROCESS_TREE_QUALIFICATION",
                "PRODOCK_PROCESS_TREE_BOOTSTRAP",
                "PRODOCK_GUARD_SESSION_NONCE",
            ):
                child_env.pop(name, None)
        result = supervise(
            json.loads(args.command_json),
            lifeline=args.lifeline,
            caller_pidfd=args.caller_pidfd,
            timeout=args.timeout,
            child_env=child_env,
        )
        result["child_control_environment_cleared"] = args.clear_control_env
    except BaseException as exc:
        result = {
            "contract": "linux_subreaper_pidfd",
            "cleanup_complete": False,
            "error": {"type": type(exc).__name__, "message": str(exc), "errno": getattr(exc, "errno", None)},
        }
    result["context"] = json.loads(args.context_json)
    # Publish independently of the caller: hard-killed callers cannot write a
    # receipt, but the detached supervisor can still prove completed cleanup.
    path = Path(args.receipt)
    temporary = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
    with temporary.open("x") as stream:
        stream.write(json.dumps(result) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


if __name__ == "__main__":
    main()
