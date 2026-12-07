"""Cancellation for owned executor processes; engine cleanup stays with its guard."""

from contextlib import contextmanager
import os
import select
import signal
import sys
import threading
import time

_PARENT_WATCH_PID = None


def _watch_pool_parent():
    """Stop this worker if its scheduler dies, including uncatchable SIGKILL."""
    global _PARENT_WATCH_PID
    if not sys.platform.startswith("linux") or _PARENT_WATCH_PID == os.getpid():
        return
    import multiprocessing

    parent = multiprocessing.parent_process()
    if parent is None:
        return
    from ._process_guard import open_pidfd

    try:
        fd = open_pidfd(parent.pid)
    except ProcessLookupError:
        os.kill(os.getpid(), signal.SIGTERM)
        return
    if not parent.is_alive():
        os.close(fd)
        os.kill(os.getpid(), signal.SIGTERM)
        return

    def watch():
        try:
            select.select([fd], [], [])
            # Signal only this process. Its active cancellation handler unwinds
            # the engine; independent native guards also watch this worker.
            os.kill(os.getpid(), signal.SIGTERM)
        finally:
            os.close(fd)

    _PARENT_WATCH_PID = os.getpid()
    threading.Thread(target=watch, name="prodock-scheduler-lifetime", daemon=True).start()


def _cancel_owned_pool(pool, observation_seconds):
    """Observe exit without competing with the executor's waitpid thread."""
    processes = list((getattr(pool, "_processes", None) or {}).values())
    manager = getattr(pool, "_executor_manager_thread", None)
    deadline = time.monotonic() + observation_seconds
    descriptors = []
    try:
        if sys.platform.startswith("linux"):
            from ._process_guard import open_pidfd, send_pidfd

            for process in processes:
                try:
                    fd = open_pidfd(process.pid)
                except ProcessLookupError:
                    continue
                if process.is_alive():
                    descriptors.append(fd)
                else:
                    os.close(fd)
        pool.shutdown(wait=False, cancel_futures=True)
        if sys.platform.startswith("linux"):
            for fd in descriptors:
                try:
                    send_pidfd(fd, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            pending = set(descriptors)
            while pending and time.monotonic() < deadline:
                exited, _, _ = select.select(list(pending), [], [], max(0, deadline - time.monotonic()))
                pending.difference_update(exited)
            if pending:
                for fd in pending:
                    try:
                        send_pidfd(fd, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                raise RuntimeError("Docking pool cleanup unconfirmed; inspect guard receipts before resume")
        else:
            for process in processes:
                _signal_process(process, signal.SIGTERM)
        # Only the executor manager reaps its children. Process.join() here
        # races its waitpid and can falsely report a dead child as still live.
        if manager is not None:
            manager.join(max(0, deadline - time.monotonic()))
            if manager.is_alive():
                raise RuntimeError("Docking executor shutdown unconfirmed; inspect before resume")
        else:
            pool.shutdown(wait=True, cancel_futures=True)
        if any(process.exitcode == 86 for process in processes):
            raise RuntimeError("Native guard cleanup unconfirmed; inspect guard receipts before resume")
    finally:
        for fd in descriptors:
            os.close(fd)


def _signal_process(process, signum):
    if sys.platform.startswith("linux"):
        from ._process_guard import open_pidfd, send_pidfd

        try:
            fd = open_pidfd(process.pid)
        except ProcessLookupError:
            return
        try:
            # Acquire the stable descriptor BEFORE checking the retained
            # child. If its PID was already recycled, is_alive() is false.
            if process.is_alive():
                try:
                    send_pidfd(fd, signum)
                except ProcessLookupError:
                    pass
        finally:
            os.close(fd)
    elif process.is_alive():
        (process.kill if signum == signal.SIGKILL else process.terminate)()


@contextmanager
def worker_cancellation():
    """Unwind an active engine before exiting a cancelled pool worker.

    Exiting prevents ProcessPoolExecutor from taking another already queued
    task after it catches an exception from the current task. Thread-based
    test doubles cannot install process signal handlers and retain normal flow.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    cancelled = []
    previous = {}

    def interrupt(signum, frame):
        cancelled.append(signum)
        # Ignore repeated interrupts while native cleanup unwinds.
        for sig in previous:
            signal.signal(sig, signal.SIG_IGN)
        raise KeyboardInterrupt("Docking worker cancelled")

    for sig in (signal.SIGINT, signal.SIGTERM):
        previous[sig] = signal.signal(sig, interrupt)
    try:
        _watch_pool_parent()
        yield
    finally:
        if cancelled:
            # Reusable native workers normally close through their failure
            # path. Explicit close also handles interruption between requests.
            code = 128 + cancelled[0]
            try:
                from .native_worker import close_reusable_worker

                close_reusable_worker()
            except BaseException:
                code = 86  # Retain an explicit unconfirmed-cleanup outcome.
            finally:
                os._exit(code)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def cancelling_pool(pool, observation_seconds=65):
    """Cancel queued work and signal only retained child Process handles.

    The 65s observation window accommodates the existing 60s native guard
    receipt contract. A timeout is an unconfirmed cleanup error, never success.
    """
    old_term = None
    if (
        threading.current_thread() is threading.main_thread()
        and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    ):

        def interrupt(signum, frame):
            raise KeyboardInterrupt("Docking scheduler terminated")

        old_term = signal.signal(signal.SIGTERM, interrupt)
    try:
        try:
            yield pool
        except BaseException:
            # Python 3.11 has no public terminate_workers API. Retain its
            # actual Process objects before shutdown clears the registry.
            _cancel_owned_pool(pool, observation_seconds)
            raise
        else:
            pool.shutdown(wait=True)
    finally:
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)
