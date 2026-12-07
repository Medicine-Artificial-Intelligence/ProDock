"""Synthetic processes only; Linux controls must actually pass before use."""

import importlib.util
import ctypes
import errno
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from prodock.dock.gpu_common import run_captured, process_tree_signature, _strict_context
from prodock.dock import gpu_common
from prodock.dock._process_guard import open_pidfd
from prodock.dock import _process_guard as native_guard

# Linux must execute (and fail if unsupported), never skip all qualification
# controls merely because the interpreter omitted optional Python bindings.
LINUX = sys.platform.startswith("linux")
ROOT = Path(gpu_common.__file__).absolute().parents[2]
BOOTSTRAP = {**os.environ, "PRODOCK_STRICT_PROCESS_TREE": "1", "PRODOCK_PROCESS_TREE_BOOTSTRAP": "1"}


def wait_for(path, timeout=5):
    deadline = time.monotonic() + timeout
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    if not path.exists():
        raise AssertionError(f"Timed out waiting for {path.name}")


def caller_script(command, log, timeout):
    # Namespace skeleton deliberately avoids molecular imports in subprocesses.
    return (
        "import sys,types,pathlib;root=pathlib.Path("
        + repr(str(ROOT))
        + ");"
        + ";".join(
            "m=types.ModuleType("
            + repr(name)
            + ");m.__path__=[str(root/"
            + repr(path)
            + ")];sys.modules["
            + repr(name)
            + "]=m"
            for name, path in [("prodock", "prodock"), ("prodock.dock", "prodock/dock")]
        )
        + ";from prodock.dock.gpu_common import run_captured;run_captured("
        + repr(command)
        + ",log=pathlib.Path("
        + repr(str(log))
        + "),timeout="
        + repr(timeout)
        + ")"
    )


def nested_command(folder, *, exit_leader=False, double_fork=False):
    # Every helper has a finite lifetime even if the code under test is broken.
    marker = folder / "leaf.pid"
    leaf = (
        "import os,signal,time,pathlib;signal.signal(signal.SIGTERM,signal.SIG_IGN);"
        + "pathlib.Path("
        + repr(str(marker))
        + ").write_text(str(os.getpid()));time.sleep(8)"
    )
    if double_fork:
        child = (
            "import os,sys;pid=os.fork();"
            "os._exit(0) if pid else None;os.setsid();os.execv(sys.executable,[sys.executable,'-c',"
            + repr(leaf)
            + "])"
        )
    else:
        child = leaf
    parent = (
        "import subprocess,sys,time,pathlib;subprocess.Popen([sys.executable,'-c',"
        + repr(child)
        + "],start_new_session=True);p=pathlib.Path("
        + repr(str(marker))
        + ")\n"
        + "while not p.exists(): time.sleep(.01)\n"
        + ("sys.exit(7)" if exit_leader else "time.sleep(8)")
    )
    return [sys.executable, "-c", parent]


class PortableProcessTests(unittest.TestCase):
    def test_normal_io_and_exit_code(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "engine.log"
            code = run_captured(
                [sys.executable, "-c", "import sys;print('out');print('err',file=sys.stderr);sys.exit(9)"],
                log=log,
                timeout=2,
                env={k: v for k, v in os.environ.items() if not k.startswith("PRODOCK_")},
            )
            self.assertEqual(code, 9)
            self.assertIn("out", log.read_text())
            self.assertIn("err", log.read_text())
            self.assertEqual(
                json.loads(log.with_name(log.name + ".process.json").read_text())["contract"],
                "owned_process_group_only",
            )

    def test_timeout_keeps_original_command_and_timeout(self):
        with tempfile.TemporaryDirectory() as folder:
            cmd = [sys.executable, "-c", "import time;time.sleep(8)"]
            with self.assertRaises(subprocess.TimeoutExpired) as caught:
                run_captured(cmd, log=Path(folder) / "log", timeout=0.1, env={})
            self.assertEqual(caught.exception.cmd, cmd)
            self.assertEqual(caught.exception.timeout, 0.1)

    def test_keyboard_interrupt_keeps_exception_and_reaps_leader(self):
        with tempfile.TemporaryDirectory() as folder:
            wait = subprocess.Popen.wait
            calls, processes = 0, []

            def interrupt_once(process, *args, **kwargs):
                nonlocal calls
                calls += 1
                processes.append(process)
                if calls == 1:
                    raise KeyboardInterrupt()
                return wait(process, *args, **kwargs)

            with patch.object(subprocess.Popen, "wait", interrupt_once), self.assertRaises(KeyboardInterrupt):
                run_captured(
                    [sys.executable, "-c", "import time;time.sleep(8)"],
                    log=Path(folder) / "log",
                    timeout=2,
                    env={},
                )
            self.assertIsNotNone(processes[0].returncode)

    def test_nested_session_is_explicitly_outside_portable_contract(self):
        # The escaped helper naturally exits; this test makes no PID-based kill.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            finished = root / "finished"
            ready = root / "ready"
            release = root / "release"
            leaf = (
                "import time,pathlib;ready=pathlib.Path("
                + repr(str(ready))
                + ");release=pathlib.Path("
                + repr(str(release))
                + ");ready.write_text('ready');deadline=time.monotonic()+5\n"
                + "while not release.exists() and time.monotonic()<deadline: time.sleep(.01)\n"
                + "if release.exists(): pathlib.Path("
                + repr(str(finished))
                + ").write_text('done')"
            )
            parent = (
                "import subprocess,sys,time;subprocess.Popen([sys.executable,'-c',"
                + repr(leaf)
                + "],start_new_session=True);time.sleep(8)"
            )
            original_wait = subprocess.Popen.wait
            waited_for_ready = False

            def after_startup(process, *args, **kwargs):
                nonlocal waited_for_ready
                if not waited_for_ready:
                    waited_for_ready = True
                    wait_for(ready)
                return original_wait(process, *args, **kwargs)

            with (
                patch.object(subprocess.Popen, "wait", after_startup),
                self.assertRaises(subprocess.TimeoutExpired),
            ):
                run_captured([sys.executable, "-c", parent], log=root / "log", timeout=0.2, env={})
            release.write_text("leader has been reaped")
            wait_for(finished)
            self.assertFalse(
                json.loads((root / "log.process.json").read_text())["qualified_full_descendant_cleanup"]
            )

    def test_strict_unavailable_does_not_launch(self):
        # Exercise the unsupported-platform guard on every test host.
        with (
            patch("prodock.dock.gpu_common.sys.platform", "darwin"),
            patch("prodock.dock.gpu_common.subprocess.Popen") as launch,
            self.assertRaisesRegex(RuntimeError, "Linux pidfds"),
        ):
            run_captured(["never-launch"], log=Path("/unused"), timeout=1, env=BOOTSTRAP)
        launch.assert_not_called()

    def test_qualification_cannot_be_inferred_from_metadata(self):
        with (
            patch("prodock.dock.gpu_common.sys.platform", "linux"),
            patch("prodock.dock.gpu_common.os.pidfd_open", create=True),
            patch("prodock.dock.gpu_common.signal.pidfd_send_signal", create=True),
        ):
            with self.assertRaisesRegex(ValueError, "actual Linux"):
                _strict_context({})

    def test_qualification_rejects_changed_evidence(self):
        from prodock.dock.runtime import file_digest

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            evidence = root / "evidence"
            evidence.write_text("actual controls")
            receipt = {
                "signature": process_tree_signature(),
                "passed": True,
                "failures": 0,
                "skipped": 0,
                "tests_run": 8,
                "source_unchanged": True,
                "controls": [
                    "normal_io",
                    "leader_exit",
                    "timeout",
                    "interrupt",
                    "caller_death",
                    "unrelated_survives",
                    "stale_pidfd",
                    "outer_environment",
                ],
                "evidence": {"path": str(evidence), "sha256": file_digest(evidence)},
                "tests": {"path": str(Path(__file__)), "sha256": file_digest(__file__)},
            }
            path = root / "receipt"
            path.write_text(json.dumps(receipt))
            with (
                patch("prodock.dock.gpu_common.sys.platform", "linux"),
                patch("prodock.dock.gpu_common.os.pidfd_open", create=True),
                patch("prodock.dock.gpu_common.signal.pidfd_send_signal", create=True),
            ):
                receipt["signature"] = process_tree_signature()
                path.write_text(json.dumps(receipt))
                self.assertIsInstance(
                    _strict_context({"PRODOCK_PROCESS_TREE_QUALIFICATION": str(path)})["qualification"], dict
                )
                evidence.write_text("changed controls")
                with self.assertRaisesRegex(ValueError, "changed"):
                    _strict_context({"PRODOCK_PROCESS_TREE_QUALIFICATION": str(path)})


class NativePidfdBindingTests(unittest.TestCase):
    """Mock ABI/error controls only; never stand in for executed Linux cleanup."""

    def setUp(self):
        native_guard._pidfd_libc.cache_clear()
        self.addCleanup(native_guard._pidfd_libc.cache_clear)
        self.addCleanup(ctypes.set_errno, 0)

    def bindings(self, library):
        from contextlib import ExitStack

        stack = ExitStack()
        stack.enter_context(patch.object(native_guard.sys, "platform", "linux"))
        stack.enter_context(patch.object(native_guard.os, "pidfd_open", None, create=True))
        stack.enter_context(patch.object(native_guard.signal, "pidfd_send_signal", None, create=True))
        stack.enter_context(patch.object(native_guard.ctypes, "CDLL", return_value=library))
        return stack

    def test_named_libc_abi_zero_flags_and_null_info(self):
        from types import SimpleNamespace

        library = SimpleNamespace(pidfd_open=Mock(return_value=71), pidfd_send_signal=Mock(return_value=0))
        with self.bindings(library):
            self.assertEqual(native_guard.open_pidfd(123), 71)
            native_guard.send_pidfd(71, signal.SIGKILL)
            self.assertEqual(native_guard.pidfd_backend(), {"pidfd_open": "libc", "pidfd_send_signal": "libc"})
            library.pidfd_open.assert_called_once_with(123, 0)
            library.pidfd_send_signal.assert_called_once_with(71, signal.SIGKILL, None, 0)
            self.assertEqual(library.pidfd_open.argtypes, [ctypes.c_int, ctypes.c_uint])
            self.assertEqual(
                library.pidfd_send_signal.argtypes, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]
            )
            self.assertIs(library.pidfd_open.restype, ctypes.c_int)

    def test_native_errno_preserves_stale_handle_exception(self):
        from types import SimpleNamespace

        def missing(*_):
            ctypes.set_errno(errno.ESRCH)
            return -1

        library = SimpleNamespace(
            pidfd_open=Mock(side_effect=missing), pidfd_send_signal=Mock(side_effect=missing)
        )
        with (
            self.bindings(library),
            patch.object(native_guard.os, "kill", side_effect=AssertionError("numeric signal forbidden")),
        ):
            with self.assertRaises(ProcessLookupError):
                native_guard.open_pidfd(123)
            with self.assertRaises(ProcessLookupError):
                native_guard.send_pidfd(71, signal.SIGKILL)
            native_guard.OwnedTree.send(71, signal.SIGKILL)

    def test_native_permission_failure_is_not_swallowed(self):
        from types import SimpleNamespace

        def denied(*_):
            ctypes.set_errno(errno.EPERM)
            return -1

        library = SimpleNamespace(pidfd_send_signal=Mock(side_effect=denied))
        with self.bindings(library):
            with self.assertRaises(PermissionError):
                native_guard.OwnedTree.send(71, signal.SIGKILL)

    def test_missing_symbols_never_fall_back_to_numeric_pid(self):
        from types import SimpleNamespace

        with (
            self.bindings(SimpleNamespace()),
            patch.object(native_guard.os, "kill", side_effect=AssertionError("numeric signal forbidden")),
        ):
            with self.assertRaisesRegex(RuntimeError, "Linux pidfds"):
                native_guard.require_pidfds()
            with self.assertRaisesRegex(RuntimeError, "fallback is forbidden"):
                native_guard.open_pidfd(123)
            with self.assertRaisesRegex(RuntimeError, "fallback is forbidden"):
                native_guard.send_pidfd(71, 9)

    def test_integer_overflow_rejected_before_foreign_call(self):
        with patch.object(native_guard, "_pidfd_function") as lookup:
            for value in (0, -1, 2147483648):
                with self.assertRaises(ValueError):
                    native_guard.open_pidfd(value)
            with self.assertRaises(ValueError):
                native_guard.send_pidfd(2147483648, 9)
            with self.assertRaises(TypeError):
                native_guard.open_pidfd(1.5)
            lookup.assert_not_called()

    def test_python_bindings_preferred_when_present(self):
        with (
            patch.object(native_guard.sys, "platform", "linux"),
            patch.object(native_guard.os, "pidfd_open", return_value=71, create=True) as opened,
            patch.object(native_guard.signal, "pidfd_send_signal", create=True) as sent,
            patch.object(native_guard.ctypes, "CDLL", side_effect=AssertionError("native fallback not needed")),
        ):
            self.assertEqual(native_guard.open_pidfd(123), 71)
            native_guard.send_pidfd(71, 9)
            opened.assert_called_once_with(123, 0)
            sent.assert_called_once_with(71, 9, None, 0)
            self.assertEqual(native_guard.pidfd_backend(), {"pidfd_open": "python", "pidfd_send_signal": "python"})

    def test_discovery_alone_cannot_qualify_and_route_is_signed(self):
        from types import SimpleNamespace

        library = SimpleNamespace(pidfd_open=Mock(return_value=71), pidfd_send_signal=Mock(return_value=0))
        with self.bindings(library):
            self.assertEqual(
                process_tree_signature()["pidfd_api"], {"pidfd_open": "libc", "pidfd_send_signal": "libc"}
            )
            with self.assertRaisesRegex(ValueError, "actual Linux process qualification"):
                _strict_context({})
            library.pidfd_open.assert_not_called()
            library.pidfd_send_signal.assert_not_called()


@unittest.skipUnless(LINUX, "Requires actual Linux subreaper and pidfd controls on Slurm")
class LinuxProcessGuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def receipt(self):
        path = self.root / "log.process.json"
        wait_for(path)
        result = json.loads(path.read_text())
        self.assertTrue(result["cleanup_complete"], result)
        self.assertTrue(result["cleanup"]["all_owned_children_reaped"])
        self.assertEqual(result["cleanup"]["signaling"], "pidfd_only")
        return result

    def assert_leaf_gone(self):
        pid = int((self.root / "leaf.pid").read_text())
        self.assertFalse((Path("/proc") / str(pid)).exists(), "owned leaf was not reaped")

    def test_normal_io(self):
        code = run_captured(
            [sys.executable, "-c", "import sys;print('out');print('err',file=sys.stderr);sys.exit(13)"],
            log=self.root / "log",
            timeout=3,
            env=BOOTSTRAP,
        )
        self.assertEqual(code, 13)
        self.assertIn("out", (self.root / "log").read_text())
        self.assertIn("err", (self.root / "log").read_text())
        self.receipt()

    def test_leader_exit(self):
        code = run_captured(
            nested_command(self.root, exit_leader=True, double_fork=True),
            log=self.root / "log",
            timeout=3,
            env=BOOTSTRAP,
        )
        self.assertEqual(code, 7)
        self.receipt()
        self.assert_leaf_gone()

    def test_timeout(self):
        command = nested_command(self.root)
        with self.assertRaises(subprocess.TimeoutExpired) as caught:
            run_captured(command, log=self.root / "log", timeout=0.5, env=BOOTSTRAP)
        self.assertEqual(caught.exception.cmd, command)
        self.assertEqual(caught.exception.timeout, 0.5)
        self.receipt()
        self.assert_leaf_gone()

    def test_interrupt(self):
        process = subprocess.Popen(
            [sys.executable, "-c", caller_script(nested_command(self.root), self.root / "log", 5)],
            env=BOOTSTRAP,
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            wait_for(self.root / "leaf.pid")
            process.send_signal(signal.SIGINT)
            self.assertNotEqual(process.wait(timeout=6), 0)
            self.receipt()
            self.assert_leaf_gone()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    def test_caller_death(self):
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                caller_script(nested_command(self.root, double_fork=True), self.root / "log", 6),
            ],
            env=BOOTSTRAP,
            start_new_session=True,
        )
        try:
            wait_for(self.root / "leaf.pid")
            process.kill()
            process.wait()
            result = self.receipt()
            self.assertIn("caller", result["cancelled"])
            self.assert_leaf_gone()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    def test_unrelated_survives(self):
        unrelated = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(8)"], start_new_session=True)
        try:
            run_captured(
                nested_command(self.root, exit_leader=True), log=self.root / "log", timeout=3, env=BOOTSTRAP
            )
            self.assertIsNone(unrelated.poll())
            self.receipt()
            self.assert_leaf_gone()
        finally:
            unrelated.kill()
            unrelated.wait()

    def test_stale_pidfd(self):
        spec = importlib.util.spec_from_file_location("guard_controls", ROOT / "prodock/dock/_process_guard.py")
        guard = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(guard)
        process = subprocess.Popen([sys.executable, "-c", "pass"])
        fd = open_pidfd(process.pid)
        self.assertFalse(os.get_inheritable(fd))
        try:
            process.wait()
            self.assertTrue(guard.exited(fd))
            # A stale stable handle is harmless; no numeric PID fallback occurs.
            with patch.object(guard.os, "kill", side_effect=AssertionError("numeric kill forbidden")):
                guard.OwnedTree.send(fd, signal.SIGKILL)
        finally:
            os.close(fd)

    def test_outer_environment(self):
        output = self.root / "child-env.json"
        command = [
            sys.executable,
            "-c",
            "import os,json,pathlib;pathlib.Path("
            + repr(str(output))
            + ").write_text(json.dumps({k:v for k,v in os.environ.items() if k.startswith('PRODOCK_PROCESS_TREE_')"
            " or k=='PRODOCK_STRICT_PROCESS_TREE'}))",
        ]
        code = gpu_common._run_strict(
            command, log=self.root / "log", timeout=3, env=BOOTSTRAP, clear_control_env=True
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.read_text()), {})
        self.assertTrue(self.receipt()["child_control_environment_cleared"])


class OuterBenchmarkContractTests(unittest.TestCase):
    def test_scientific_wrapper_refuses_bootstrap_before_launch(self):
        from prodock.dock.benchmark_guard import run

        with (
            patch("prodock.dock.gpu_common._run_strict") as launch,
            self.assertRaisesRegex(ValueError, "BOOTSTRAP"),
        ):
            run(
                ["never-launch"],
                log=Path("/unused"),
                receipt=Path("/unused2"),
                qualification=Path("/unused3"),
                env=BOOTSTRAP,
            )
        launch.assert_not_called()

    def test_wrapper_owns_whole_cli_and_strips_inner_controls(self):
        from prodock.dock.benchmark_guard import run

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            qualification = root / "qualification"
            qualification.write_text("{}")
            env = {
                "SLURM_JOB_ID": "synthetic",
                "SLURMD_NODENAME": "test-node",
                "PRODOCK_QUALIFICATION_NODES": "test-node",
            }
            with patch("prodock.dock.gpu_common._run_strict", return_value=23) as launch:
                code = run(
                    ["public-benchmark", "--manifest", "frozen.json"],
                    log=root / "log",
                    receipt=root / "receipt",
                    qualification=qualification,
                    timeout=7,
                    env=env,
                )
            self.assertEqual(code, 23)
            self.assertTrue(launch.call_args.kwargs["clear_control_env"])
            self.assertEqual(launch.call_args.kwargs["env"]["PRODOCK_STRICT_PROCESS_TREE"], "1")
            self.assertEqual(launch.call_args.kwargs["timeout"], 7)
            result = json.loads((root / "receipt").read_text())
            self.assertEqual(result["status"], "command_failed")
            self.assertIn("whole_cli", result["measurement_scope"])

    def test_wrapper_refuses_attempt_overwrite(self):
        from prodock.dock.benchmark_guard import run

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "log").write_text("prior measured attempt")
            with patch("prodock.dock.gpu_common._run_strict") as launch, self.assertRaises(FileExistsError):
                run(
                    ["never-launch"],
                    log=root / "log",
                    receipt=root / "receipt",
                    qualification=root / "qualification",
                    env={
                        "SLURM_JOB_ID": "synthetic",
                        "SLURMD_NODENAME": "test-node",
                        "PRODOCK_QUALIFICATION_NODES": "test-node",
                    },
                )
            launch.assert_not_called()

    def test_new_session_spec_declares_cleanup_gate_and_keeps_original(self):
        from prodock.dock.benchmark_guard import wrap_session_spec
        from copy import deepcopy

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            evidence = root / "evidence"
            evidence.write_text("synthetic")
            qualification = root / "qualification"
            qualification.write_text(
                json.dumps({
                    "passed": True,
                    "skipped": 0,
                    "signature": process_tree_signature(),
                    "evidence": {"path": str(evidence)},
                    "tests": {"path": str(Path(__file__))},
                })
            )
            original = {"argv": ["python", "case.py"], "timeout_s": 60, "environment": {}, "frozen_files": []}
            before = deepcopy(original)
            wrapped = wrap_session_spec(
                original, python=sys.executable, qualification=qualification, engine_timeout_s=50
            )
            self.assertEqual(original, before)
            self.assertEqual(wrapped["argv"][-2:], original["argv"])
            self.assertIn("--session-output", wrapped["argv"])
            self.assertTrue(wrapped["process_supervision"]["must_wait_after_cancellation"])
            self.assertTrue(wrapped["process_supervision"]["abort_scheduler_if_cleanup_unconfirmed"])
            self.assertEqual(len(wrapped["frozen_files"]), 6)
            with self.assertRaisesRegex(ValueError, "precedes|precede"):
                wrap_session_spec(
                    original, python=sys.executable, qualification=qualification, engine_timeout_s=60
                )


if __name__ == "__main__":
    unittest.main()
