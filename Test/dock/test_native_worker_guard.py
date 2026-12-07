"""Opaque lifecycle controls; actual Linux cases must execute under Slurm."""

import copy
import json
import os
from pathlib import Path
import subprocess
import socket
import signal
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from prodock.dock import gpu_common, _process_guard
from prodock.dock import native_worker_guard as module


def completion(owner):
    return {
        "context": owner.context,
        "contract": "linux_subreaper_pidfd",
        "cleanup_complete": True,
        "cleanup": {
            "all_owned_children_reaped": True,
            "signaling": "pidfd_only",
            "ownership": "isolated_subreaper_ancestry",
        },
    }


class NativeGuardContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.signature = {"opaque": "source/runtime signature, never Linux qualification"}

    def start(self, owner, *, launch=None, env=None):
        process = Mock()
        process.wait.return_value = 0
        launcher = launch if launch is not None else Mock(return_value=process)
        with (
            patch.object(module.sys, "platform", "linux"),
            patch.object(gpu_common, "process_tree_signature", return_value=self.signature),
            patch.object(_process_guard, "open_pidfd", side_effect=lambda pid: os.open(os.devnull, os.O_RDONLY)),
            patch.object(module.subprocess, "Popen", launcher),
        ):
            owner.start(["opaque-server"], env={} if env is None else env, logdir=self.root / "guard")
        return process, launcher

    def test_owner_retained_before_launch_and_exact_proof_required(self):
        owner = module.GuardOwner()
        self.assertIsNone(owner.process)
        self.assertIsNone(owner.receipt_path)
        process, launcher = self.start(owner)
        self.addCleanup(owner._cancel)
        args = launcher.call_args.args[0]
        self.assertNotIn("--timeout", args)
        self.assertIsNone(owner.context["qualification"])
        self.assertEqual(owner.context["command"], ["opaque-server"])
        self.assertEqual(owner.logdir.stat().st_mode & 0o777, 0o700)
        with self.assertRaises(module.UnconfirmedWorkerCleanup):
            owner.stop(timeout=0)
        self.assertIs(owner.process, process)
        process.kill.assert_not_called()
        process.terminate.assert_not_called()
        value = completion(owner)
        value["context"] = {**owner.context, "session_nonce": "another"}
        owner.receipt_path.write_text(json.dumps(value))
        with self.assertRaises(module.UnconfirmedWorkerCleanup):
            owner.confirm_cleanup(timeout=0)
        owner.receipt_path.write_text(json.dumps(completion(owner)))
        proof = owner.confirm_cleanup(timeout=0)
        self.assertTrue(proof["cleanup_complete"])
        self.assertEqual(proof["evidence"]["path"], str(owner.receipt_path))
        self.assertIs(owner.stop(timeout=0), proof)
        with self.assertRaises(RuntimeError):
            owner.start(["again"], env={}, logdir=self.root / "again")

    def test_incomplete_cleanup_or_guard_exit_never_permits_replacement(self):
        owner = module.GuardOwner()
        process, _ = self.start(owner)
        self.addCleanup(owner._cancel)
        for mutation in ("reaped", "signal", "ownership", "command", "source"):
            value = copy.deepcopy(completion(owner))
            if mutation == "reaped":
                value["cleanup"]["all_owned_children_reaped"] = False
            elif mutation == "signal":
                value["cleanup"]["signaling"] = "numeric_pid"
            elif mutation == "ownership":
                value["cleanup"]["ownership"] = "process_group"
            elif mutation == "command":
                value["context"]["command"] = ["another"]
            else:
                value["context"]["lifecycle_source"]["sha256"] = "changed"
            owner.receipt_path.write_text(json.dumps(value))
            with self.subTest(mutation=mutation), self.assertRaises(module.UnconfirmedWorkerCleanup):
                owner.stop(timeout=0)
        owner.receipt_path.write_text(json.dumps(completion(owner)))
        process.wait.side_effect = subprocess.TimeoutExpired("guard", 0)
        with self.assertRaises(module.UnconfirmedWorkerCleanup):
            owner.stop(timeout=0)
        self.assertIsNone(owner._confirmed)
        process.kill.assert_not_called()
        process.terminate.assert_not_called()

    def test_interrupted_start_keeps_lifeline_cancellation_and_receipt_barrier(self):
        owner = module.GuardOwner()
        with self.assertRaises(KeyboardInterrupt):
            self.start(owner, launch=Mock(side_effect=KeyboardInterrupt))
        self.assertTrue(owner._launch_attempted)
        self.assertIsNone(owner._lifeline)
        self.assertIsNotNone(owner.receipt_path)
        with self.assertRaises(module.UnconfirmedWorkerCleanup):
            owner.stop(timeout=0)
        with self.assertRaises(RuntimeError):
            owner.start(["replacement"], env={}, logdir=self.root / "replacement")

    def test_strict_mode_delegates_qualification_and_never_allows_bootstrap(self):
        owner = module.GuardOwner()
        with patch.object(gpu_common, "_strict_context", side_effect=ValueError("unqualified")) as context:
            with self.assertRaisesRegex(ValueError, "unqualified"):
                self.start(owner, env={"PRODOCK_STRICT_PROCESS_TREE": "1"})
        context.assert_called_once()
        self.assertFalse(owner._launch_attempted)
        self.assertEqual(owner.stop(timeout=0), {"launched": False, "cleanup_complete": True})
        other = module.GuardOwner()
        with self.assertRaisesRegex(ValueError, "BOOTSTRAP"):
            self.start(other, env={"PRODOCK_PROCESS_TREE_BOOTSTRAP": "1"})
        self.assertFalse(other._launch_attempted)

    def test_forked_copy_only_releases_its_duplicate_lifeline(self):
        owner = module.GuardOwner()
        process, _ = self.start(owner)
        self.addCleanup(owner._cancel)
        with patch.object(module.os, "getpid", return_value=owner.owner_pid + 1):
            with self.assertRaises(RuntimeError):
                owner.stop(timeout=0)
            with self.assertRaises(RuntimeError):
                owner.poll()
            owner.release_inherited()
        self.assertIsNone(owner._lifeline)
        process.wait.assert_not_called()
        process.kill.assert_not_called()
        process.terminate.assert_not_called()

    def test_stopped_unstarted_owner_cannot_launch_later(self):
        owner = module.GuardOwner()
        self.assertFalse(owner.stop(timeout=0)["launched"])
        with self.assertRaises(RuntimeError):
            owner.start(["late"], env={}, logdir=self.root / "late")

    def test_cancel_wakes_guard_even_when_another_copy_keeps_writer_open(self):
        reader, writer = socket.socketpair()
        self.addCleanup(reader.close)
        owner = module.GuardOwner()
        owner._lifeline = writer.detach()
        duplicate = os.dup(owner._lifeline)
        self.addCleanup(os.close, duplicate)
        owner._cancel()
        reader.settimeout(0.2)
        self.assertEqual(reader.recv(1), b"")


@unittest.skipUnless(
    sys.platform.startswith("linux") and os.environ.get("SLURM_JOB_ID"),
    "Actual Linux lifecycle integration requires a Slurm qualification run",
)
class LinuxNativeGuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.env = {key: value for key, value in os.environ.items() if not key.startswith("PRODOCK_")}

    def wait_file(self, path):
        deadline = time.monotonic() + 10
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(path.exists(), str(path))

    def nested(self, *, leader_exit=False):
        leaf = (
            "import os,time,pathlib;pathlib.Path("
            + repr(str(self.root / "leaf.pid"))
            + ").write_text(str(os.getpid()));time.sleep(15)"
        )
        parent = (
            'import subprocess,sys,time,pathlib;subprocess.Popen([sys.executable,"-c",'
            + repr(leaf)
            + "],start_new_session=True);"
            "p=pathlib.Path("
            + repr(str(self.root / "leaf.pid"))
            + ")\nwhile not p.exists():time.sleep(.01)\n"
            + ("sys.exit(7)" if leader_exit else "time.sleep(15)")
        )
        return [sys.executable, "-c", parent]

    def test_stop_reaps_escaped_descendant_before_restart(self):
        owner = module.GuardOwner()
        self.addCleanup(owner.stop)
        owner.start(self.nested(), env=self.env, logdir=self.root / "guard")
        self.wait_file(self.root / "leaf.pid")
        fd = _process_guard.open_pidfd(int((self.root / "leaf.pid").read_text()))
        self.addCleanup(os.close, fd)
        self.assertTrue(owner.stop()["cleanup_complete"])
        self.assertTrue(_process_guard.exited(fd))
        replacement = module.GuardOwner()
        self.addCleanup(replacement.stop)
        replacement.start([sys.executable, "-c", 'print("next")'], env=self.env, logdir=self.root / "next")
        self.assertTrue(replacement.confirm_cleanup()["cleanup_complete"])

    def test_leader_exit_still_reaps_escaped_descendant(self):
        owner = module.GuardOwner()
        self.addCleanup(owner.stop)
        owner.start(self.nested(leader_exit=True), env=self.env, logdir=self.root / "guard")
        proof = owner.confirm_cleanup()
        self.assertEqual(proof["result"]["returncode"], 7)
        self.assertTrue(proof["result"]["cleanup"]["all_owned_children_reaped"])

    def test_unrelated_fork_retaining_lifeline_cannot_delay_cancellation(self):
        owner = module.GuardOwner()
        self.addCleanup(owner.stop)
        owner.start(self.nested(), env=self.env, logdir=self.root / "guard")
        self.wait_file(self.root / "leaf.pid")
        child = os.fork()
        if child == 0:
            time.sleep(15)
            os._exit(0)
        fd = _process_guard.open_pidfd(child)
        try:
            self.assertTrue(owner.stop(timeout=5)["cleanup_complete"])
            self.assertFalse(_process_guard.exited(fd), "The unrelated test child must survive guard cleanup")
        finally:
            _process_guard.send_pidfd(fd, signal.SIGKILL)
            os.waitpid(child, 0)
            os.close(fd)

    def test_caller_death_during_active_call_retains_cleanup_proof(self):
        root = Path(module.__file__).resolve().parents[2]
        prefix = (
            "import sys,types,pathlib,os,time;root=pathlib.Path(" + repr(str(root)) + ");"
            'p=types.ModuleType("prodock");p.__path__=[str(root/"prodock")];sys.modules["prodock"]=p;'
            'p=types.ModuleType("prodock.dock");p.__path__=[str(root/"prodock/dock")];sys.modules["prodock.dock"]=p;'
            "from prodock.dock.native_worker_guard import GuardOwner;owner=GuardOwner();owner.start("
            + repr(self.nested())
            + ",env=dict(os.environ),logdir="
            + repr(str(self.root / "guard"))
            + ");"
            "p=pathlib.Path("
            + repr(str(self.root / "die"))
            + ")\nwhile not p.exists():time.sleep(.01)\nos._exit(9)"
        )
        caller = subprocess.Popen([sys.executable, "-c", prefix], env=self.env)
        try:
            self.wait_file(self.root / "leaf.pid")
            fd = _process_guard.open_pidfd(int((self.root / "leaf.pid").read_text()))
            self.addCleanup(os.close, fd)
            (self.root / "die").touch()
            self.assertEqual(caller.wait(timeout=10), 9)
            self.wait_file(self.root / "guard/process.json")
            proof = json.loads((self.root / "guard/process.json").read_text())
            self.assertTrue(proof["cleanup_complete"])
            self.assertTrue(_process_guard.exited(fd))
        finally:
            (self.root / "die").touch()
            caller.wait(timeout=20)


if __name__ == "__main__":
    unittest.main()
