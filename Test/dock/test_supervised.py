"""Native deadline process controls; no docking library or molecule is used."""
import subprocess
import time
import unittest

from prodock.dock.supervised import run_backend


class FakeNativeBackend:
    def __init__(self, delay=0, fail=False):
        self.delay = delay
        self.fail = fail
        self.metadata = {"placeholder": True}
        self.called = "fake native operation"

    def run(self, **kwargs):
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("synthetic child failure")


class SupervisedTests(unittest.TestCase):
    def test_success_returns_metadata(self):
        result = run_backend(FakeNativeBackend(), {}, 10)
        self.assertTrue(result["success"])
        self.assertEqual(result["metadata"], {"placeholder": True})

    def test_deadline_kills_native_child(self):
        start = time.monotonic()
        with self.assertRaises(subprocess.TimeoutExpired):
            run_backend(FakeNativeBackend(delay=5), {}, 0.1)
        self.assertLess(time.monotonic() - start, 3)

    def test_child_failure_is_reported(self):
        with self.assertRaisesRegex(RuntimeError, "synthetic child failure"):
            run_backend(FakeNativeBackend(fail=True), {}, 10)
