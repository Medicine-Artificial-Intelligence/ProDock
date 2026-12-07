"""Ownership controls use fake GPU identities and fake search, real file locks."""

import concurrent.futures
import os
import signal
import threading
import time
from unittest.mock import patch
import pytest
from prodock.dock import runtime
from prodock.dock.common_binary import BaseBinaryEngine
from prodock.dock.gnina import GninaEngine
from prodock.dock.single import SingleDock
from prodock.dock.vina_gpu import VinaGPUEngine


def test_nested_alias_reuses_owned_descriptor_and_releases_on_error():
    device = "GPU-t06-test-" + str(os.getpid())

    def timeout(signum, frame):
        raise AssertionError("Nested ownership deadlocked")

    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(5)
    try:
        with patch.object(runtime, "_gpu_uuid", return_value=device):
            with pytest.raises(ValueError, match="synthetic"):
                with runtime.gpu_owner("0"):
                    lease = runtime._GPU_LEASE.value
                    with runtime.gpu_owner(device):
                        assert runtime._GPU_LEASE.value is lease
                        raise ValueError("synthetic")
            assert runtime._GPU_LEASE.value is None
            with runtime.gpu_owner("0"):
                pass
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def test_direct_and_single_calls_serialize_and_batch_nesting_does_not_deadlock():
    active = maximum = 0
    mutex = threading.Lock()
    calls = []

    def fake_run(engine, **kwargs):
        nonlocal active, maximum
        assert runtime._GPU_LEASE.value is not None
        with mutex:
            active += 1
            maximum = max(maximum, active)
        time.sleep(0.02)
        with mutex:
            active -= 1
            calls.append(type(engine).__name__)
        return engine

    with (
        patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-t06-test-" + str(os.getpid())}),
        patch.object(runtime, "_gpu_uuid", return_value="GPU-t06-test-" + str(os.getpid())),
        patch.object(BaseBinaryEngine, "run", fake_run),
    ):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(GninaEngine().run)
            second = pool.submit(SingleDock("gnina").run)
            first.result(timeout=5)
            second.result(timeout=5)
        with runtime.gpu_owner("0"):
            GninaEngine().run()
    assert maximum == 1 and len(calls) == 3


def test_cpu_gnina_needs_no_gpu_inventory_or_lease():
    def fake(engine, **kwargs):
        assert getattr(runtime._GPU_LEASE, "value", None) is None
        return engine

    with (
        patch.object(runtime, "_gpu_uuid", side_effect=AssertionError("CPU queried GPU inventory")),
        patch.object(BaseBinaryEngine, "run", fake),
    ):
        GninaEngine().set_no_gpu(True).run()
        GninaEngine().set_cnn_scoring("none").run()


def test_nested_different_device_is_rejected_before_execution():
    with patch.object(runtime, "_gpu_uuid", side_effect=lambda device: "GPU-" + device):
        with runtime.gpu_owner("first"):
            with pytest.raises(RuntimeError, match="same owned device"):
                with runtime.gpu_owner("second"):
                    pass


def test_vina_gpu_direct_entry_holds_and_releases_owner_on_failure():
    def fail(engine, **kwargs):
        assert runtime._GPU_LEASE.value is not None
        raise ValueError("synthetic backend failure")

    with (
        patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-t06-test-" + str(os.getpid())}),
        patch.object(runtime, "_gpu_uuid", return_value="GPU-t06-test-" + str(os.getpid())),
        patch.object(VinaGPUEngine, "_run_owned", fail),
    ):
        with pytest.raises(ValueError, match="synthetic backend failure"):
            VinaGPUEngine().run()
    assert runtime._GPU_LEASE.value is None
