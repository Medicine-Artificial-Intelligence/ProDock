"""Capacity is acquired for actual concurrent attempts; canonical seeds survive."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from contextlib import closing
import multiprocessing
import time
import threading
from rdkit import Chem
import pytest
from prodock.preprocess.ligand.capacity import CpuReservations
from prodock.preprocess.ligand import capacity, audited


@pytest.mark.parametrize("free,expected_peak", [(0, 1), (1, 2)])
def test_real_attempt_concurrency_tracks_available_capacity(free, expected_peak):
    budget = CpuReservations(4, multiprocessing.get_context("spawn"))
    assert budget.acquire(4 - free)
    lock = threading.Lock()
    active = peak = 0

    def attempt(reference, seed, index):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.04 if index == 1 else 0.01)
        with lock:
            active -= 1
        return (seed + index, None, 0, 0.0)

    with patch.object(capacity, "_BUDGET", budget), patch.object(audited, "_embed_attempt", side_effect=attempt):
        values = list(audited._embedding_candidates(Chem.MolFromSmiles("CC"), 19, 3, 2))
    assert [row[0] for row in values] == [0, 1, 2]
    assert [row[1] for row in values] == [19, 20, 21]
    assert peak == expected_peak
    assert budget.snapshot() == (4 - free, 4)
    budget.release(4 - free)
    assert budget.snapshot()[0] == 0


def test_retry_capacity_released_when_generator_closes():
    budget = CpuReservations(2, multiprocessing.get_context("spawn"))
    budget.acquire(1)
    with (
        patch.object(capacity, "_BUDGET", budget),
        patch.object(audited, "_embed_attempt", return_value=(None, None, 0, 0.0)),
    ):
        with closing(audited._embedding_candidates(Chem.MolFromSmiles("CC"), 19, 3, 2)) as candidates:
            next(candidates)
            next(candidates)
    assert budget.snapshot() == (1, 2)


def test_all_preparers_reaching_retry_cannot_deadlock():
    budget = CpuReservations(4, multiprocessing.get_context("spawn"))
    budget.acquire(4)

    def retry(_):
        with capacity.embedding_capacity(2) as workers:
            return workers

    with patch.object(capacity, "_BUDGET", budget), ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(retry, range(4))) == [1] * 4
    assert budget.snapshot() == (4, 4)
