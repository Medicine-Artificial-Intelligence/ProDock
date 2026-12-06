"""Shared streaming CPU reservations, including speculative embedding threads."""
from contextlib import contextmanager

_BUDGET = None


class CpuReservations:
    def __init__(self, allocation, context):
        self.allocation = allocation
        self.state = context.Array('i', [0, 0], lock=True)

    def acquire(self, count):
        if type(count) is not int or count < 1:
            raise ValueError('Reservation count must be a positive integer')
        with self.state.get_lock():
            if self.state[0] + count > self.allocation:
                return False
            self.state[0] += count
            self.state[1] = max(self.state[1], self.state[0])
            return True

    def release(self, count):
        with self.state.get_lock():
            if count < 1 or count > self.state[0]:
                raise RuntimeError('CPU reservation underflow')
            self.state[0] -= count

    def snapshot(self):
        with self.state.get_lock():
            return tuple(self.state[:])


def initialize_worker(budget):
    global _BUDGET
    from .prep import _worker_initialize
    _worker_initialize()
    _BUDGET = budget


@contextmanager
def embedding_capacity(workers):
    """Use serial fallbacks when no extra capacity is immediately available.

    Never wait while holding a base reservation: multiple preparing parents
    can all reach fallback together without creating a token deadlock.
    Seeds and canonical result-consumption order stay unchanged.
    """
    extra = workers - 1
    acquired = bool(_BUDGET is not None and extra and _BUDGET.acquire(extra))
    active = workers if _BUDGET is None or acquired else 1
    try:
        yield active
    finally:
        if acquired:
            _BUDGET.release(extra)
