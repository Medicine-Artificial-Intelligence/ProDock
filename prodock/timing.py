"""Opt-in public workflow timings; never sum overlapping child intervals.

Wrap construction and ``pipeline.run`` in ``WorkflowTiming(path)``. Imports that
happen before this context are excluded and must be timed by an outer launcher.
Scientific validation belongs in a separate session.
"""
from contextvars import ContextVar
from functools import wraps
import json
import os
from pathlib import Path
import time
import uuid
import warnings
import threading

_ACTIVE = ContextVar('prodock_workflow_timing', default=None)


class WorkflowTiming:
    def __init__(self, path):
        self.path = Path(path)
        self.events = []
        self.stack = []
        self.token = None

    def __enter__(self):
        if self.token is not None:
            raise RuntimeError('WorkflowTiming instances are single-use')
        if _ACTIVE.get() is not None:
            raise RuntimeError('Nested workflow timing sessions are not supported')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Refuse to erase a prior run, including an interrupted run.
        with self.path.open('x') as handle:
            json.dump({'status': 'starting'}, handle)
        self.started = time.perf_counter()
        self.pid = os.getpid()
        self.thread = threading.get_ident()
        self.errors = []
        self.token = _ACTIVE.set(self)
        try:
            self._save('running')
        except BaseException:
            _ACTIVE.reset(self.token)
            raise
        return self

    def _save(self, status):
        record = {'schema': 'prodock.workflow-timing.v1', 'status': status,
                  'pid': self.pid, 'elapsed_seconds': time.perf_counter() - self.started,
                  'timer_scope': 'context_entry_through_context_exit',
                  'events': self.events,
                  'child_intervals_may_overlap': True,
                  'instrumentation_io_included': True, 'telemetry_errors': self.errors}
        temporary = self.path.with_name(self.path.name + '.' + uuid.uuid4().hex + '.tmp')
        try:
            temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def _safe_save(self, status):
        try:
            self._save(status)
        except OSError as exc:
            self.errors.append({'type': type(exc).__name__, 'message': str(exc)})
            # Diagnostics must not replace the original workflow exception.
            try:
                warnings.warn('Workflow timing write failed: ' + str(exc), RuntimeWarning)
            except Warning:
                pass

    def __exit__(self, kind, error, tb):
        _ACTIVE.reset(self.token)
        self._safe_save('completed' if kind is None else 'failed')
        return False


def timed_stage(name):
    """Record calls only inside a WorkflowTiming context; preserve exceptions."""
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            trace = _ACTIVE.get()
            if trace is None or os.getpid() != trace.pid or threading.get_ident() != trace.thread:
                return function(*args, **kwargs)
            index = len(trace.events)
            event = {'stage': name, 'ordinal': index,
                     'parent': trace.stack[-1] if trace.stack else None,
                     'start_seconds': time.perf_counter() - trace.started,
                     'status': 'running'}
            trace.events.append(event)
            trace.stack.append(index)
            trace._safe_save('running')
            try:
                result = function(*args, **kwargs)
                event['status'] = 'completed'
                return result
            except BaseException as exc:
                event.update(status='failed', error_type=type(exc).__name__)
                raise
            finally:
                event['end_seconds'] = time.perf_counter() - trace.started
                event['elapsed_seconds'] = event['end_seconds'] - event['start_seconds']
                trace.stack.pop()
                trace._safe_save('running')
        return wrapped
    return decorate


@timed_stage('docking')
def timed_docking(function, *args, **kwargs):
    return function(*args, **kwargs)
