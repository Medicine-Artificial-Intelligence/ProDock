"""Bounded ProLIF workers with an isolated Python 3 wire format.

PyMOL's chempy.pkl modifies pickle._Pickler.dispatch for legacy session files.
Dill can inherit those handlers depending on import order. Keep those external
settings untouched and use a private dispatch table for our process messages.
"""
from collections import deque
from collections.abc import Sized
from concurrent.futures import ProcessPoolExecutor
import io
import multiprocessing
import pickle
import pickletools

import dill
from prolif import Fingerprint
from prolif.parallel import get_n_jobs
from rdkit import Chem
from tqdm.auto import tqdm


class _TransportPickler(dill.Pickler):
    dispatch = type(dill.Pickler.dispatch)(dill.Pickler.dispatch)
    dispatch[bytes] = pickle._Pickler.save_bytes
    dispatch[str] = pickle._Pickler.save_str


def _dumps(value):
    stream = io.BytesIO()
    _TransportPickler(stream, protocol=pickle.HIGHEST_PROTOCOL).dump(value)
    return stream.getvalue()


def _loads(payload):
    return dill.loads(payload)


def _dumps(value):
    buffer = io.BytesIO()
    _TransportPickler(buffer, protocol=pickle.HIGHEST_PROTOCOL).dump(value)
    return buffer.getvalue()


def _loads(value):
    return dill.loads(value)


def _initialize(payload):
    global _FINGERPRINT, _PROTEIN, _RESIDUES
    _FINGERPRINT, _PROTEIN, _RESIDUES = _loads(payload)


def _generate(payload):
    ligand = _loads(payload)
    return _dumps(_FINGERPRINT.generate(
        ligand, _PROTEIN, residues=_RESIDUES, metadata=True))


def _stop_owned_workers(executor):
    """Reap this executor's workers on error/interruption, never other jobs."""
    processes = list((getattr(executor, '_processes', None) or {}).values())
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=1)
    for process in processes:
        if process.is_alive():
            process.kill()
    for process in processes:
        process.join(timeout=1)
    executor.shutdown(wait=True, cancel_futures=True)


class TransportSafeFingerprint(Fingerprint):
    """Preserve ProLIF definitions/serial/bridged behavior; isolate pool IO."""

    def _run_iter_parallel(self, lig_iterable, prot_mol, residues=None,
                           progress=True, n_jobs=None, **kwargs):
        workers = get_n_jobs(n_jobs, capped=False) or multiprocessing.cpu_count()
        payload = _dumps((self, prot_mol, residues))
        # Check the wire format without reconstructing dynamic interaction
        # classes in the parent (which would mutate ProLIF's global registry).
        # Initializer errors are propagated by ProcessPoolExecutor.
        for _ in pickletools.genops(payload):
            pass
        iterator = iter(lig_iterable)
        total = len(lig_iterable) if isinstance(lig_iterable, (Sized, Chem.SDMolSupplier)) else None
        executor = ProcessPoolExecutor(max_workers=workers,
            initializer=_initialize, initargs=(payload,))
        pending = deque()
        result = {}
        bar = tqdm(total=total, disable=not progress, **kwargs)
        try:
            for _ in range(2 * workers):
                try:
                    ligand = next(iterator)
                except StopIteration:
                    break
                pending.append(executor.submit(_generate, _dumps(ligand)))
            while pending:
                # Input order is invariant; completion order never assigns IDs.
                result[len(result)] = _loads(pending.popleft().result())
                bar.update()
                try:
                    ligand = next(iterator)
                except StopIteration:
                    continue
                pending.append(executor.submit(_generate, _dumps(ligand)))
        except BaseException:
            _stop_owned_workers(executor)
            raise
        else:
            executor.shutdown(wait=True)
        finally:
            bar.close()
        return result
