"""Bounded process-local Vina contexts with unrounded, all-atom-type maps."""
from collections import OrderedDict
from contextlib import contextmanager
import os
import tempfile
from pathlib import Path
import threading

from prodock.reuse import file_hash, versions

_CONTEXTS = OrderedDict()
_LOCK = threading.RLock()
_PID = os.getpid()
MAX_CONTEXTS = 2


@contextmanager
def context(Vina, receptor, *, center, size, sf_name, cpu, seed, verbosity, no_refine):
    """Lend a context exclusively; seed is part of its immutable identity.

    Vina initializes its search RNG from the stored seed on every dock call and
    resets the ligand/poses when set_ligand_from_file is called. Seed zero/None
    is not eligible. Maps are built before loading any ligand to cover all types.
    """
    global _PID
    if not seed or sf_name not in {"vina", "vinardo"}:
        raise ValueError("Map reuse requires an explicit nonzero seed and vina/vinardo scoring")
    digest = file_hash(receptor)
    key = (id(Vina), digest, tuple(center), tuple(size), sf_name, cpu, seed, verbosity,
           no_refine, tuple(versions("vina").items()))
    with _LOCK:
        if _PID != os.getpid():
            _CONTEXTS.clear()
            _PID = os.getpid()
        hit = key in _CONTEXTS
        if hit:
            vina = _CONTEXTS.pop(key)
        else:
            vina = Vina(sf_name=sf_name, cpu=cpu, seed=seed, verbosity=verbosity, no_refine=no_refine)
            # Parse exactly the receptor bytes used by the cache key.
            with tempfile.TemporaryDirectory(prefix="prodock-vina-map-") as work:
                snapshot = Path(work) / "receptor.pdbqt"
                snapshot.write_bytes(Path(receptor).read_bytes())
                if file_hash(snapshot) != digest:
                    raise RuntimeError("Receptor changed while preparing Vina maps")
                vina.set_receptor(str(snapshot))
                vina.compute_vina_maps(center=list(center), box_size=list(size))
        try:
            yield vina, {"hit": hit, "receptor_sha256": digest, "all_atom_types": True,
                         "storage": "process_memory", "capacity_contexts": MAX_CONTEXTS}
        except BaseException:
            # A partially mutated native object is never offered to another task.
            raise
        else:
            _CONTEXTS[key] = vina
            while len(_CONTEXTS) > MAX_CONTEXTS:
                _CONTEXTS.popitem(last=False)


def clear_contexts():
    with _LOCK:
        _CONTEXTS.clear()
