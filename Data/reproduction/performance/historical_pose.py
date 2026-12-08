"""Reconstruct pre-storage poses via the archived original parse/AddHs route.

No docking. Inputs are existing engine outputs, original graph references and
atom maps. A reconstructed pose must reproduce every retained float32 coordinate
and the complete molecular graph/order exactly before it can explain a boundary.
"""

from pathlib import Path
from common import A, read, sha
import functools


@functools.lru_cache(maxsize=1)
def catalog():
    results = {r["task_id"]: r for r in read(A / "campaign/full_results.json")}
    preparations = {r["compound_id"]: r for r in read(A / "preparation.json")}
    return results, preparations


@functools.lru_cache(maxsize=4)
def task_models(task_id, compound_id):
    from prodock.preprocess.ligand.audited import load_mapped_models

    results, preparations = catalog()
    result = results[task_id]
    preparation = preparations[compound_id]["preparation"]
    assert result["state"] == "engine_returned"
    base = A / "ligands" / compound_id
    inputs = {
        "output": A / "docked" / Path(result["out_path"]).parts[-3] / compound_id / "poses.pdbqt",
        "graph": base / "graph_reference.sdf",
        "map": base / "atom_map.json",
    }
    hashes = {key: sha(path) for key, path in inputs.items()}
    assert hashes["output"] == result["output_sha256"]
    assert hashes["graph"] == preparation["hashes"]["graph_reference.sdf"]
    assert hashes["map"] == preparation["hashes"]["atom_map.json"]
    models = load_mapped_models(inputs["output"], inputs["graph"], inputs["map"])
    return {p["rank"]: p for p in models if p["valid"]}, {
        "paths": {k: str(v) for k, v in inputs.items()},
        "sha256": hashes,
    }


def reconstruct(frame):
    import numpy as np
    from rdkit import Chem
    from store_benchmark import atom_bond_identity

    pid = frame["pose_id"]
    task_id, rank_text = pid.rsplit("_rank", 1)
    rank = int(rank_text)
    assert rank == frame["pose_rank"]
    models, provenance = task_models(task_id, frame["ligand_id"])
    pose = models[rank]
    assert pose["score"] == frame["affinity"]
    assert provenance["sha256"]["output"] == frame["pose_metadata"]["output_sha256"]
    for short, key in [("graph", "graph_reference.sdf"), ("map", "atom_map.json")]:
        assert provenance["sha256"][short] == frame["pose_metadata"]["input_preparation"][key]
    heavy = pose["mol"]
    before = heavy.GetConformer().GetPositions().copy()
    original = Chem.AddHs(heavy, addCoords=True)
    assert np.array_equal(before, original.GetConformer().GetPositions()[: len(before)])
    assert atom_bond_identity(original) == atom_bond_identity(frame["mol"]), (
        "Reconstructed graph/order differs",
        pid,
    )
    quantized = original.GetConformer().GetPositions().astype(np.float32).astype(float)
    assert np.array_equal(quantized, frame["mol"].GetConformer().GetPositions()), (
        "Reconstructed float32 coordinates differ",
        pid,
    )
    return original, provenance
