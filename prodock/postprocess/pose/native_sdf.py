"""Load certified native Smina/GNINA SDF poses without a PDBQT round trip."""

import math
from pathlib import Path


def native_sdf_rows(result):
    """Retain each molecule and native score; invalid records fail explicitly."""
    from rdkit import Chem

    path = Path(result.out_path)
    if path.suffix.lower() != ".sdf":
        raise ValueError("native_sdf_rows requires an SDF docking artifact")
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("Successful docking has no nonempty native SDF artifact")

    def signature():
        stat = path.stat()
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    before = signature()
    # RDKit may accept an otherwise complete last molecule after a truncated
    # writer omitted its record terminator. Require completed native publication.
    with path.open("rb") as handle:
        position = before[2]
        tail = b""
        while position and not tail:
            size = min(position, 4096)
            position -= size
            handle.seek(position)
            tail = handle.read(size).rstrip()
        if not tail.endswith(b"$$$$"):
            raise ValueError(f"Truncated native SDF (missing final record delimiter): {path}")
    rows = []
    for rank, molecule in enumerate(Chem.SDMolSupplier(str(path), removeHs=False), 1):
        if molecule is None or not molecule.GetNumAtoms() or not molecule.GetNumConformers():
            raise ValueError(f"Invalid native SDF pose {rank}: {path}")
        if not molecule.HasProp("minimizedAffinity"):
            raise ValueError(f"Native SDF pose {rank} is missing minimizedAffinity: {path}")
        affinity = float(molecule.GetProp("minimizedAffinity"))
        if not math.isfinite(affinity) or not all(
            math.isfinite(float(value)) for xyz in molecule.GetConformer().GetPositions() for value in xyz
        ):
            raise ValueError(f"Native SDF pose {rank} has nonfinite coordinates/affinity: {path}")
        scores, unavailable = {}, {}
        for key in ("minimizedAffinity", "CNNscore", "CNNaffinity", "CNN_VS"):
            if not molecule.HasProp(key):
                continue
            try:
                value = float(molecule.GetProp(key))
                if not math.isfinite(value):
                    raise ValueError("nonfinite native score")
            except (TypeError, ValueError) as error:
                unavailable[key] = str(error)
            else:
                scores[key] = value
        rows.append(
            {
                "receptor_id": result.receptor_id,
                "ligand_id": result.ligand_id,
                "engine": result.engine_name,
                "pose_rank": rank,
                "affinity": affinity,
                "mol": molecule,
                "score_data": scores,
                "score_metadata": {"source": "native_sdf", "unavailable_numeric_fields": unavailable},
                "pose_metadata": {
                    "native_sdf": {
                        "source_file": str(path),
                        "rank": rank,
                        "properties": {key: molecule.GetProp(key) for key in molecule.GetPropNames()},
                    },
                    "docking_execution": dict(result.metadata or {}),
                },
            }
        )
    if not rows:
        raise ValueError(f"Native SDF contains no poses: {path}")
    if signature() != before:
        raise ValueError(f"Native SDF changed while loading poses: {path}")
    return rows
