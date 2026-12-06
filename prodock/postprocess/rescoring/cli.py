"""JSON-configured multiple-method rescoring for one saved pose ensemble."""

import argparse
import json
from pathlib import Path

import pandas as pd
from rdkit import Chem

from .core import RescoringPipeline, available_methods
from ..gnina_rescore import _sha256, RescoringError


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Multiple fixed-pose rescoring methods"
    )
    parser.add_argument("--list-methods", action="store_true")
    parser.add_argument(
        "--config", help="JSON with methods, executables and optional scoring options"
    )
    parser.add_argument(
        "--poses", help="SDF of poses of ONE ligand in the receptor frame"
    )
    parser.add_argument("--receptor-pdb")
    parser.add_argument("--receptor-pdbqt")
    parser.add_argument("--receptor-id")
    parser.add_argument("--ligand-id")
    parser.add_argument("--engine", help="Original docking engine")
    parser.add_argument("--output-dir")
    args = parser.parse_args(argv)
    if args.list_methods:
        print(json.dumps(available_methods(), indent=2))
        return
    if not all(
        [
            args.config,
            args.poses,
            args.receptor_id,
            args.ligand_id,
            args.engine,
            args.output_dir,
        ]
    ):
        parser.error(
            "config, poses, receptor-id, ligand-id, engine and output-dir are required"
        )
    if not args.receptor_pdb and not args.receptor_pdbqt:
        parser.error("Supply receptor-pdb and/or receptor-pdbqt")
    if Path(args.output_dir).exists():
        parser.error("Output directory already exists")
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text())
    allowed = {
        "methods",
        "executables",
        "cnn",
        "cpu",
        "seed",
        "gpu",
        "gpu_device",
        "gnina_batch_size",
        "reuse_cache_dir",
        "timeout",
        "on_error",
        "consensus_methods",
    }
    if set(config) - allowed:
        parser.error(
            "Unknown configuration keys: " + ", ".join(sorted(set(config) - allowed))
        )
    consensus = config.pop("consensus_methods", None)
    for key, value in config.get("executables", {}).items():
        if "/" in value and not Path(value).is_absolute():
            config["executables"][key] = str(config_path.parent / value)
    input_path = Path(args.poses).resolve()
    before = _sha256(input_path)
    mols = list(Chem.SDMolSupplier(str(input_path), removeHs=False))
    frame = pd.DataFrame(
        [
            dict(
                pose_id=f"pose-{i:06d}",
                receptor_id=args.receptor_id,
                ligand_id=args.ligand_id,
                engine=args.engine,
                pose_rank=i,
                mol=m,
            )
            for i, m in enumerate(mols, 1)
        ]
    )
    receptor = {
        fmt: value
        for fmt, value in [("pdb", args.receptor_pdb), ("pdbqt", args.receptor_pdbqt)]
        if value
    }
    result = RescoringPipeline(**config).rescore(frame, {args.receptor_id: receptor})
    if _sha256(input_path) != before:
        raise RescoringError("Input SDF changed during scoring")
    result.provenance["source_sdf"] = dict(path=str(input_path), sha256=before)
    consensus_frame = result.consensus(consensus) if consensus else None
    if consensus_frame is not None:
        result.provenance["consensus"] = consensus_frame.attrs["consensus"]
    result.export(args.output_dir, consensus=consensus_frame)
    failures = int(result.scores.status.ne("ok").sum())
    print(
        f"{len(frame)} poses, {len(result.scores)} score records, {failures} explicit failures: {args.output_dir}"
    )


if __name__ == "__main__":
    main()
