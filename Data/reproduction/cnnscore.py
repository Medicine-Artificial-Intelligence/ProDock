"""Score saved poses with GNINA 1.3.3 or replay the archived GNINA 1.1 experiment."""

import argparse
import io
import json
from pathlib import Path
import re
import subprocess
import tempfile
from zipfile import ZipFile

import pandas as pd
from rdkit import Chem
from prodock.postprocess.gnina_rescore import GninaRescorer

HERE = Path(__file__).resolve().parent


def check_version(executable, expected):
    result = subprocess.run(
        [executable, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30
    )
    match = re.search(r"^\s*gnina\s+v?(\d+(?:\.\d+)+)(?=\s|$)", result.stdout, re.IGNORECASE | re.MULTILINE)
    if result.returncode or not match or match.group(1) != expected:
        raise ValueError(f"Expected GNINA {expected}. Executable reported {result.stdout.strip()!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gnina", default="gnina")
    parser.add_argument(
        "--replay-1-1", action="store_true", help="Use GNINA 1.1 and check each score against the archived run"
    )
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--first", action="store_true")
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()
    scorer = GninaRescorer(args.gnina, cpu=1, seed=42, gpu=False, timeout=300)
    expected_version = "1.1" if args.replay_1_1 else "1.3.3"
    try:
        check_version(scorer.executable, expected_version)
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    args.out.mkdir(parents=True, exist_ok=False)
    with ZipFile(HERE / "data/docking.zip") as z, tempfile.TemporaryDirectory() as tmp:
        tasks = [r for r in json.loads(z.read("tasks.json"))["fresh"] if r.get("sdf")]
        ledger = {
            (r["task_id"], int(r["pose_rank"])): float(r["gnina_cnnscore"])
            for r in json.loads(z.read("cnnscore.json"))
        }
        for task in tasks[:1] if args.first else tasks:
            rows = []
            for mol in Chem.ForwardSDMolSupplier(io.BytesIO(z.read(task["sdf"])), removeHs=False):
                rank = int(mol.GetProp("rank"))
                rows.append(
                    dict(
                        mol=mol,
                        rank=rank,
                        pose_id=f"{task['id']}-{rank:02}",
                        receptor_id=task["receptor_id"],
                        ligand_id=task["compound"],
                        engine="smina",
                    )
                )
            frame = scorer.rescore(
                pd.DataFrame(rows), {task["receptor_id"]: z.extract(task["receptor"], tmp)}
            )
            scores = frame.drop(columns="mol")
            scores["archived_1_1_cnnscore"] = [ledger[task["id"], rank] for rank in scores["rank"]]
            scores.to_csv(args.out / (task["id"] + ".csv"), index=False)
            provenance = frame.attrs["gnina_provenance"]
            (args.out / (task["id"] + ".json")).write_text(json.dumps(provenance, indent=2))
            difference = (scores["gnina_cnnscore"] - scores["archived_1_1_cnnscore"]).abs().max()
            print(
                task["id"],
                "poses",
                len(frame),
                f"GNINA {expected_version} maximum absolute CNNscore difference from archived 1.1",
                difference,
                flush=True,
            )
            if args.replay_1_1 and difference > 1e-4:
                raise ValueError(
                    "CNNscore differs from the archived study scores; compare executable and input provenance"
                )


if __name__ == "__main__":
    main()
