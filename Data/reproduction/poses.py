"""Evaluate crystal pose recovery in the receptor frame and paired saved-pose CNNscore selection."""

import argparse
from collections import Counter, defaultdict
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from rdkit import Chem

from prodock.postprocess.metrics.dock_power import DockEvaluator

DATA = Path(__file__).resolve().parent / "data"


def models(text):
    rank = None
    lines = []
    for line in text.splitlines():
        if line.startswith("MODEL"):
            if rank is not None:
                raise ValueError("Nested PDBQT model")
            rank, lines = int(line.split()[1]), []
        elif line.startswith("ENDMDL"):
            if rank is None:
                raise ValueError("Unexpected model terminator")
            yield rank, lines
            rank = None
        elif rank is not None and line.startswith(("ATOM", "HETATM")):
            lines.append(line)
    if rank is not None:
        raise ValueError("Truncated PDBQT model")


def coordinates(lines, mapping, n):
    atoms = mapping["serial_to_reference_index"]
    types = mapping["serial_to_atom_type"]
    result = np.full((n, 3), np.nan)
    seen = set()
    for line in lines:
        serial = str(int(line[6:11]))
        if serial in seen or line.split()[-1] != types[serial]:
            raise ValueError("Atom identity differs from the frozen input map")
        seen.add(serial)
        if serial in atoms:
            result[atoms[serial]] = [float(line[i : i + 8]) for i in (30, 38, 46)]
    if not np.isfinite(result).all():
        raise ValueError("Missing heavy-atom coordinates")
    return result


def fixed_frame_rmsd(ref, xyz, matches, evaluator):
    pose = Chem.Mol(ref)
    for i, position in enumerate(xyz):
        pose.GetConformer().SetAtomPosition(i, position)
    stereo = Chem.Mol(pose)
    Chem.AssignStereochemistryFrom3D(stereo, replaceExistingTags=True)
    Chem.AssignStereochemistry(stereo, cleanIt=True, force=True)
    for atom in ref.GetAtoms():
        if atom.HasProp("_CIPCode") and atom.GetProp("_CIPCode") in ("R", "S"):
            other = stereo.GetAtomWithIdx(atom.GetIdx())
            if not other.HasProp("_CIPCode") or other.GetProp("_CIPCode") != atom.GetProp("_CIPCode"):
                return float("inf")
    for bond in ref.GetBonds():
        if bond.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ):
            if stereo.GetBondWithIdx(bond.GetIdx()).GetStereo() != bond.GetStereo():
                return float("inf")
    return min(evaluator.rmsd(ref, pose, atom_map=list(enumerate(m)), align=False) for m in matches)


def evaluate(z, panel, output):
    tasks = json.loads(z.read("tasks.json"))[panel]
    ledger = {(r["task_id"], int(r["pose_rank"])): r for r in json.loads(z.read("cnnscore.json"))}
    counts = defaultdict(Counter)
    refs = {}
    evaluator = DockEvaluator(engine="rdkit")
    for task in tasks:
        name = task["id"]
        if output:
            record = output / name / "result.json"
            if not record.is_file():
                continue
            returned = json.loads(record.read_text())["status"] == "returned"
            text = (record.parent / "poses.pdbqt").read_text() if returned else None
        else:
            text = z.read(task["saved"]).decode() if task["saved"] else None
        stat = counts[task["engine"]]
        stat["attempts"] += 1
        if text is None:
            stat["no_poses"] += 1
            continue
        if task["reference"] not in refs:
            ref = next(Chem.ForwardSDMolSupplier(io.BytesIO(z.read(task["reference"])), removeHs=True))
            matches = ref.GetSubstructMatches(ref, useChirality=True, uniquify=False, maxMatches=100001)
            if not 0 < len(matches) <= 100000:
                raise ValueError("Reference automorphism count outside the study bound")
            refs[task["reference"]] = ref, matches
        ref, matches = refs[task["reference"]]
        mapping = json.loads(z.read(task["atom_map"]))
        ranks = {}
        for rank, lines in models(text):
            xyz = coordinates(lines, mapping, ref.GetNumAtoms())
            rmsd = fixed_frame_rmsd(ref, xyz, matches, evaluator)
            ranks[rank] = rmsd
        if not ranks or list(ranks) != list(range(1, len(ranks) + 1)):
            raise ValueError(f"Invalid model ranks for {name}")
        stat["rank1"] += ranks[1] <= 2
        stat["best"] += min(ranks.values()) <= 2
        stat["poses"] += len(ranks)
        if panel == "fresh" and not output:
            for r, value in ranks.items():
                if abs(value - float(ledger[name, r]["rmsd_A"])) > 0.001:
                    raise ValueError(f"RMSD differs from the saved score ledger: {name} rank {r}")
            cnn = sorted(ranks, key=lambda r: (-float(ledger[name, r]["gnina_cnnscore"]), r))
            stat["cnn_top1"] += ranks[cnn[0]] <= 2
            stat["cnn_top5"] += min(ranks[r] for r in cnn[:5]) <= 2
            stat["gains"] += ranks[cnn[0]] <= 2 < ranks[1]
            stat["losses"] += ranks[1] <= 2 < ranks[cnn[0]]
    if not counts:
        raise ValueError("No completed task records in the supplied directory")
    for engine, stat in sorted(counts.items()):
        print(panel, engine, dict(stat))
        if not output:
            expected = (72, 27, 55) if panel == "fresh" else (117, 25, 37 if engine == "smina" else 38)
            if tuple(stat[k] for k in ("attempts", "rank1", "best")) != expected:
                raise ValueError(f"Pose recovery differs from study for {engine}")
            if panel == "fresh" and tuple(
                stat[k] for k in ("poses", "cnn_top1", "cnn_top5", "gains", "losses")
            ) != (1120, 36, 48, 12, 3):
                raise ValueError("CNNscore comparison differs from study")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=["heldout", "fresh"])
    parser.add_argument(
        "--runs", type=Path, help="Evaluate the completed tasks from dock.py in this directory"
    )
    args = parser.parse_args()
    with ZipFile(DATA / "docking.zip") as archive:
        evaluate(archive, args.panel, args.runs)
