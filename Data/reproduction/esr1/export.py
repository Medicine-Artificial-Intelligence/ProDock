"""Export and reload the score-ranked, molecularly verified ESR1 shortlist."""

import argparse
import json
from pathlib import Path

from rdkit import Chem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["native", "report", "labels"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows = json.loads((args.report / "parents.json").read_text())
    labels = json.loads(args.labels.read_text())
    eligible = [r for r in rows if r["selected_pose_id"] is not None and r["score"] is not None]
    top = sorted(eligible, key=lambda r: (r["score"], int(r["parent_id"])))[:20]
    destination = args.report / "score-shortlist.sdf"
    ids = [r["selected_pose_id"] for r in top]
    selected = {}
    for mol in Chem.SDMolSupplier(str(args.native / "poses.sdf"), removeHs=False):
        if mol is not None and mol.GetProp("_Name") in ids:
            selected[mol.GetProp("_Name")] = mol
    with Chem.SDWriter(str(destination)) as writer:
        for key in ids:
            writer.write(selected[key])
    if ids:
        reloaded = [m.GetProp("_Name") for m in Chem.SDMolSupplier(str(destination), removeHs=False)]
        if reloaded != ids:
            raise ValueError("Shortlist identities changed on export")
    print(
        json.dumps(
            {
                "parents": len(rows),
                "eligible": len(eligible),
                "exported": len(ids),
                "actives": sum(labels[r["parent_id"]] for r in top),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
