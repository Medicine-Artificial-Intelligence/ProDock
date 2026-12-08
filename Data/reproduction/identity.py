"""Check native rank-1 exports from the prepared-input pilot and the two protocol histories."""

from collections import Counter, defaultdict
import io
import json
from pathlib import Path
from zipfile import ZipFile

from rdkit import Chem

DATA = Path(__file__).resolve().parent / "data"


def pilot():
    counts = defaultdict(Counter)
    with ZipFile(DATA / "pilot.zip") as z:
        inputs = {}
        for row in z.read("library.smi").decode().splitlines():
            smiles, compound = row.split()
            inputs[compound] = Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=False)
        for filename in sorted(n for n in z.namelist() if n.endswith(".sdf")):
            platform = filename.split("/")[1]
            seen = set()
            for mol in Chem.ForwardSDMolSupplier(io.BytesIO(z.read(filename)), removeHs=True):
                if mol is None:
                    raise ValueError(f"Unreadable exported molecule in {filename}")
                name = mol.GetProp("_Name")
                if name in seen or name not in inputs:
                    raise ValueError(f"Ambiguous identity {name} in {filename}")
                seen.add(name)
                graph = Chem.MolToSmiles(mol, isomericSmiles=False)
                counts[platform]["correct" if inputs[name] == graph else "wrong"] += 1
            counts[platform]["missing"] += len(set(inputs) - seen)
    for platform, stat in sorted(counts.items()):
        print(platform, dict(stat))
        expected = (3, 183, 6) if platform == "dockm8" else (192, 0, 0)
        if tuple(stat[k] for k in ["correct", "wrong", "missing"]) != expected:
            raise ValueError("Native export counts differ from the pilot")


def histories():
    data = json.loads((DATA / "histories.json").read_text())
    if data["primary"]["protocol_id"] == data["secondary"]["protocol_id"]:
        raise ValueError("Protocols have identical identifiers")
    a, b = [arm["poses"] for arm in [data["primary"], data["secondary"]]]
    shared = a.keys() & b.keys()
    changed = [k for k in shared if a[k] != b[k]]
    print("overlapping pose keys", len(shared), "with different coordinates or affinity", len(changed))
    if (len(shared), len(changed)) != (35, 31):
        raise ValueError("Protocol history comparison differs from study")


if __name__ == "__main__":
    pilot()
    histories()
