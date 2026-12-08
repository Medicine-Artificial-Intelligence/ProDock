"""Repeat the 50-pair, fixed-frame RMSD comparison in Supporting Section S5."""

import argparse
import json
import math
import subprocess
import shutil
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import openbabel
from openbabel import openbabel as ob
from rdkit import Chem
from rdkit.Chem import rdMolAlign
from pymol import cmd
from chempy.models import Indexed
from chempy import Atom

HERE = Path(__file__).resolve().parent


def load_py(m, xyz, name):
    cmd.delete(name)
    model = Indexed()
    for i, (a, p) in enumerate(zip(m.GetAtoms(), xyz)):
        atom = Atom()
        atom.name = f"A{i:03d}"
        atom.symbol = a.GetSymbol()
        atom.coord = list(map(float, p))
        atom.resn = "LIG"
        atom.resi = "1"
        atom.chain = "A"
        model.add_atom(atom)
    cmd.load_model(model, name, quiet=1)
    actual = cmd.get_model(name)
    assert [a.name for a in actual.atom] == [f"A{i:03d}" for i in range(len(xyz))]
    assert [a.symbol for a in actual.atom] == [a.GetSymbol() for a in m.GetAtoms()]
    return np.array([a.coord for a in actual.atom])


def load_ob(m, xyz):
    conv = ob.OBConversion()
    conv.SetInFormat("mol")
    out = ob.OBMol()
    assert conv.ReadString(out, Chem.MolToMolBlock(m)) and out.NumAtoms() == len(xyz)
    for a, p in zip(ob.OBMolAtomIter(out), xyz):
        a.SetVector(*map(float, p))
    return out


def run(row, tol, output, obrms):
    d = output / "pairs" / row["id"]
    d.mkdir(parents=True, exist_ok=True)
    ref = Chem.SDMolSupplier(row["reference"], removeHs=True)[0]
    probes = [
        m
        for m in Chem.SDMolSupplier(row["poses_sdf"], removeHs=True)
        if m is not None and m.HasProp("rank") and m.GetIntProp("rank") == row["rank"]
    ]
    assert ref is not None and len(probes) == 1
    probe = probes[0]
    n = ref.GetNumAtoms()
    assert n == probe.GetNumAtoms() and ref.GetNumBonds() == probe.GetNumBonds()
    assert all(a.GetAtomicNum() > 1 for m in [ref, probe] for a in m.GetAtoms())
    maps = sorted(set(probe.GetSubstructMatches(ref, uniquify=False, useChirality=True, maxMatches=100001)))
    assert maps and len(maps) <= 100000
    x = ref.GetConformer().GetPositions().copy()
    y = probe.GetConformer().GetPositions().copy()
    assert np.isfinite(x).all() and np.isfinite(y).all()
    for mol, name in [(ref, "reference"), (probe, "probe")]:
        m = Chem.Mol(mol)
        m.SetProp("_Name", name)
        with Chem.SDWriter(str(d / (name + ".sdf"))) as w:
            w.write(m)
    result = {
        "id": row["id"],
        "pdb_id": row["pdb_id"],
        "rank": row["rank"],
        "heavy_atoms": n,
        "maps_ref_to_probe": maps,
        "mapped_values": [],
    }
    native = subprocess.run(
        [str(obrms), str(d / "reference.sdf"), str(d / "probe.sdf")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    result["native_obrms"] = {
        "command": [str(obrms), "reference.sdf", "probe.sdf"],
        "returncode": native.returncode,
        "stdout": native.stdout,
        "stderr": native.stderr,
    }
    lines = [line for line in native.stdout.splitlines() if line.startswith("RMSD")]
    assert native.returncode == 0 and len(lines) == 1, result["native_obrms"]
    value = float(lines[0].split()[-1])
    assert math.isfinite(value)
    result["native_obrms"]["rmsd_A"] = value
    rb = load_ob(ref, x)
    pb = load_ob(probe, y)
    for i, mp in enumerate(maps):
        assert len(mp) == n and len(set(mp)) == n
        rd = float(
            rdMolAlign.CalcRMS(Chem.Mol(probe), Chem.Mol(ref), map=[[(j, k) for k, j in enumerate(mp)]])
        )
        ov = math.sqrt(
            sum(rb.GetAtom(k + 1).GetVector().distSq(pb.GetAtom(j + 1).GetVector()) for k, j in enumerate(mp))
            / n
        )
        cmd.delete("all")
        xx = load_py(ref, x, "ref")
        yy = load_py(ref, y[list(mp)], "probe")
        py = float(cmd.rms_cur("probe", "ref", matchmaker=-1, cycles=0, quiet=1))
        expected = float(np.sqrt(np.mean(np.sum((x - y[list(mp)]) ** 2, axis=1))))
        unchanged = np.array_equal(
            xx, np.array([a.coord for a in cmd.get_model("ref").atom])
        ) and np.array_equal(yy, np.array([a.coord for a in cmd.get_model("probe").atom]))
        assert unchanged
        values = {"rdkit": rd, "openbabel_explicit_map": ov, "pymol": py, "numpy_check": expected}
        result["mapped_values"].append({
            "map_index": i,
            "rmsd_A": values,
            "spread_A": max(values.values()) - min(values.values()),
            "coordinates_unchanged": bool(unchanged),
        })
    result["best_A"] = {
        k: min(v["rmsd_A"][k] for v in result["mapped_values"]) for k in result["mapped_values"][0]["rmsd_A"]
    }
    result["best_A"]["openbabel_native_obrms"] = value
    result["native_three_tool_spread_A"] = max(
        result["best_A"][k] for k in ["rdkit", "openbabel_native_obrms", "pymol"]
    ) - min(result["best_A"][k] for k in ["rdkit", "openbabel_native_obrms", "pymol"])
    result["native_three_tool_agreement"] = result["native_three_tool_spread_A"] <= tol
    result["exact_map_agreement"] = all(v["spread_A"] <= tol for v in result["mapped_values"])
    result["archived_rmsd_A"] = row["archived_rmsd_A"]
    result["archived_delta_A"] = abs(result["best_A"]["rdkit"] - row["archived_rmsd_A"])
    assert np.array_equal(x, ref.GetConformer().GetPositions()) and np.array_equal(
        y, probe.GetConformer().GetPositions()
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--obrms", default=shutil.which("obrms") or str(Path(openbabel.__file__).parent / "bin/obrms")
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    selected = json.loads((HERE / "data/rmsd-pairs.json").read_text())
    results = []
    cmd.set("retain_order", 1)
    with ZipFile(HERE / "data/docking.zip") as z:
        tasks = {r["id"]: r for r in json.loads(z.read("tasks.json"))["fresh"]}
        for r in selected:
            task = tasks[r["id"].rsplit("_rank", 1)[0]]
            row = {
                **r,
                "reference": z.extract(task["reference"], args.out / "inputs"),
                "poses_sdf": z.extract(task["sdf"], args.out / "inputs"),
            }
            results.append(run(row, 1e-4, args.out, args.obrms))
    mapped = sum(r["exact_map_agreement"] for r in results)
    native = sum(r["native_three_tool_agreement"] for r in results)
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    print("pairs", len(results), "shared-map agreement", mapped, "native-mapping agreement", native)
    if mapped != 50 or any(r["archived_delta_A"] >= 1e-8 for r in results):
        raise ValueError("Mapped RMSD differs from the study")


if __name__ == "__main__":
    main()
