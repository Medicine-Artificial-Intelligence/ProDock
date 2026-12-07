"""Validate the retained heavy-atom representation before Meeko publication.

This verifies identity, graph and coordinate preservation. It does not establish
absolute stereochemical correctness, biological suitability or docking accuracy.
"""

from pathlib import Path
import json
import math
import numpy as np


def _records(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        key = (line[21], line[22:26].strip(), line[26].strip(), line[17:20].strip(), line[12:16].strip())
        element = line[76:78].strip()
        xyz = tuple(float(line[i : i + 8]) for i in (30, 38, 46))
        if not element or not all(math.isfinite(x) for x in xyz):
            raise ValueError("Invalid input atom")
        rows.append({"key": key, "element": element, "xyz": xyz})
    if len({row["key"] for row in rows}) != len(rows):
        raise ValueError("Duplicate input atom identity")
    return rows


def validate_parameterized_receptor(source, topology_path, parameterized):
    from rdkit import Chem
    from rdkit.Chem import rdMolInterchange

    rows = _records(source)
    topology = json.loads(Path(topology_path).read_text())
    data = json.loads(Path(parameterized).read_text())
    if len(topology["atoms"]) != len(rows):
        raise ValueError("Topology/input atom count mismatch")
    for atom, row in zip(topology["atoms"], rows):
        key = list(atom["key"])
        key[2] = key[2].strip()
        if tuple(key) != row["key"] or atom["element"] != row["element"]:
            raise ValueError("Topology/input identity mismatch")
    for pair in topology["bonds"]:
        if len(pair) != 2 or any(type(i) is not int or i < 0 or i >= len(rows) for i in pair) or pair[0] == pair[1]:
            raise ValueError("Invalid topology bond")
    expected = {}
    index_key = {}
    for i, row in enumerate(rows):
        c, n, ins, res, name = row["key"]
        key = c + ":" + n + ins
        if row["element"] not in ["H", "D"]:
            expected.setdefault(key, {})[name] = row
        index_key[i] = (key, name)
    heavy_edges = {key: set() for key in expected}
    for a, b in topology["bonds"]:
        ka, na = index_key[a]
        kb, nb = index_key[b]
        if ka == kb and na in expected.get(ka, {}) and nb in expected.get(kb, {}):
            heavy_edges[ka].add(tuple(sorted((na, nb))))
    if set(data["monomers"]) != set(expected):
        raise ValueError("Residue coverage mismatch")
    total = stereocenters = 0
    renamed = []
    pt = Chem.GetPeriodicTable()
    for key, monomer in data["monomers"].items():
        if monomer["rdkit_mol"] is None or monomer["molsetup"] is None:
            raise ValueError("Unparameterized monomer")
        mol = rdMolInterchange.JSONToMols(monomer["rdkit_mol"])[0]
        names = monomer["atom_name"]
        conf = mol.GetConformer()
        if len(names) != mol.GetNumAtoms() or len(set(names)) != len(names):
            raise ValueError("Atom name mapping mismatch")
        raw = rdMolInterchange.JSONToMols(monomer["raw_rdkit_mol"])[0]
        raw_conf = raw.GetConformer()
        raw_names = {}
        for i, a in enumerate(raw.GetAtoms()):
            if a.GetAtomicNum() <= 1:
                continue
            candidates = [
                name
                for name, row in expected[key].items()
                if a.GetAtomicNum() == pt.GetAtomicNumber(row["element"])
                and math.dist(raw_conf.GetAtomPosition(i), row["xyz"]) <= 0.002
            ]
            if len(candidates) != 1:
                raise ValueError("Ambiguous or missing raw atom identity")
            raw_names[i] = candidates[0]
        raw_map = {int(k): int(v) for k, v in monomer["mapidx_to_raw"].items()}
        heavy = {}
        for i, a in enumerate(mol.GetAtoms()):
            if a.GetAtomicNum() <= 1:
                continue
            if i not in raw_map or raw_map[i] not in raw_names:
                raise ValueError("Missing raw heavy atom mapping")
            heavy[i] = raw_names[raw_map[i]]
            if names[i] != heavy[i]:
                renamed.append({"residue": key, "input_name": heavy[i], "template_name": names[i]})
        if len(set(heavy.values())) != len(heavy) or set(heavy.values()) != set(expected[key]):
            raise ValueError("Heavy atom coverage mismatch")
        for i, name in heavy.items():
            row = expected[key][name]
            xyz = np.array(conf.GetAtomPosition(i))
            if mol.GetAtomWithIdx(i).GetAtomicNum() != pt.GetAtomicNumber(row["element"]):
                raise ValueError("Heavy atom element mismatch")
            if not np.isfinite(xyz).all() or np.linalg.norm(xyz - row["xyz"]) > 0.002:
                raise ValueError(f"Heavy atom coordinate mismatch: {key}/{name}")
        edges = {
            tuple(sorted((heavy[b.GetBeginAtomIdx()], heavy[b.GetEndAtomIdx()])))
            for b in mol.GetBonds()
            if b.GetBeginAtomIdx() in heavy and b.GetEndAtomIdx() in heavy
        }
        if edges != heavy_edges[key]:
            raise ValueError("Parameterized heavy graph mismatch")
        setup = {int(a["index"]): a for a in monomer["molsetup"]["atoms"]}
        mapped = {int(k): int(v) for k, v in monomer["molsetup_mapidx"].items()}
        heavy_mapped = {i: j for i, j in mapped.items() if j in heavy}
        if len(heavy_mapped) != len(heavy) or set(heavy_mapped.values()) != set(heavy):
            raise ValueError("Parameterization mapping mismatch")
        for i, j in heavy_mapped.items():
            a = setup[i]
            row = expected[key][heavy[j]]
            if a["atomic_num"] != mol.GetAtomWithIdx(j).GetAtomicNum():
                raise ValueError("Parameterization element mismatch")
            if a["is_ignore"] or a["is_dummy"] or a["is_pseudo_atom"] or not a["atom_type"]:
                raise ValueError("Ignored/untyped heavy atom")
            if not math.isfinite(a["charge"]):
                raise ValueError("Invalid charge")
            if not np.isfinite(a["coord"]).all() or math.dist(a["coord"], row["xyz"]) > 0.002:
                raise ValueError("Parameterization coordinate mismatch")
        for i, j in heavy_mapped.items():
            actual_neighbors = {heavy[heavy_mapped[k]] for k in setup[i]["graph"] if k in heavy_mapped}
            expected_neighbors = {
                heavy[a.GetIdx()] for a in mol.GetAtomWithIdx(j).GetNeighbors() if a.GetIdx() in heavy
            }
            if actual_neighbors != expected_neighbors:
                raise ValueError("Setup adjacency mismatch")
        setup_edges = {
            tuple(sorted((heavy[j], heavy[heavy_mapped[k]])))
            for i, j in heavy_mapped.items()
            for k in setup[i]["graph"]
            if k in heavy_mapped
        }
        if setup_edges != edges:
            raise ValueError("Setup heavy graph mismatch")
        # Compare signed local volumes with a fixed name ordering, not CIP labels
        # whose priority can change with protonation/padding. Checks preservation only.
        for i, name in heavy.items():
            neighbors = sorted(
                heavy[a.GetIdx()] for a in mol.GetAtomWithIdx(i).GetNeighbors() if a.GetIdx() in heavy
            )
            if len(neighbors) < 3:
                continue
            ids = {n: j for j, n in heavy.items()}
            selected = neighbors[:3]
            raw = np.array([expected[key][n]["xyz"] for n in selected]) - expected[key][name]["xyz"]
            converted = np.array([conf.GetAtomPosition(ids[n]) for n in selected]) - np.array(
                conf.GetAtomPosition(i)
            )
            before, after = np.linalg.det(raw), np.linalg.det(converted)
            if abs(before) > 0.1:
                if before * after <= 0:
                    raise ValueError("Handedness changed")
                stereocenters += 1
        total += len(heavy)
    return {
        "status": "passed",
        "heavy_atoms": total,
        "residues": len(expected),
        "nonplanar_local_frames": stereocenters,
        "template_renamings": renamed,
        "scope": (
            "Heavy-atom coverage, coordinates, intra-residue topology, setup mapping/types/finite charges, local"
            " handedness retention; original identities recovered through raw atom maps and template renamings"
            " disclosed. Not absolute stereo or inter-residue padding qualification."
        ),
    }
