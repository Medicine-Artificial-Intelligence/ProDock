"""Coordinate-preserving receptor preparation with explicit chain connectivity.

This opt-in path preserves observed heavy atoms and relaxes added atoms/H only.
It does not model missing loops, decide biological applicability, or validate
docking accuracy. Standard protein chemistry is required by Amber14 templates.
"""

from __future__ import annotations
from pathlib import Path
import hashlib
import json
import random
import math
import numpy as np


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _atom_key(atom):
    r = atom.residue
    return (r.chain.id, r.id, r.insertionCode, r.name, atom.name)


def _xyz(line):
    return np.array([float(line[k : k + 8]) for k in (30, 38, 46)])


def segment_observed_chain(input_pdb, output_pdb, chain=None, *, chains=None):
    """Preserve explicit TERs and cut absent/long (>2 Å) peptide C-N links.

    Choose a whole-residue alternate by mean occupancy, then lexical ID. Preserve
    author residue IDs in a returned segment-to-author mapping. Never bridge a
    gap by adding unobserved residues. Ambiguous/duplicate atom identities fail.
    """
    if chains is not None:
        if chain is not None or isinstance(chains, (str, bytes)):
            raise ValueError("Use chain or an explicit sequence of chains, not both")
        selected = list(chains)
        if (
            not selected
            or any(not isinstance(c, str) or len(c) != 1 for c in selected)
            or len(set(selected)) != len(selected)
        ):
            raise ValueError("Explicit chains must be unique one-character author IDs")
        import tempfile

        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
        records = []
        mapping = []
        breaks = []
        offset = 0
        with tempfile.TemporaryDirectory(prefix="prodock-chains-") as temporary:
            for i, author in enumerate(selected):
                part = Path(temporary) / f"{i}.pdb"
                info = segment_observed_chain(input_pdb, part, chain=author)
                count = info["segments"]
                if offset + count > len(alphabet):
                    raise ValueError("Too many disconnected segments for PDB chain IDs")
                rename = {alphabet[j]: alphabet[offset + j] for j in range(count)}
                for line in part.read_text().splitlines():
                    if line.startswith("ATOM  "):
                        records.append(line[:21] + rename[line[21]] + line[22:])
                    elif line.startswith("TER"):
                        records.append(line)
                mapping.extend({**r, "segment_chain": rename[r["segment_chain"]]} for r in info["residue_mapping"])
                breaks.extend({**r, "author_chain": author} for r in info["breaks"])
                offset += count
        records.append("END")
        Path(output_pdb).write_text("\n".join(records) + "\n")
        return {
            "author_chain": None,
            "author_chains": selected,
            "segments": offset,
            "breaks": breaks,
            "residue_mapping": mapping,
        }
    lines = []
    for line in Path(input_pdb).read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        lines.append(line)
    chains = sorted({line[21] for line in lines if line.startswith("ATOM  ")})
    if chain is None:
        if len(chains) != 1:
            raise ValueError("Specify one author chain for multi-chain input")
        chain = chains[0]
    if chain not in chains:
        raise ValueError("Requested author chain is absent")
    residues = []
    seen = set()
    after_ter = False
    for line in lines:
        if line.startswith("TER"):
            if residues:
                after_ter = True
            continue
        if not line.startswith("ATOM  ") or line[21] != chain or line[76:78].strip() in {"H", "D"}:
            continue
        k = (line[22:27], line[17:20])
        if not residues or residues[-1]["key"] != k or after_ter:
            if k in seen:
                raise ValueError("Duplicate/noncontiguous author residue identity")
            seen.add(k)
            residues.append({"key": k, "lines": [], "explicit_break": after_ter})
            after_ter = False
        residues[-1]["lines"].append(line)
    if not residues:
        raise ValueError("No observed heavy protein atoms")
    records = []
    mapping = []
    breaks = []
    segment = 0
    previous = None
    for residue in residues:
        rid, resname = residue["key"]
        ls = residue["lines"]
        alts = sorted({line[16] for line in ls if line[16].strip()})
        alt = (
            min(alts, key=lambda a: (-np.mean([float(line[54:60]) for line in ls if line[16] == a]), a))
            if alts
            else None
        )
        chosen = [line for line in ls if not line[16].strip() or line[16] == alt]
        names = [line[12:16].strip() for line in chosen]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate atom in selected alternate")
        coords = {line[12:16].strip(): _xyz(line) for line in chosen}
        if previous is not None:
            distance = (
                float(np.linalg.norm(previous["C"] - coords["N"])) if "C" in previous and "N" in coords else None
            )
            if residue["explicit_break"] or distance is None or distance > 2.0:
                records.append("TER")
                segment += 1
                breaks.append(
                    {
                        "next_author_residue": rid.strip(),
                        "C_N_distance_A": distance,
                        "explicit_TER": residue["explicit_break"],
                    }
                )
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
        if segment >= len(alphabet):
            raise ValueError("Too many disconnected segments for PDB chain IDs")
        segid = alphabet[segment]
        mapping.append(
            {
                "segment_chain": segid,
                "author_chain": chain,
                "author_residue": rid.strip(),
                "residue_name": resname.strip(),
                "selected_alternate": alt,
            }
        )
        records.extend(line[:16] + " " + line[17:21] + segid + line[22:] for line in chosen)
        previous = coords
    records.extend(["TER", "END"])
    Path(output_pdb).write_text("\n".join(records) + "\n")
    return {"author_chain": chain, "segments": segment + 1, "breaks": breaks, "residue_mapping": mapping}


def write_complete_connectivity(topology, positions, output_pdb):
    """Serialize all template bonds, including standard protein bonds, once."""
    from openmm.app import PDBFile

    p = Path(output_pdb)
    with p.open("w") as f:
        PDBFile.writeFile(topology, positions, f, keepIds=True)
    lines = p.read_text().splitlines()
    serials = [int(line[6:11]) for line in lines if line.startswith(("ATOM  ", "HETATM"))]
    if len(serials) != topology.getNumAtoms():
        raise ValueError("Atom serialization count changed")
    adj = {i: [] for i in range(len(serials))}
    for a, b in topology.bonds():
        adj[a.index].append(b.index)
        adj[b.index].append(a.index)
    lines = [line for line in lines if not line.startswith(("CONECT", "END"))]
    for i, neighbors in adj.items():
        neighbors = sorted(neighbors)
        for start in range(0, len(neighbors), 4):
            lines.append(
                "CONECT" + f"{serials[i]:5d}" + "".join(f"{serials[j]:5d}" for j in neighbors[start : start + 4])
            )
    p.write_text("\n".join(lines + ["END"]) + "\n")


def prepare_preserved_receptor(
    input_pdb,
    output_directory,
    *,
    chain=None,
    chains=None,
    pH=7.4,
    max_iterations=10000,
    tolerance=10,
    threads=2,
    seed=42,
    platform="CPU",
    platform_properties=None,
    required_components=(),
    repair_added_geometry=False,
):
    """Create a new preparation directory; never overwrite input or prior runs.

    Returns an artifact/provenance dictionary. Errors propagate; an output file
    alone never indicates chemical or docking qualification. Callers must audit
    topology, geometry, reference applicability and downstream results.
    """
    if type(repair_added_geometry) is not bool:
        raise ValueError("repair_added_geometry must be boolean")
    from .components import protein_only_component_policy

    component_policy = protein_only_component_policy(input_pdb, required_components)
    from openmm.app import PDBFile, ForceField, Simulation, NoCutoff
    from openmm import Platform, VerletIntegrator
    from openmm.unit import angstrom, picosecond, dalton
    from pdbfixer import PDBFixer

    if threads < 1 or max_iterations < 1 or not math.isfinite(pH):
        raise ValueError("Invalid preparation settings")
    if platform not in {"CPU", "CUDA", "OpenCL"}:
        raise ValueError("platform must be CPU, CUDA or OpenCL")
    properties = {str(k): str(v) for k, v in (platform_properties or {}).items()}
    if platform == "CPU":
        properties.setdefault("Threads", str(threads))
    selected_platform = Platform.getPlatformByName(platform)
    unsupported = set(properties) - set(selected_platform.getPropertyNames())
    if unsupported:
        raise ValueError("Unsupported platform properties: " + str(sorted(unsupported)))
    raw = Path(input_pdb)
    digest = _sha(raw)
    d = Path(output_directory)
    d.mkdir(parents=True, exist_ok=False)
    segmentation = segment_observed_chain(raw, d / "segmented.pdb", chain=chain, chains=chains)
    p = PDBFile(str(d / "segmented.pdb"))
    observed = {
        _atom_key(a): np.asarray(p.positions[a.index].value_in_unit(angstrom))
        for a in p.topology.atoms()
        if a.element and a.element.atomic_number > 1
    }
    random.seed(seed)
    np.random.seed(seed)
    fixer = PDBFixer(filename=str(d / "segmented.pdb"), platform=Platform.getPlatformByName("CPU"))
    fixer.findMissingResidues()
    omitted = {str(k): v for k, v in fixer.missingResidues.items()}
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    missing = {str(r): [a.name for a in aa] for r, aa in fixer.missingAtoms.items()}
    fixer.addMissingAtoms(seed=seed)
    added_geometry_report = {"method": "disabled"}
    try:
        fixer.addMissingHydrogens(pH=pH)
    except ValueError as error:
        if repair_added_geometry and "No template found" in str(error):
            from .template_diagnostics import explain_template_failure

            raise explain_template_failure(fixer.topology, "hydrogen_preparation", error) from error
        raise
    atoms = list(fixer.topology.atoms())
    matched = {_atom_key(a): a.index for a in atoms if _atom_key(a) in observed}
    if set(matched) != set(observed):
        raise ValueError("Repair lost observed atom identities")
    initial_xyz = np.asarray(fixer.positions.value_in_unit(angstrom))
    if max(float(np.linalg.norm(initial_xyz[i] - observed[k])) for k, i in matched.items()) > 0.002:
        raise ValueError("Repair moved observed heavy atoms")
    write_complete_connectivity(fixer.topology, fixer.positions, d / "before_relaxation.pdb")
    try:
        system = ForceField("amber14-all.xml").createSystem(
            fixer.topology, nonbondedMethod=NoCutoff, constraints=None, removeCMMotion=False
        )
    except ValueError as error:
        if repair_added_geometry and "No template found" in str(error):
            from .template_diagnostics import explain_template_failure

            raise explain_template_failure(fixer.topology, "forcefield_parameterization", error) from error
        raise
    for i in matched.values():
        system.setParticleMass(i, 0 * dalton)
    integrator = VerletIntegrator(0.001 * picosecond)
    simulation = Simulation(fixer.topology, system, integrator, selected_platform, properties)
    simulation.context.setPositions(fixer.positions)
    before = float(simulation.context.getState(getEnergy=True).getPotentialEnergy()._value)
    simulation.minimizeEnergy(tolerance=tolerance, maxIterations=max_iterations)
    state = simulation.context.getState(getPositions=True, getEnergy=True)
    positions = state.getPositions()
    xyz = np.asarray(positions.value_in_unit(angstrom))
    after = float(state.getPotentialEnergy()._value)
    if repair_added_geometry:
        from .general_geometry import repair_added_atoms

        positions, added_geometry_report = repair_added_atoms(
            fixer.topology,
            system,
            simulation,
            positions,
            set(matched.values()),
            selected_platform,
            properties,
            max_iterations,
            tolerance,
        )
        xyz = np.asarray(positions.value_in_unit(angstrom))
        after = float(simulation.context.getState(getEnergy=True).getPotentialEnergy()._value)
    if not np.isfinite(xyz).all() or not all(math.isfinite(x) for x in [before, after]):
        raise ValueError("Nonfinite preparation output")
    displacement = max(float(np.linalg.norm(xyz[i] - observed[k])) for k, i in matched.items())
    if displacement > 0.002:
        raise ValueError("Minimization moved fixed observed atoms")
    write_complete_connectivity(fixer.topology, positions, d / "receptor.pdb")
    manifest = {
        "atoms": [
            {
                "key": list(_atom_key(a)),
                "element": a.element.symbol if a.element else None,
                "observed_heavy": _atom_key(a) in observed,
            }
            for a in atoms
        ],
        "bonds": [list(sorted((a.index, b.index))) for a, b in fixer.topology.bonds()],
    }
    (d / "topology.json").write_text(json.dumps(manifest, indent=2) + "\n")
    result = {
        "state": "prepared",
        "added_geometry_repair": {"enabled": repair_added_geometry, "report": added_geometry_report},
        "component_policy": component_policy,
        "input_path": str(raw.resolve()),
        "input_sha256": digest,
        "receptor_pdb": str((d / "receptor.pdb").resolve()),
        "receptor_sha256": _sha(d / "receptor.pdb"),
        "topology_path": str((d / "topology.json").resolve()),
        "topology_sha256": _sha(d / "topology.json"),
        "segmentation": segmentation,
        "omitted_missing_residues": omitted,
        "added_atom_names": missing,
        "observed_heavy_atoms": len(observed),
        "max_observed_heavy_displacement_A": displacement,
        "settings": {
            "pH": pH,
            "max_iterations": max_iterations,
            "tolerance": tolerance,
            "threads": threads,
            "seed": seed,
            "forcefield": "amber14-all.xml",
            "observed_heavy_atoms_fixed": True,
            "solvent": "none",
            "platform": platform,
            "platform_properties": properties,
        },
        "energy_before_kJ_mol": before,
        "energy_after_kJ_mol": after,
        "chemical_qualification_issued": False,
    }
    if _sha(raw) != digest:
        raise ValueError("Input was modified")
    (d / "preparation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
