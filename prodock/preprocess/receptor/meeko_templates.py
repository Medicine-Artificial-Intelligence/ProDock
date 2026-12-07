"""Explicit Meeko receptor output retaining its parameterized JSON representation."""

from __future__ import annotations
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import tempfile
from prodock.reuse import file_hash, versions
from prodock.dock.gpu_common import run_captured
from prodock.reuse import publish_artifact_directory


def prepare_meeko_receptor(
    input_pdb,
    output_directory,
    *,
    executable="mk_prepare_receptor.py",
    templates=(),
    timeout=600,
    publication_policy="auto",
):
    """Run Meeko without deleting unmatched residues or silently falling back.

    Additional templates are existing JSON files; all content hashes and actual
    output paths are retained. A produced artifact is not a docking-accuracy claim.
    """
    source, destination = Path(input_pdb).resolve(), Path(output_directory).absolute()
    if not source.is_file():
        raise FileNotFoundError(source)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    exe = shutil.which(str(executable))
    if exe is None:
        raise FileNotFoundError(executable)
    template_paths = [Path(p).resolve() for p in templates]
    for p in template_paths:
        if not p.is_file():
            raise FileNotFoundError(p)
        json.loads(p.read_text())
    recipe = {
        "input_sha256": file_hash(source),
        "executable": str(Path(exe).resolve()),
        "executable_sha256": file_hash(exe),
        "templates": {str(p): file_hash(p) for p in template_paths},
        "versions": versions("meeko", "rdkit"),
    }
    # Preserved-repair artifacts carry a hash-bound topology manifest. Enforce
    # the graph gate before publication for every opt-in repaired receptor,
    # including those with observed-only inference warnings.
    context_path = source.parent / "preparation.json"
    repair_context = None
    topology_path = source.parent / "topology.json"
    if context_path.is_file():
        context = json.loads(context_path.read_text())
        repair = context.get("added_geometry_repair", {})
        if repair.get("enabled") or repair.get("report", {}).get("requires_parameterized_graph_validation"):
            if context.get("receptor_sha256") != recipe["input_sha256"]:
                raise ValueError("Preserved preparation does not match receptor content")
            if not topology_path.is_file() or file_hash(topology_path) != context.get("topology_sha256"):
                raise ValueError("Preserved topology is missing or changed")
            repair_context = {
                "preparation_sha256": file_hash(context_path),
                "topology_sha256": file_hash(topology_path),
                "observed_inference_warnings": repair.get("report", {}).get("observed_inference_warnings", []),
            }
            recipe["preserved_repair_context"] = repair_context
            recipe["representation_validator_sha256"] = file_hash(Path(__file__).with_name("representation.py"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".meeko-receptor-", dir=destination.parent) as tmp:
        staged = Path(tmp) / "complete"
        staged.mkdir()
        base = staged / "receptor"
        command = [exe, "--read_pdb", str(source), "-o", str(base), "--write_pdbqt", "--write_json"]
        for p in template_paths:
            command.extend(["--add_templates", str(p)])
        code = run_captured(command, log=staged / "meeko.log", timeout=timeout)
        if code:
            tail = (staged / "meeko.log").read_text(errors="replace")[-6000:]
            raise RuntimeError(f"Meeko exited {code}: {tail}")
        pdbqt = staged / "receptor.pdbqt"
        parameterized = staged / "receptor.json"
        if not pdbqt.is_file() or not parameterized.is_file():
            raise RuntimeError("Meeko did not produce both PDBQT and receptor JSON")
        json.loads(parameterized.read_text())
        atom_count = 0
        # Meeko may add atoms, but must retain every supplied heavy atom, element
        # and location. Require the caller to resolve alternates/waters explicitly.
        atom_types = {
            "A": "C",
            "C": "C",
            "N": "N",
            "NA": "N",
            "NS": "N",
            "OA": "O",
            "OS": "O",
            "O": "O",
            "S": "S",
            "SA": "S",
            "P": "P",
            "F": "F",
            "Cl": "Cl",
            "Br": "Br",
            "I": "I",
            "Mg": "Mg",
            "Mn": "Mn",
            "Zn": "Zn",
            "Ca": "Ca",
            "Fe": "Fe",
            "HD": "H",
            "H": "H",
        }
        supplied = Counter()
        for line in source.read_text().splitlines():
            if line.startswith(("ATOM  ", "HETATM")):
                element = line[76:78].strip().title()
                if not element:
                    raise ValueError("Input PDB requires explicit element columns")
                if element not in {"H", "D"}:
                    xyz = tuple(round(float(line[i : i + 8]), 3) for i in (30, 38, 46))
                    if not all(math.isfinite(x) for x in xyz):
                        raise ValueError("Nonfinite input coordinates")
                    supplied[(element, *xyz)] += 1
        retained = Counter()
        for line in pdbqt.read_text().splitlines():
            if line.startswith(("ATOM  ", "HETATM")):
                atom_count += 1
                if not all(math.isfinite(float(line[i : i + 8])) for i in (30, 38, 46)):
                    raise ValueError("Nonfinite receptor coordinates")
                if not math.isfinite(float(line.split()[-2])):
                    raise ValueError("Nonfinite receptor charge")
                kind = line.split()[-1]
                if kind not in atom_types:
                    raise ValueError(f"Unqualified receptor atom type: {kind}")
                if atom_types[kind] != "H":
                    retained[(atom_types[kind], *(round(float(line[i : i + 8]), 3) for i in (30, 38, 46)))] += 1
        if not atom_count or not supplied:
            raise ValueError("Empty Meeko receptor/input")
        missing = supplied - retained
        if missing:
            raise ValueError(
                f"Meeko lost/changed {sum(missing.values())} supplied heavy atoms; resolve unsupported residues or"
                " alternates explicitly"
            )
        if (
            file_hash(source) != recipe["input_sha256"]
            or any(file_hash(p) != recipe["templates"][str(p)] for p in template_paths)
            or file_hash(exe) != recipe["executable_sha256"]
        ):
            raise ValueError("Input/template/executable changed during Meeko preparation")
        representation_validation = None
        if repair_context is not None:
            from .representation import validate_parameterized_receptor

            representation_validation = validate_parameterized_receptor(source, topology_path, parameterized)
            if (
                file_hash(source) != recipe["input_sha256"]
                or file_hash(context_path) != repair_context["preparation_sha256"]
                or file_hash(topology_path) != repair_context["topology_sha256"]
            ):
                raise ValueError("Preserved preparation/topology changed during conversion")
            representation_validation["observed_inference_warnings"] = repair_context[
                "observed_inference_warnings"
            ]
        result = {
            "state": "prepared",
            "input_path": str(source),
            "recipe": recipe,
            "command": command,
            "paths": {name: str(destination / name) for name in ["receptor.pdbqt", "receptor.json", "meeko.log"]},
            "hashes": {p.name: file_hash(p) for p in [pdbqt, parameterized]},
            "atoms": atom_count,
            "supplied_heavy_atoms_preserved": sum(supplied.values()),
            "chemical_qualification_issued": False,
        }
        if representation_validation is not None:
            result["representation_validation"] = representation_validation
        (staged / "preparation.json").write_text(json.dumps(result, indent=2) + "\n")
        result["publication"] = publish_artifact_directory(staged, destination, policy=publication_policy)
    return result
