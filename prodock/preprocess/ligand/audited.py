"""Explicit single-state ligand preparation with graph, parameter and atom provenance.

Recovery steps are explicit in provenance; strict reproduction remains available.
This does not enumerate protonation/tautomer/stereo states or certify bioactivity.
"""

from pathlib import Path
import json
import hashlib
import math
import tempfile
import time
from dataclasses import dataclass
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

try:
    from meeko import MoleculePreparation, PDBQTWriterLegacy
except ImportError:  # SDF-only preparation does not need the PDBQT dependency.
    MoleculePreparation = PDBQTWriterLegacy = None
from .policy import select_parent
from . import errors
from .errors import PreparationError

preparation_failure = errors.preparation_failure


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_stereo(reference, coordinates):
    """Check specified input stereochemistry against coordinates, without fitting."""
    test = Chem.Mol(reference)
    test.RemoveAllConformers()
    conf = Chem.Conformer(test.GetNumAtoms())
    for i, xyz in enumerate(coordinates):
        conf.SetAtomPosition(i, xyz)
    test.AddConformer(conf)
    Chem.AssignStereochemistryFrom3D(test, replaceExistingTags=True)
    Chem.AssignStereochemistry(test, cleanIt=True, force=True)
    for atom in reference.GetAtoms():
        if atom.HasProp("_CIPCode") and atom.GetProp("_CIPCode") in {"R", "S"}:
            other = test.GetAtomWithIdx(atom.GetIdx())
            if not other.HasProp("_CIPCode") or other.GetProp("_CIPCode") != atom.GetProp("_CIPCode"):
                raise PreparationError(
                    "Specified tetrahedral stereo differs from generated geometry",
                    reason_code="specified_tetrahedral_mismatch",
                    stage="stereo_validation",
                )
    for bond in reference.GetBonds():
        if bond.GetStereo() in {Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ}:
            if test.GetBondWithIdx(bond.GetIdx()).GetStereo() != bond.GetStereo():
                raise PreparationError(
                    "Specified E/Z stereo differs from generated geometry",
                    reason_code="specified_double_bond_mismatch",
                    stage="stereo_validation",
                )


def mapped_coordinates(lines, mapping, n_atoms):
    """Recover complete heavy coordinates from frozen serials; reject mutations."""
    serials = {int(k): int(v) for k, v in mapping["serial_to_heavy_index"].items()}
    types = {int(k): v for k, v in mapping["serial_to_atom_type"].items()}
    if set(serials.values()) != set(range(n_atoms)) or len(serials) != n_atoms:
        raise ValueError("Incomplete/nonunique frozen heavy-atom map")
    coords = np.zeros((n_atoms, 3))
    seen = set()
    for line in lines:
        if not line.startswith(("ATOM", "HETATM")):
            continue
        serial = int(line[6:11])
        kind = line.split()[-1]
        if serial in seen:
            raise ValueError("Duplicate output atom serial")
        if serial not in types or types[serial] != kind:
            raise ValueError("Output atom identity/type changed")
        seen.add(serial)
        if serial in serials:
            coords[serials[serial]] = [float(line[i : i + 8]) for i in (30, 38, 46)]
    if seen != set(types) or not np.isfinite(coords).all():
        raise ValueError("Missing/extra/nonfinite output atoms")
    return coords


@dataclass
class PreparedLigand:
    """Internal chemistry result; public manifests remain JSON-compatible."""

    molecule: object
    reference: object
    pdbqt: str | None
    atom_map: dict | None
    metadata: dict


def engine_readiness(reference, engine="vina", *, output_format="pdbqt"):
    """Conservative elemental gate, independent of successful file generation.

    The gate is necessary but not sufficient: it does not certify a receptor,
    engine build, scoring function or a successful docking invocation.
    """
    return engine_readiness_for_elements(
        {a.GetSymbol() for a in reference.GetAtoms()}, engine, output_format=output_format
    )


def engine_readiness_for_elements(elements, engine="vina", *, output_format="pdbqt"):
    """Assess stored elemental diagnostics without reparsing a molecule."""
    engine = str(engine).lower() if engine is not None else None
    # Registered GNINA presets change model selection, not the executable's
    # elemental/PDBQT gate. Keep the requested identifier in the receipt.
    family = "gnina" if engine in {"gnina-1.3.3", "gnina-1.3.3-fast", "gnina-1.3.3-default1.0"} else engine
    common = {"H", "C", "N", "O", "F", "Mg", "P", "S", "Cl", "Ca", "Mn", "Fe", "Zn", "Br", "I"}
    if output_format == "sdf":
        receipt = {
            "engine": engine,
            "format": "sdf",
            "scope": "sdf_format_and_element_gate",
            "unsupported_elements": [],
        }
        if family in {"vina", "unidock", "vina-gpu", "vinagpu", "qvina", "qvina-w"}:
            return {**receipt, "status": "unsupported", "ready": False, "reason": "input_format_unsupported"}
        if family is None:
            return {**receipt, "status": "unassessed", "ready": None}
        if family not in {"gnina", "smina"}:
            return {
                **receipt,
                "status": "unverified_backend",
                "ready": None,
                "reason": "input_format_capability_unverified",
            }
        if not elements:
            return {
                **receipt,
                "status": "unverified_backend",
                "ready": None,
                "reason": "sdf_element_evidence_missing",
            }
        unverified = sorted(set(elements) - common)
        if unverified:
            return {
                **receipt,
                "status": "unverified_backend",
                "ready": None,
                "reason": "element_capability_evidence_required",
                "unverified_elements": unverified,
            }
        return {**receipt, "status": "ready", "ready": True}
    supported = {"vina": common, "smina": common, "gnina": common, "unidock": common}
    if family not in supported or not elements:
        return {
            "engine": engine,
            "status": "unassessed",
            "ready": None,
            "scope": "elemental_and_pdbqt_gate",
            "unsupported_elements": [],
        }
    unsupported = sorted(set(elements) - supported[family])
    return {
        "engine": engine,
        "status": "unsupported" if unsupported else "ready",
        "ready": not unsupported,
        "scope": "elemental_and_pdbqt_gate",
        "unsupported_elements": unsupported,
    }


def _embedding_failures(params):
    if not hasattr(params, "GetFailureCounts"):
        return {"available": False}
    counts = list(params.GetFailureCounts())
    enum = getattr(AllChem, "EmbedFailureCauses", None)
    names = {int(value): name for name, value in getattr(enum, "names", {}).items()}
    return {"available": True, "counts": {names.get(i, str(i)): int(n) for i, n in enumerate(counts)}}


def _embed_attempt(reference, seed, attempt):
    mol = Chem.AddHs(reference)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed + attempt
    params.useRandomCoords = attempt > 0
    params.numThreads = 1
    if hasattr(params, "trackFailures"):
        params.trackFailures = True
    started = time.perf_counter()
    code = AllChem.EmbedMolecule(mol, params)
    return mol, params, code, time.perf_counter() - started


def _embedding_candidates(reference, seed, limit, workers):
    # Keep the normal first attempt serial. Only the fallback attempts overlap;
    # consume them in original seed order, never completion order.
    yield (0, *_embed_attempt(reference, seed, 0))
    from .capacity import embedding_capacity

    with embedding_capacity(workers) as active_workers:
        if active_workers == 1:
            for attempt in range(1, limit):
                yield (attempt, *_embed_attempt(reference, seed, attempt))
        elif limit > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=active_workers) as pool:
                futures = [pool.submit(_embed_attempt, Chem.Mol(reference), seed, i) for i in range(1, limit)]
                for attempt, future in enumerate(futures, 1):
                    yield (attempt, *future.result())


def prepare_ligand_result(
    smiles,
    *,
    name,
    seed=42,
    max_iterations=500,
    profile="robust",
    fragment_policy=None,
    parent_override=None,
    override_reason=None,
    engine="vina",
    parent_mol=None,
    fragment_info=None,
    lineage=None,
    embedding_workers=1,
    output_format="pdbqt",
):
    """Prepare one validated state in memory, optionally omitting PDBQT generation."""
    if output_format not in {"sdf", "pdbqt"}:
        raise ValueError("Audited ligand output format must be sdf or pdbqt")
    if profile not in {"robust", "strict"}:
        raise ValueError("profile must be robust or strict")
    if type(embedding_workers) is not int or embedding_workers not in (1, 2):
        raise ValueError("embedding_workers must be 1 or 2")
    if (
        type(seed) is not int
        or not 0 <= seed <= 2147483644
        or type(max_iterations) is not int
        or max_iterations <= 0
    ):
        raise ValueError("Nonnegative bounded integer seed and positive iteration cap required")
    if parent_mol is None:
        reference = Chem.MolFromSmiles(smiles)
        if reference is None or not reference.GetNumAtoms():
            raise PreparationError(
                "Invalid/empty SMILES",
                failure_class="chemical_rejection",
                reason_code="invalid_input_graph",
                stage="input_parsing",
            )
        reference = Chem.RemoveHs(reference)
        reference, fragment_info = select_parent(
            reference,
            fragment_policy or ("strict" if profile == "strict" else "known_salts"),
            parent_override=parent_override,
            override_reason=override_reason,
        )
    else:
        if fragment_info is None:
            raise ValueError("Preselected parent requires fragment provenance")
        reference = Chem.RemoveHs(Chem.Mol(parent_mol))
    readiness = engine_readiness(reference, engine, output_format=output_format)
    diagnostics = {"engine_readiness": readiness, "embedding_attempts": []}
    Chem.AssignStereochemistry(reference, cleanIt=True, force=True)
    canonical = Chem.MolToSmiles(reference, isomericSmiles=True)
    if lineage is None:
        from .states import lineage_for

        lineage = lineage_for(smiles, canonical, canonical)
    unknown = [
        {"type": str(s.type), "centered_on": int(s.centeredOn)}
        for s in Chem.FindPotentialStereo(reference)
        if str(s.specified) == "Unspecified"
    ]
    attempts = diagnostics["embedding_attempts"]
    limit = 1 if profile == "strict" else 3
    from contextlib import closing

    with closing(_embedding_candidates(reference, seed, limit, embedding_workers)) as candidates:
        for attempt, mol, params, code, elapsed in candidates:
            details = dict(seed=seed + attempt, use_random_coordinates=attempt > 0)
            details["embedding_wall_seconds"] = elapsed
            details["embedding_return_code"] = code
            details["failure_causes"] = _embedding_failures(params)
            attempts.append(details)
            if code != 0:
                if attempt + 1 < limit:
                    continue
                raise PreparationError(
                    "ETKDGv3 embedding failed after bounded deterministic attempts",
                    diagnostics=diagnostics,
                    failure_class="chemical_rejection",
                    reason_code="bounded_embedding_exhausted",
                    stage="embedding",
                )
            # MMFF may alter aromatic flags. Keep the input graph and transfer only
            # coordinates back after minimization; do not pass that mutated graph to Meeko.
            chemistry = Chem.Mol(mol)
            started = time.perf_counter()
            mmff_covered = bool(AllChem.MMFFHasAllMoleculeParams(mol))
            uff_covered = None if mmff_covered else bool(AllChem.UFFHasAllMoleculeParams(mol))
            details["parameter_check_wall_seconds"] = time.perf_counter() - started
            diagnostics["parameter_coverage"] = {
                "MMFF94": mmff_covered,
                "UFF": uff_covered,
                "elements": sorted({a.GetSymbol() for a in mol.GetAtoms()}),
            }
            started = time.perf_counter()
            if mmff_covered:
                force_field = "MMFF94"
                status = AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94", maxIters=max_iterations)
                props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
                ff = AllChem.MMFFGetMoleculeForceField(mol, props)
            elif profile == "robust" and uff_covered:
                force_field = "UFF"
                status = AllChem.UFFOptimizeMolecule(mol, maxIters=max_iterations)
                ff = AllChem.UFFGetMoleculeForceField(mol)
            else:
                raise PreparationError(
                    "Incomplete MMFF94 parameter coverage"
                    + (
                        " and no fully parameterized UFF alternative"
                        if profile == "robust"
                        else "; strict profile"
                    ),
                    diagnostics=diagnostics,
                    failure_class="chemical_rejection",
                    reason_code="forcefield_parameters_unavailable",
                    stage="parameterization",
                )
            if status not in (0, 1) or ff is None:
                raise PreparationError(
                    "Force-field setup/minimization failed",
                    diagnostics=diagnostics,
                    reason_code="forcefield_optimization_invalid",
                    stage="optimization",
                )
            energy = float(ff.CalcEnergy())
            details["optimization_wall_seconds"] = time.perf_counter() - started
            if not math.isfinite(energy):
                raise PreparationError(
                    "Nonfinite force-field energy",
                    diagnostics=diagnostics,
                    reason_code="nonfinite_forcefield_energy",
                    stage="optimization",
                )
            diagnostics["optimizer"] = {
                "force_field": force_field,
                "return_code": int(status),
                "converged": status == 0,
                "energy_kcal_mol": energy,
            }
            xyz = mol.GetConformer().GetPositions()[: reference.GetNumAtoms()]
            if not np.isfinite(xyz).all():
                raise PreparationError(
                    "Nonfinite generated geometry",
                    diagnostics=diagnostics,
                    reason_code="nonfinite_generated_geometry",
                    stage="optimization",
                )
            try:
                validate_stereo(reference, xyz)
            except ValueError as exc:
                details["stereo_error"] = str(exc)
                if attempt + 1 < limit:
                    continue
                raise
            chemistry.RemoveAllConformers()
            chemistry.AddConformer(Chem.Conformer(mol.GetConformer()))
            mol = chemistry
            break
    # RDKit retains isotopic H in RemoveHs. Preserve these atoms in the PDBQT
    # instead of treating them as missing heavy atoms after Meeko H merging.
    isotopic_hydrogens = any(a.GetAtomicNum() == 1 and a.GetIsotope() for a in reference.GetAtoms())
    if output_format == "pdbqt":
        text, mapdata = _serialize_pdbqt(mol, reference, xyz, isotopic_hydrogens, diagnostics)
    else:
        text = mapdata = None
        diagnostics["charges"] = {"model": "formal_graph_charge", "formal_charge": Chem.GetFormalCharge(reference)}
    mol.SetProp("_Name", name)
    heavy = Chem.Mol(reference)
    heavy.RemoveAllConformers()
    conf = Chem.Conformer(heavy.GetNumAtoms())
    for i, pos in enumerate(xyz):
        conf.SetAtomPosition(i, pos)
    heavy.AddConformer(conf)
    heavy.SetProp("_Name", name)
    result = {
        "name": name,
        "input_smiles": smiles,
        "canonical_input_smiles": canonical,
        "preparation_state": "prepared",
        "seed": seed,
        "embedding": "ETKDGv3",
        "force_field": force_field,
        "profile": profile,
        "embedding_attempts": attempts,
        "fragment_selection": fragment_info,
        "isotopic_hydrogens_preserved": isotopic_hydrogens,
        "max_iterations": max_iterations,
        "minimizer_return_code": status,
        "minimizer_converged": status == 0,
        "energy_kcal_mol": energy,
        "unassigned_input_stereo": unknown,
        "tautomer_or_protomer_enumeration": lineage.get("state_generation", {}).get("policy", "input") != "input",
        "rdkit_version": rdBase.rdkitVersion,
        "heavy_atoms": reference.GetNumHeavyAtoms(),
        "reference_atom_count": reference.GetNumAtoms(),
        "engine_readiness": readiness,
        "diagnostics": diagnostics,
        "lineage": lineage or {},
    }
    if output_format == "sdf":
        result["output_format"] = "sdf"
    return PreparedLigand(mol, heavy, text, mapdata, result)


def _serialize_pdbqt(mol, reference, xyz, isotopic_hydrogens, diagnostics):
    if MoleculePreparation is None or PDBQTWriterLegacy is None:
        raise PreparationError(
            "Meeko is required for PDBQT output",
            diagnostics=diagnostics,
            reason_code="meeko_dependency_unavailable",
            stage="meeko_preparation",
        )
    options = {"merge_these_atom_types": ()} if isotopic_hydrogens else {}
    stage_wall = diagnostics["stage_wall_seconds"] = {}
    started = time.perf_counter()
    try:
        setups = MoleculePreparation(**options).prepare(mol)
    except Exception as exc:
        raise PreparationError(
            "Meeko preparation failed: " + str(exc),
            diagnostics=diagnostics,
            reason_code="meeko_preparation_exception",
            stage="meeko_preparation",
        ) from exc
    finally:
        stage_wall["meeko_preparation"] = time.perf_counter() - started
    if len(setups) != 1:
        raise PreparationError(
            "Unexpected Meeko preparation multiplicity",
            diagnostics=diagnostics,
            reason_code="meeko_setup_multiplicity",
            stage="meeko_preparation",
        )
    started = time.perf_counter()
    text, ok, error = PDBQTWriterLegacy.write_string(setups[0], add_index_map=True)
    stage_wall["pdbqt_serialization"] = time.perf_counter() - started
    if not ok:
        raise PreparationError(
            "Meeko PDBQT generation failed: " + str(error),
            diagnostics=diagnostics,
            reason_code="meeko_writer_failure",
            stage="serialization",
        )
    mapping = {}
    for line in text.splitlines():
        if line.startswith("REMARK INDEX MAP"):
            values = list(map(int, line.split()[3:]))
            if len(values) % 2:
                raise ValueError("Malformed Meeko index map")
            for idx, serial in zip(values[::2], values[1::2]):
                if idx - 1 < reference.GetNumAtoms():
                    if str(serial) in mapping:
                        raise ValueError("Duplicate index-map serial")
                    mapping[str(serial)] = idx - 1
    mapdata = {
        "serial_to_heavy_index": mapping,
        "serial_to_atom_type": {
            str(int(line[6:11])): line.split()[-1] for line in text.splitlines() if line.startswith(("ATOM", "HETATM"))
        },
    }
    recovered = mapped_coordinates(text.splitlines(), mapdata, reference.GetNumAtoms())
    if np.max(np.abs(recovered - xyz)) > 0.001:
        raise ValueError("PDBQT coordinate/index-map mismatch")
    validate_stereo(reference, recovered)
    # Reject element/type corruption, including historical B -> C substitutions.
    type_elements = {
        "A": "C",
        "NA": "N",
        "NS": "N",
        "OA": "O",
        "OS": "O",
        "SA": "S",
        "HD": "H",
        "HS": "H",
        "CG0": "C",
        "CG1": "C",
        "CG2": "C",
        "CG3": "C",
    }
    # Meeko uses CG0..CG3 for real carbon atoms at opened macrocycle bonds.
    # G0..G3 are pseudo-atoms and must never be accepted as mapped real atoms.
    macrocycle_types = sorted(
        {
            mapdata["serial_to_atom_type"][serial]
            for serial in mapping
            if mapdata["serial_to_atom_type"][serial] in {"CG0", "CG1", "CG2", "CG3"}
        }
    )
    if macrocycle_types:
        diagnostics["macrocycle_atom_types"] = macrocycle_types
        diagnostics["required_engine_features"] = ["flexible_macrocycles"]
    for serial, index in mapping.items():
        actual = mapdata["serial_to_atom_type"][serial]
        expected = reference.GetAtomWithIdx(index).GetSymbol()
        if type_elements.get(actual, actual).upper() != expected.upper():
            diagnostics["atom_type_error"] = {
                "serial": serial,
                "reference_element": expected,
                "pdbqt_type": actual,
            }
            raise PreparationError(
                "Meeko atom type changes elemental identity: " + expected + " -> " + actual,
                diagnostics=diagnostics,
                reason_code="pdbqt_element_mismatch",
                stage="serialization",
            )
    charges = [float(line[70:76]) for line in text.splitlines() if line.startswith(("ATOM", "HETATM"))]
    if not charges or not all(math.isfinite(value) for value in charges):
        raise PreparationError(
            "Missing/nonfinite PDBQT partial charges",
            diagnostics=diagnostics,
            reason_code="pdbqt_partial_charge_nonfinite",
            stage="serialization",
        )
    charge_sum = sum(charges)
    formal_charge = Chem.GetFormalCharge(reference)
    diagnostics["charges"] = {
        "model": "gasteiger",
        "formal_charge": formal_charge,
        "pdbqt_partial_charge_sum": charge_sum,
        "rounding_tolerance": 0.001 * len(charges),
        "finite": True,
        "count": len(charges),
    }
    if abs(charge_sum - formal_charge) > 0.001 * len(charges) + 1e-6:
        raise PreparationError(
            "PDBQT partial charges do not sum to parent formal charge",
            diagnostics=diagnostics,
            reason_code="pdbqt_partial_charge_sum_mismatch",
            stage="serialization",
        )
    return text, mapdata


def _sdf_graph(molecule):
    atoms = [(atom.GetAtomicNum(), atom.GetIsotope(), atom.GetFormalCharge()) for atom in molecule.GetAtoms()]
    bonds = sorted(
        (
            min(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()),
            max(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()),
            bond.GetBondType(),
        )
        for bond in molecule.GetBonds()
    )
    return atoms, bonds


def _verify_written_sdf(path, expected):
    """Confirm atom order, graph/charge and specified stereo after serialization."""
    supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    observed = supplier[0] if len(supplier) == 1 else None
    if observed is None or observed.GetNumConformers() != 1 or _sdf_graph(observed) != _sdf_graph(expected):
        raise PreparationError(
            "SDF serialization changed the prepared graph",
            reason_code="sdf_graph_roundtrip_mismatch",
            stage="serialization",
        )
    positions = observed.GetConformer().GetPositions()
    if not np.isfinite(positions).all() or not np.allclose(
        positions, expected.GetConformer().GetPositions(), atol=0.0001, rtol=0
    ):
        raise PreparationError(
            "SDF serialization changed the prepared coordinates",
            reason_code="sdf_coordinates_roundtrip_mismatch",
            stage="serialization",
        )
    validate_stereo(expected, positions)


def write_prepared_ligand(prepared, output_dir, *, publication_policy="auto", retained_sdf=None):
    """Publish verified artifacts; report actual directory/file visibility semantics."""
    destination = Path(output_dir)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".preparation-", dir=destination.parent) as temporary:
        d = Path(temporary) / "complete"
        d.mkdir()
        files = ["generated.sdf", "graph_reference.sdf"]
        if retained_sdf is not None:
            if prepared.metadata.get("output_format") != "sdf" or set(retained_sdf) != set(files):
                raise ValueError("Unexpected retained SDF format")
            from prodock.reuse import atomic_copy

            for filename in files:
                atomic_copy(retained_sdf[filename], d / filename)
        else:
            for filename, molecule in zip(files, (prepared.molecule, prepared.reference)):
                with Chem.SDWriter(str(d / filename)) as writer:
                    writer.write(molecule)
        if prepared.metadata.get("output_format") == "sdf":
            if prepared.pdbqt is not None or prepared.atom_map is not None:
                raise ValueError("SDF-only output must not contain PDBQT artifacts")
            _verify_written_sdf(d / "generated.sdf", prepared.molecule)
            _verify_written_sdf(d / "graph_reference.sdf", prepared.reference)
        else:
            (d / "ligand.pdbqt").write_text(prepared.pdbqt)
            mapdata = {
                **prepared.atom_map,
                "graph_reference_sha256": sha(d / "graph_reference.sdf"),
                "input_pdbqt_sha256": sha(d / "ligand.pdbqt"),
            }
            (d / "atom_map.json").write_text(json.dumps(mapdata, indent=2) + "\n")
            files += ["ligand.pdbqt", "atom_map.json"]
        result = {
            **prepared.metadata,
            "paths": {k: str(destination / k) for k in files},
            "hashes": {k: sha(d / k) for k in files},
        }
        (d / "preparation.json").write_text(json.dumps(result, indent=2) + "\n")
        from prodock.reuse import publish_artifact_directory

        result["publication"] = publish_artifact_directory(d, destination, policy=publication_policy)
    return result


def prepare_audited_ligand(
    smiles,
    output_dir,
    *,
    name,
    seed=42,
    max_iterations=500,
    profile="robust",
    fragment_policy=None,
    parent_override=None,
    override_reason=None,
    engine="vina",
    lineage=None,
    publication_policy="auto",
    output_format="pdbqt",
):
    """Compatibility file API, backed by the same in-memory audited preparation."""
    if Path(output_dir).exists() or Path(output_dir).is_symlink():
        raise FileExistsError(output_dir)
    prepared = prepare_ligand_result(
        smiles,
        name=name,
        seed=seed,
        max_iterations=max_iterations,
        profile=profile,
        fragment_policy=fragment_policy,
        parent_override=parent_override,
        override_reason=override_reason,
        engine=engine,
        lineage=lineage,
        output_format=output_format,
    )
    return write_prepared_ligand(prepared, output_dir, publication_policy=publication_policy)


def load_mapped_models(output_pdbqt, graph_reference, atom_map, *, publication=None):
    """Read scored output models using the supplied input graph, never bond guessing.

    Returns every model with a valid flag and specific failures. A malformed
    model container fails the file. Coordinates remain in the receptor frame.
    """
    from prodock.reuse import verify_managed_publication, verify_publication

    if publication is not None:
        completion = publication["manifest"]
        verify_publication(Path(completion["path"]).parent, expected_manifest_sha256=completion["sha256"])
    for folder in {Path(graph_reference).parent, Path(atom_map).parent}:
        verify_managed_publication(folder)
    reference = Chem.SDMolSupplier(str(graph_reference), removeHs=True)[0]
    if reference is None:
        raise ValueError("Invalid graph reference")
    mapping = json.loads(Path(atom_map).read_text())
    if sha(graph_reference) != mapping["graph_reference_sha256"]:
        raise ValueError("Reference graph hash changed")
    blocks = []
    current = None
    for line in Path(output_pdbqt).read_text().splitlines():
        if line.startswith("MODEL"):
            if current is not None:
                raise ValueError("Nested MODEL")
            current = {"rank": int(line.split()[1]), "lines": []}
        elif line.startswith("ENDMDL"):
            if current is None:
                raise ValueError("ENDMDL without MODEL")
            blocks.append(current)
            current = None
        elif current is not None:
            current["lines"].append(line)
    if current is not None or not blocks:
        raise ValueError("Truncated/empty model container")
    if [b["rank"] for b in blocks] != list(range(1, len(blocks) + 1)):
        raise ValueError("Noncontiguous/duplicate ranks")
    results = []
    for block in blocks:
        row = {"rank": block["rank"], "valid": False}
        try:
            xyz = mapped_coordinates(block["lines"], mapping, reference.GetNumAtoms())
            validate_stereo(reference, xyz)
            scoreline = next(
                line for line in block["lines"] if line.startswith(("REMARK VINA RESULT:", "REMARK minimizedAffinity"))
            )
            score = (
                float(scoreline.split(":", 1)[1].split()[0]) if ":" in scoreline else float(scoreline.split()[-1])
            )
            if not math.isfinite(score):
                raise ValueError("Nonfinite docking score")
            pose = Chem.Mol(reference)
            for i, pos in enumerate(xyz):
                pose.GetConformer().SetAtomPosition(i, pos)
            pose.SetIntProp("pose_rank", block["rank"])
            pose.SetDoubleProp("affinity", score)
            row.update(valid=True, mol=pose, score=score)
        except Exception as e:
            row["error"] = repr(e)
        results.append(row)
    return results
