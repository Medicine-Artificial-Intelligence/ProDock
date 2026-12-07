"""Explicit heavy-fixed receptor preparation for interaction profiling.

This is a scientific preparation policy, never an automatic conversion fallback.
It rebuilds hydrogens at the specified pH and may add terminal/missing heavy atoms;
all observed heavy atoms remain fixed and missing loops remain absent.
"""

from pathlib import Path
import hashlib
import json


def prepare_profiling_receptor(
    input_pdb,
    output_directory,
    *,
    chain=None,
    chains=None,
    pH=7.4,
    threads=1,
    seed=42,
    max_iterations=10000,
    repair_added_geometry=True,
):
    from prodock.preprocess.receptor.components import protein_only_component_policy
    from prodock.preprocess.receptor.preserved import prepare_preserved_receptor
    from .io import load_receptor_molecule
    from .author_residues import pdb_atoms

    source = Path(input_pdb).resolve()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    # The existing preparation route inventories omitted heterogens. This wrapper
    # instead rejects them, so selecting this policy never silently removes one.
    inventory = protein_only_component_policy(source)
    if inventory["omitted_heterogens"]:
        raise ValueError(
            "Profiling preparation requires a protein-only input; "
            "non-protein components need a component-aware preparation route"
        )
    lines = source.read_text().splitlines()
    if sum(line.startswith("MODEL ") for line in lines) > 1:
        raise ValueError("Select one model explicitly before profiling preparation")
    if any(line.startswith("ATOM  ") and line[16:17].strip() for line in lines):
        raise ValueError("Select alternate locations explicitly before profiling preparation")
    root = Path(output_directory).resolve()
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    result = prepare_preserved_receptor(
        source,
        root / "preparation",
        chain=chain,
        chains=chains,
        pH=pH,
        threads=threads,
        seed=seed,
        max_iterations=max_iterations,
        repair_added_geometry=repair_added_geometry,
    )
    lookup = {
        (row["segment_chain"], row["author_residue"], row["residue_name"]): row["author_chain"]
        for row in result["segmentation"]["residue_mapping"]
    }
    output = root / "profiling-receptor.pdb"
    restored = []
    for line in Path(result["receptor_pdb"]).read_text().splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            key = (line[21], line[22:27].strip(), line[17:20].strip())
            if key not in lookup:
                raise ValueError(f"Prepared atom lacks author-residue provenance: {key}")
            line = line[:21] + lookup[key] + line[22:]
        restored.append(line)
    output.write_text("\n".join(restored) + "\n")
    before = [a for a in pdb_atoms(source) if a["element"] not in ("H", "D")]
    selected_chains = set(result["segmentation"].get("author_chains") or [result["segmentation"]["author_chain"]])
    before = [a for a in before if a["residue"].rsplit(".", 1)[1] in selected_chains]
    after = pdb_atoms(output)
    by_key = {}
    for index, atom in enumerate(after):
        key = (atom["residue"], atom["name"])
        if key in by_key:
            raise ValueError(f"Duplicate restored atom identity: {key}")
        by_key[key] = (index, atom)
    mapping = []
    for atom in before:
        index, other = by_key[(atom["residue"], atom["name"])]
        if (
            atom["element"] != other["element"]
            or max(abs(a - b) for a, b in zip(atom["xyz"], other["xyz"])) > 0.002
        ):
            raise ValueError("Observed heavy atom identity or coordinate changed")
        mapping.append({"residue": atom["residue"], "atom": atom["name"], "prepared_index": index})
    molecule = load_receptor_molecule(output, guess_bonds=False)
    if molecule.GetNumAtoms() != len(after) or any(a.GetNumRadicalElectrons() for a in molecule.GetAtoms()):
        raise ValueError("Prepared receptor has incomplete atom coverage or radical chemistry")
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError("Input receptor changed during preparation")
    receipt = {
        "schema": "prodock.profiling-receptor.v1",
        "status": "validated",
        "policy": "explicit_heavy_fixed_amber14",
        "input_pdb": str(source),
        "input_sha256": digest,
        "receptor_pdb": str(output),
        "receptor_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "preparation": result,
        "observed_heavy_mapping": mapping,
        "atoms": molecule.GetNumAtoms(),
        "formal_charge": sum(a.GetFormalCharge() for a in molecule.GetAtoms()),
        "hydrogen_policy": "rebuild_at_declared_pH; original hydrogen positions/protonation are not retained",
        "residue_policy": "restore_author_chain_and_residue_ids; preserve_explicit_connectivity",
        "scope": "conversion and observed-heavy-atom integrity; biological applicability requires review",
    }
    (root / "profiling-receptor.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return receipt
