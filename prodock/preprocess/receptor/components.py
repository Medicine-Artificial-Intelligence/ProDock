"""Explicit component limits of the protein-only preserved preparation route."""

from collections import Counter
from pathlib import Path


def protein_only_component_policy(input_pdb, required_components=()):
    """Inventory first-model HETATM omissions and reject required cofactors.

    ``required_components`` contains PDB residue names of non-protein components
    the caller requires, e.g. HEM, ZN or HOH. This route does not parameterize or
    retain such components. A nonempty declaration therefore fails before repair;
    this guard never invents parameters or changes component identities.
    """
    if isinstance(required_components, (str, bytes)):
        raise ValueError("required_components must be a sequence of PDB residue names")
    required = list(required_components)
    if any(not isinstance(n, str) or not n.strip() or len(n.strip()) > 3 for n in required):
        raise ValueError("Required components must be nonempty PDB residue names, up to three characters")
    required = sorted(set(n.strip().upper() for n in required))
    counts = Counter()
    present = set()
    for line in Path(input_pdb).read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM  ", "HETATM")):
            present.add(line[17:20].strip().upper())
        if line.startswith("HETATM"):
            counts[(line[21], line[22:27].strip(), line[17:20].strip())] += 1
    if required:
        missing = sorted(set(required) - present)
        if missing:
            raise ValueError("Required non-protein components absent from first model: " + ", ".join(missing))
        raise ValueError(
            "Protein-only preparation cannot preserve/parameterize required non-protein components: "
            + ", ".join(required)
            + ". Use a qualified component-aware preparation route."
        )
    return {
        "recipe": "protein_only",
        "model": "first",
        "required_components": [],
        "heterogen_action": "omitted",
        "cofactor_parameterization_supported": False,
        "omitted_heterogens": [
            {"chain": c, "residue": n, "name": name, "atom_count": count}
            for (c, n, name), count in sorted(counts.items())
        ],
    }
