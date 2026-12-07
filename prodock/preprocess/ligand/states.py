"""Explicit bounded chemical-state generation; the supplied state is the default.

Dimorphite-DL is optional and must be installed separately. Version 2.1 is the
qualified API target; this adapter does not enumerate tautomers or stereoisomers.
"""

from dataclasses import dataclass
from importlib import metadata
import hashlib
import math
from rdkit import Chem


def identity(text):
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class StateOptions:
    policy: str = "input"
    ph_min: float | None = None
    ph_max: float | None = None
    max_states: int = 4
    precision: float = 1.0

    def __post_init__(self):
        if self.policy not in {"input", "dimorphite"}:
            raise ValueError("state policy must be input or dimorphite")
        if type(self.max_states) is not int or not 1 <= self.max_states <= 4:
            raise ValueError("max_states must be an integer from one to four")
        if self.policy == "dimorphite":
            if (
                self.ph_min is None
                or self.ph_max is None
                or not all(math.isfinite(v) for v in (self.ph_min, self.ph_max))
                or self.ph_min > self.ph_max
            ):
                raise ValueError("Dimorphite requires an explicit finite pH or pH range")
        if not math.isfinite(self.precision) or not 0 <= self.precision <= 10:
            raise ValueError("precision must be finite and between zero and ten")


def lineage_for(
    original_smiles, parent_smiles, state_smiles, *, original_id=None, original_index=None, state_index=0
):
    return {
        "source_id": identity(str(original_id) + "\0" + str(original_index) + "\0" + original_smiles),
        "original_id": str(original_id) if original_id is not None else identity(original_smiles),
        "original_index": original_index,
        "original_smiles": original_smiles,
        "parent_id": identity(parent_smiles),
        "parent_smiles": parent_smiles,
        "state_id": identity(state_smiles),
        "state_smiles": state_smiles,
        "state_index": state_index,
        "conformer_id": "conf0000",
    }


def _protonate(smiles, options):
    """Version-gated adapter with backend fallback telemetry."""
    try:
        installed = metadata.version("dimorphite-dl")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError("Optional state generation requires dimorphite-dl==2.1.*") from exc
    if installed.split(".")[:2] != ["2", "1"]:
        raise RuntimeError("Dimorphite adapter requires version 2.1.*, found " + installed)
    from dimorphite_dl.protonate.run import Protonate

    # One sentinel candidate lets us disclose output truncation, while bounding
    # the backend's own intermediate enumeration independently of molecule size.
    generator = Protonate(
        smiles_input=smiles,
        ph_min=options.ph_min,
        ph_max=options.ph_max,
        precision=options.precision,
        max_variants=options.max_states + 1,
        validate_output=True,
        label_identifiers=False,
        label_states=False,
    )
    values = list(generator)
    stats = generator.get_stats()
    if stats.get("protonation", {}).get("fallback_used", 0):
        raise RuntimeError("Dimorphite reported a fallback; state generation was not accepted")
    return values, {
        "version": installed,
        "statistics": stats,
        "candidate_limit": options.max_states + 1,
        "backend_truncation_status": "not_exposed_by_backend",
    }


def _state_skeleton(molecule):
    """Identity check allowing only hydrogen count and formal-charge changes."""
    result = Chem.RemoveHs(Chem.Mol(molecule))
    # RDKit keeps isotopic H, so isotope-bearing hydrogen identity is retained.
    for atom in result.GetAtoms():
        # Removing a tetrahedral carbon's H can erase its chiral identity in
        # canonical SMILES. Protonation is allowed to change heteroatom H only;
        # carbon H counts and all specified chiral-center H counts are fixed.
        preserve_h = atom.GetAtomicNum() == 6 or atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
        hydrogens = atom.GetTotalNumHs() if preserve_h else 0
        atom.SetFormalCharge(0)
        atom.SetNumExplicitHs(hydrogens)
        atom.SetNoImplicit(True)
    return Chem.MolToSmiles(result, isomericSmiles=True)


def generate_states(parent, original_smiles, *, options=None, original_id=None, original_index=None):
    """Return deterministic molecule/lineage rows and a transformation ledger."""
    options = options or StateOptions()
    parent_smiles = Chem.MolToSmiles(parent, isomericSmiles=True)
    report = {
        "policy": options.policy,
        "backend": None,
        "ph_min": options.ph_min,
        "ph_max": options.ph_max,
        "precision": options.precision,
        "max_states": options.max_states,
        "truncated": False,
        "ranking": "canonical_isomeric_smiles",
        "transformations": [],
    }
    if options.policy == "input":
        states = [(parent_smiles, Chem.Mol(parent))]
    else:
        values, backend = _protonate(parent_smiles, options)
        report["backend"] = {"name": "dimorphite-dl", **backend}
        canonical = {}
        skeleton = _state_skeleton(parent)
        for value in values:
            molecule = Chem.MolFromSmiles(value)
            if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
                raise ValueError("State backend returned an invalid or fragmented state")
            if _state_skeleton(molecule) != skeleton:
                raise ValueError("State backend changed parent connectivity, isotope or specified stereo")
            canonical[Chem.MolToSmiles(molecule, isomericSmiles=True)] = molecule
        if not canonical:
            raise ValueError("State backend returned no valid states")
        ordered = sorted(canonical.items())
        report.update(
            candidate_count=len(values),
            unique_candidate_count=len(ordered),
            truncated=len(ordered) > options.max_states,
            discarded_states=[s for s, _ in ordered[options.max_states :]],
        )
        states = ordered[: options.max_states]
    rows = []
    for index, (smiles, molecule) in enumerate(states):
        lineage = lineage_for(
            original_smiles,
            parent_smiles,
            smiles,
            original_id=original_id,
            original_index=original_index,
            state_index=index,
        )
        report["transformations"].append(
            {
                "from": parent_smiles,
                "to": smiles,
                "formal_charge_before": Chem.GetFormalCharge(parent),
                "formal_charge_after": Chem.GetFormalCharge(molecule),
                "changed": smiles != parent_smiles,
            }
        )
        rows.append({"molecule": molecule, "lineage": lineage})
    return rows, report
