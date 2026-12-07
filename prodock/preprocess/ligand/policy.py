"""Conservative, traceable parent selection shared by public preparation APIs."""

from functools import lru_cache
from rdkit import Chem
from .errors import PreparationError

# Whole-fragment identities only: never match/delete a substructure of a ligand.
# Unknown mixtures and coordination complexes require an explicit user protocol.
_COUNTERIONS_SOLVENTS = (
    "N",
    "[Li+]",
    "[Na+]",
    "[K+]",
    "[Mg+2]",
    "[Ca+2]",
    "[NH4+]",
    "[F-]",
    "[Cl-]",
    "[Br-]",
    "[I-]",
    "Cl",
    "Br",
    "I",
    "O",
    "CO",
    "CCO",
    "CC(C)O",
    "CC(C)=O",
    "CC#N",
    "CN(C)C=O",
    "CS(C)=O",
    "O=C(O)C(F)(F)F",
    "O=C([O-])C(F)(F)F",
    "CC(=O)O",
    "CC(=O)[O-]",
    "O=S(=O)(O)O",
    "O=S(=O)([O-])O",
    "O=S(=O)([O-])[O-]",
    "O=P(O)(O)O",
    "O=P([O-])(O)O",
    "O=P([O-])([O-])O",
    "O=[N+]([O-])[O-]",
    "O=[N+]([O-])O",
    "CS(=O)(=O)O",
    "CS(=O)(=O)[O-]",
    "Cc1ccc(S(=O)(=O)O)cc1",
    "Cc1ccc(S(=O)(=O)[O-])cc1",
    "O=C(O)C(=O)O",
    "O=C([O-])C(=O)O",
    "O=C([O-])C(=O)[O-]",
    "O=C([O-])/C=C\\C(=O)[O-]",
    "O=C(O)/C=C/C(=O)O",
    "O=C(O)/C=C\\C(=O)O",
)


@lru_cache(maxsize=1)
def known_fragments():
    return frozenset(Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=True) for s in _COUNTERIONS_SOLVENTS)


def select_parent(mol, policy="known_salts", *, parent_override=None, override_reason=None):
    """Return one parent plus the exact removed fragments, without neutralization.

    ``strict`` rejects all mixtures. ``known_salts`` requires one unambiguous
    organic parent and only whole-fragment allowlisted salts/solvents. It never
    chooses the largest of two unrelated organic molecules.
    """
    if policy not in {"strict", "known_salts"}:
        raise ValueError("fragment_policy must be strict or known_salts")
    fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    smiles = [Chem.MolToSmiles(f, isomericSmiles=True) for f in fragments]
    info = dict(
        fragment_policy=policy,
        original_canonical_smiles=Chem.MolToSmiles(mol, True),
        removed_fragments=[],
        formal_charge_changed=False,
        parent_override=None,
        parent_canonical_smiles=smiles[0] if len(smiles) == 1 else None,
    )
    if parent_override is not None:
        if not isinstance(override_reason, str) or not override_reason.strip():
            raise ValueError("An explicit parent override requires a nonempty override_reason")
        requested = Chem.MolFromSmiles(parent_override)
        if requested is None or len(Chem.GetMolFrags(requested)) != 1:
            raise ValueError("parent_override must be one valid whole-fragment SMILES")
        identity = Chem.MolToSmiles(requested, isomericSmiles=True)
        matches = [i for i, text in enumerate(smiles) if text == identity]
        if not matches:
            raise ValueError("parent_override must exactly match an original whole fragment")
        chosen = matches[0]
        info.update(
            parent_canonical_smiles=identity,
            parent_override={"smiles": identity, "reason": override_reason.strip()},
            removed_fragments=[
                {"smiles": text, "reason": "explicit_parent_override"}
                for i, text in enumerate(smiles)
                if i != chosen
            ],
        )
        return fragments[chosen], info
    if len(fragments) == 1:
        return Chem.Mol(mol), info
    if policy == "strict":
        raise PreparationError(
            "Multifragment inputs require an explicit separate protocol",
            failure_class="chemical_rejection",
            reason_code="multifragment_disallowed",
            stage="parent_selection",
        )
    organic = [i for i, f in enumerate(fragments) if any(a.GetAtomicNum() == 6 for a in f.GetAtoms())]
    candidates = [i for i in organic if smiles[i] not in known_fragments()]
    if not candidates and len(organic) == 1:
        candidates = organic  # e.g. acetate is the parent of sodium acetate
    identities = {smiles[i] for i in candidates}
    if len(identities) != 1:
        raise PreparationError(
            "Ambiguous mixture: no unique organic parent; no fragments removed",
            failure_class="chemical_rejection",
            reason_code="ambiguous_parent",
            stage="parent_selection",
        )
    chosen = candidates[0]
    removed = []
    for i, text in enumerate(smiles):
        if i == chosen:
            continue
        duplicate = text == smiles[chosen]
        if not duplicate and text not in known_fragments():
            raise PreparationError(
                "Unknown companion fragment; no fragments removed",
                failure_class="chemical_rejection",
                reason_code="unknown_companion_fragment",
                stage="parent_selection",
            )
        removed.append(dict(smiles=text, reason="duplicate_parent" if duplicate else "known_salt_or_solvent"))
    info.update(parent_canonical_smiles=smiles[chosen], removed_fragments=removed)
    return fragments[chosen], info
