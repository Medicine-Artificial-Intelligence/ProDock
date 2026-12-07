"""Contact diagnostics in a declared, candidate-independent residue pocket.

These quantities describe contact sets. They do not predict affinity, validate
a pose, or turn reference similarity into a binding score. Extract events over
the full prepared receptor first; apply the pocket only when summarizing them.
Residue identities must already be mapped to the same protein correspondence.
"""

from __future__ import annotations
from collections.abc import Iterable


def _residues(value: Iterable[str], label: str) -> set[str]:
    if value is None or isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must be an iterable of mapped residue IDs")
    result = set(value)
    if any(not isinstance(x, str) or not x.strip() for x in result):
        raise ValueError(f"{label} contains an invalid mapped residue ID")
    return result


def summarize_contact_coverage(reference_contacts, candidate_contacts, pocket, available_residues):
    """Return separate similarity, coverage, extra-contact and missingness data.

    ``pocket`` is frozen using templates only. ``available_residues`` lists
    residues that are present and reliably mapped for this candidate's receptor,
    including residues with no detected contact. ``candidate_contacts=None``
    means profiling was unavailable; an empty iterable is a measured zero.

    The full-pocket coverage denominator never shrinks with candidate contacts
    or missing receptor residues. A point estimate is withheld for incomplete
    pockets, with explicit lower/upper bounds and an assessable-only diagnostic.
    Additional contacts outside the pocket are retained and cannot lower its
    coverage. Jaccard remains a reference-similarity diagnostic: additional
    contacts may lower it even when they are chemically reasonable.
    """
    reference = _residues(reference_contacts, "reference_contacts")
    declared = _residues(pocket, "pocket")
    available = _residues(available_residues, "available_residues")
    if not declared:
        raise ValueError("Declare a nonempty pocket before candidate analysis")
    if not reference <= declared:
        raise ValueError("Reference contacts must be restricted to the declared pocket explicitly")
    assessable = declared & available
    missing = declared - available
    base = {
        "pocket_residues": sorted(declared),
        "available_pocket_residues": sorted(assessable),
        "unavailable_pocket_residues": sorted(missing),
        "pocket_complete": not missing,
        "reference_contacts": sorted(reference),
        "unavailable_reference_contacts": sorted(reference - available),
        "denominator_pocket": len(declared),
        "denominator_assessable_pocket": len(assessable),
        "interpretation": "Contact-set diagnostics; no affinity or pose-quality prediction",
    }
    if candidate_contacts is None:
        return {
            **base,
            "state": "profiling_unavailable",
            "candidate_contacts": None,
            "candidate_contacts_in_pocket": None,
            "candidate_contacts_outside_pocket": None,
            "pocket_coverage": None,
            "pocket_coverage_bounds": None,
            "assessable_pocket_coverage": None,
            "reference_contact_recall": None,
            "assessable_reference_contact_recall": None,
            "assessable_reference_jaccard": None,
        }
    candidate = _residues(candidate_contacts, "candidate_contacts")
    if not candidate <= available:
        raise ValueError("Candidate contact references an unavailable or unmapped residue")
    inside = candidate & declared
    outside = candidate - declared
    ref_available = reference & available
    shared = inside & ref_available
    union = inside | ref_available
    low = len(inside) / len(declared)
    high = (len(inside) + len(missing)) / len(declared)
    return {
        **base,
        "state": "measured",
        "candidate_contacts": sorted(candidate),
        "candidate_contacts_in_pocket": sorted(inside),
        "candidate_contacts_outside_pocket": sorted(outside),
        "shared_reference_contacts": sorted(shared),
        "additional_pocket_contacts": sorted(inside - reference),
        "pocket_coverage": low if not missing else None,
        "pocket_coverage_bounds": [low, high],
        "assessable_pocket_coverage": len(inside) / len(assessable) if assessable else None,
        "reference_contact_recall": len(shared) / len(reference) if reference and reference <= available else None,
        "assessable_reference_contact_recall": len(shared) / len(ref_available) if ref_available else None,
        "assessable_reference_jaccard": len(shared) / len(union) if union else None,
    }
