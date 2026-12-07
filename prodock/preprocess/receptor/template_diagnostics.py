"""Explain fixed-heavy receptor template failures without altering chemistry."""


class ReceptorTemplateError(ValueError):
    """Original template failure with explicit, serializable structural context."""

    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def template_failure_context(topology, template_names, stage, original_error):
    """Report template-name gaps and isolated fragments; do not assert a rescue.

    HIS is selected as HID/HIE/HIP by hydrogen preparation. A missing name is
    diagnostic evidence, not proof that no custom template could support it.
    """
    supported = set(template_names) | {"HIS"}
    missing = []
    singletons = []
    for chain in topology.chains():
        residues = list(chain.residues())
        for residue in residues:
            record = {
                "chain": chain.id,
                "residue_id": residue.id,
                "insertion_code": residue.insertionCode.strip(),
                "residue_name": residue.name,
                "atom_names": [a.name for a in residue.atoms()],
            }
            if residue.name not in supported:
                missing.append(record)
            if len(residues) == 1 and {"N", "CA", "C", "O"} <= set(record["atom_names"]):
                singletons.append(record)
    return {
        "stage": stage,
        "original_error": str(original_error),
        "residue_names_absent_from_forcefield": missing,
        "isolated_single_residue_segments": singletons,
        "chemistry_changed": False,
        "scope": (
            "Template-name coverage and fragment context; no automatic residue conversion, removal or"
            " parameterization."
        ),
    }


def explain_template_failure(topology, stage, error):
    from openmm.app import ForceField

    # Read-only inspection of the pinned Amber14 template registry. Failure to
    # obtain diagnostics must never hide the original preparation exception.
    try:
        forcefield = ForceField("amber14-all.xml")
        report = template_failure_context(topology, forcefield._templates, stage, error)
    except Exception as diagnostic_error:
        report = {
            "stage": stage,
            "original_error": str(error),
            "diagnostic_error": repr(diagnostic_error),
            "chemistry_changed": False,
        }
    details = []
    missing = report.get("residue_names_absent_from_forcefield", [])
    if missing:
        details.append(
            "residue names absent from Amber14 templates: "
            + ", ".join(sorted({r["residue_name"] for r in missing}))
        )
    if report.get("isolated_single_residue_segments"):
        details.append("isolated single-residue peptide segment(s) require compatible terminal parameterization")
    suffix = "; ".join(details) or "inspect the retained residue/topology context"
    return ReceptorTemplateError(f"{error} [ProDock context: {suffix}]", report)
