"""Explicit, executable-bound checks for known PDBQT feature incompatibilities.

This guard does not rewrite atom types or change ring flexibility. A successful
check means only that the declared unsupported feature is absent, not that all
chemistry, parameters or engine inputs have been validated.
"""

from pathlib import Path
import hashlib
import re


class UnsupportedPDBQTFeature(ValueError):
    """Input uses a feature prohibited by the declared engine policy."""


def check_macrocycle_encoding(input_pdbqt, executable, policy):
    """Reject CGn/Gn macrocycle-glue encoding for a verified incompatible build.

    ``policy`` must bind its capability evidence to the executable SHA-256 and
    explicitly set ``macrocycle_glue_supported`` to False. Other engines or
    builds require their own capability assessment. No automatic fallback to
    rigid macrocycles or deletion/retyping of dummy atoms is permitted.
    """
    executable = Path(executable)
    path = Path(input_pdbqt)
    digest = hashlib.sha256(executable.read_bytes()).hexdigest()
    if policy.get("macrocycle_glue_supported") is not False:
        raise ValueError("An explicit unsupported-feature policy is required")
    if not policy.get("evidence") or policy.get("executable_sha256") != digest:
        raise ValueError("Capability policy evidence or executable identity mismatch")
    atom_types = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if line.startswith(("ATOM  ", "HETATM")):
            fields = line.split()
            if len(fields) < 2:
                raise ValueError(f"Malformed atom record on line {number}")
            atom_types.append((number, fields[-1]))
    if not atom_types:
        raise ValueError("No atom records in PDBQT input")
    unsupported = [
        {"line": line, "atom_type": typ} for line, typ in atom_types if re.fullmatch(r"(?:CG|G)\d+", typ)
    ]
    if unsupported:
        types = ",".join(sorted({row["atom_type"] for row in unsupported}))
        raise UnsupportedPDBQTFeature(
            f"Macrocycle-glue encoding {types} is incompatible with the declared executable policy; reprepare only"
            " under an explicit protocol, without silently retyping atoms"
        )
    return {
        "checked_feature": "macrocycle_glue_encoding",
        "present": False,
        "executable_sha256": digest,
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "atom_records": len(atom_types),
        "complete_input_validation": False,
    }
