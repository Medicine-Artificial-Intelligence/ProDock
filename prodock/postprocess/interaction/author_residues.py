"""Restore author residue identifiers using explicit preparation provenance.

Only identifiers change. Do not infer chain equivalence from numbering or
geometry, and do not silently retain labels missing from the declared map.
"""

import copy


def build_mapping(rows):
    forward = {}
    reverse = {}
    for row in rows:
        prefix = str(row["residue_name"]) + str(row["author_residue"])
        source = prefix + "." + str(row["segment_chain"])
        target = prefix + "." + str(row["author_chain"])
        if source in forward or target in reverse:
            raise ValueError("Residue mapping must be unique and reversible")
        forward[source] = target
        reverse[target] = source
    if not forward:
        raise ValueError("Empty residue provenance")
    return forward, reverse


def map_event(event, mapping):
    label = event["protein_residue"]
    if label not in mapping:
        raise ValueError("Residue absent from preparation provenance: " + label)
    value = copy.deepcopy(event)
    value["protein_residue"] = mapping[label]
    return value


def pdb_atoms(path):
    rows = []
    with open(path) as handle:
        for line in handle:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            number = line[22:26].strip() + line[26:27].strip()
            rows.append(
                {
                    "residue": line[17:20].strip() + number + "." + line[21:22],
                    "name": line[12:16].strip(),
                    "element": line[76:78].strip(),
                    "xyz": tuple(float(line[a:b]) for a, b in [(30, 38), (38, 46), (46, 54)]),
                }
            )
    return rows


def verify_coordinates(prepared, original, mapping, observed_atom_keys=None):
    originals = {}
    for atom in original:
        originals.setdefault((atom["residue"], atom["name"]), []).append(atom["xyz"])
    checked = 0
    seen = set()
    for atom in prepared:
        if atom["element"] in ["H", "D"]:
            continue
        if atom["residue"] not in mapping:
            raise ValueError("Prepared residue missing from provenance")
        key = (atom["residue"], atom["name"])
        if observed_atom_keys is not None and key not in observed_atom_keys:
            continue
        if key in seen:
            raise ValueError("Duplicate observed atom")
        seen.add(key)
        options = originals.get((mapping[atom["residue"]], atom["name"]), [])
        if not any(max(abs(a - b) for a, b in zip(atom["xyz"], xyz)) <= 0.002 for xyz in options):
            raise ValueError("Mapped atom differs from observed author atom")
        checked += 1
    if observed_atom_keys is not None and seen != set(observed_atom_keys):
        raise ValueError("Missing declared observed atom")
    if not checked:
        raise ValueError("No observed atoms verified")
    return checked


def _pose_mapping(pose_id, receptor_by_pose, mappings):
    if pose_id not in receptor_by_pose:
        raise ValueError("Missing receptor identity for pose: " + str(pose_id))
    receptor = receptor_by_pose[pose_id]
    if receptor not in mappings:
        raise ValueError("Missing author namespace for receptor: " + str(receptor))
    mapping = mappings[receptor]
    if not mapping or len(set(mapping.values())) != len(mapping):
        raise ValueError("Author namespace must be nonempty and reversible")
    return mapping


def map_events_by_pose(events_by_pose, receptor_by_pose, mappings):
    """Copy raw interaction_dict records into explicit author namespaces.

    Preserve None, empty lists and missing pose entries exactly. These states
    do not establish measured absence; retain the original errors/profile states.
    Coordinates, atom indices, geometry, event multiplicity and metadata are not
    transformed. Save the mappings and original source records as provenance.
    """
    result = {}
    for pid, events in events_by_pose.items():
        mapping = _pose_mapping(pid, receptor_by_pose, mappings)
        result[pid] = None if events is None else [map_event(e, mapping) for e in events]
    return result


def map_details_by_pose(details_by_pose, receptor_by_pose, mappings):
    """Copy summary_dict(kind='detail') for author-aware database insertion.

    Both grouping keys and entry protein_residue fields are mapped. Do not
    combine mapped raw events with an unmapped detail payload. None remains
    None; original errors and measured/failed state must be retained separately.
    """
    result = {}
    for pid, detail in details_by_pose.items():
        mapping = _pose_mapping(pid, receptor_by_pose, mappings)
        if detail is None:
            result[pid] = None
            continue
        normalized = {}
        for kind, residues in detail.items():
            normalized[kind] = {}
            for residue, entries in residues.items():
                if residue not in mapping:
                    raise ValueError("Detail residue absent from provenance: " + residue)
                target = mapping[residue]
                if target in normalized[kind]:
                    raise ValueError("Detail normalization would merge residue groups")
                copied = []
                for entry in entries:
                    if entry.get("protein_residue") != residue:
                        raise ValueError("Detail group and entry residue disagree")
                    copied.append(map_event(entry, mapping))
                normalized[kind][target] = copied
        result[pid] = normalized
    return result
