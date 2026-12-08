"""Candidate common preparation eligibility stage; retained-input qualification first.

Declared native standardization/state enumeration is allowed. Invalid stale
stereo annotations are cleaned on comparison copies only. Missing or changed
specified geometry is ineligible, never repaired. No activity labels are read.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def clean_reference(mol):
    from rdkit import Chem

    result = Chem.Mol(mol)
    Chem.AssignStereochemistry(result, cleanIt=True, force=True)
    return result


def declared_states(spec, native, ledger):
    from rdkit import Chem

    rows = {p: s for line in Path(spec["input"]).read_text().splitlines() for s, p in [line.split()]}
    assert len(rows) == spec["n"] and digest(spec["input"]) == spec["input_sha256"]
    assert len(ledger) == len(rows) and {r["parent_id"] for r in ledger} == set(rows)
    result = {}
    if spec["arm"] == "dockm8":
        from scripts.library_preparation.standardization.standardize import standardize_molecule

        for actual in Chem.SDMolSupplier(str(native / "prepared.sdf"), removeHs=False):
            assert actual is not None
            parent = actual.GetProp("_Name")
            assert parent in rows and parent not in result
            expected, error = standardize_molecule(Chem.MolFromSmiles(rows[parent]), remove_salts=True)
            assert (
                expected is not None and error is None
            ), "Cannot reconstruct declared native standardization"
            result[parent] = (parent, actual, expected, "native_ChEMBL_standardized_parent", "3d_prepared")
    elif spec["arm"] == "prodock":
        for row in ledger:
            if not row["prepared"]:
                continue
            parent = row["parent_id"]
            supplier = Chem.SDMolSupplier(row["preparation"]["out_path"], removeHs=False)
            assert len(supplier) == 1 and supplier[0] is not None
            result[parent] = (
                parent,
                supplier[0],
                Chem.MolFromSmiles(rows[parent]),
                "input_before_declared_engine_transport",
                "3d_prepared",
            )
    elif spec["arm"] == "easydock":
        for row in ledger:
            for item in row["states"]:
                state = item["state_id"]
                assert state not in result
                actual = Chem.MolFromSmiles(item["state_smiles"]) if item["state_smiles"] else None
                if actual is not None:
                    result[state] = (
                        row["parent_id"],
                        actual,
                        Chem.MolFromSmiles(rows[row["parent_id"]]),
                        "native_enumerated_state_before_declared_boron_transport",
                        "2d_state",
                    )
    else:
        raise ValueError(spec["arm"])
    return result


def evaluate(actual, expected, scope):
    from rdkit import Chem
    import networkx as nx
    from molecular_gate import ExpectedIdentity, _explicit_graph

    expected = clean_reference(expected)
    if scope == "3d_prepared":
        verdict = ExpectedIdentity(expected).check(actual)
    else:
        # EasyDock's native template is a 2D state. Its returned 3D poses are
        # separately checked against this state; do not claim a 3D input audit.
        a, _, alabels = _explicit_graph(actual)
        b, _, blabels = _explicit_graph(expected)
        graph_ok = (
            alabels == blabels
            and a.number_of_edges() == b.number_of_edges()
            and nx.is_isomorphic(
                a,
                b,
                node_match=lambda x, y: x["identity"] == y["identity"],
                edge_match=lambda x, y: x["identity"] == y["identity"],
            )
        )
        stereo_ok = Chem.AddHs(clean_reference(actual)).HasSubstructMatch(
            Chem.AddHs(expected), useChirality=True
        )
        reason = (
            None
            if graph_ok and stereo_ok
            else (
                "graph_charge_isotope_or_hydrogen_mismatch"
                if not graph_ok
                else "specified_stereochemistry_mismatch"
            )
        )
        verdict = {"status": "verified" if reason is None else "invalid", "reason": reason}
    return verdict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("spec", type=Path)
    p.add_argument("native", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    assert not a.output.exists()
    spec = json.loads(a.spec.read_text())
    ledger = json.loads((a.native / "ledger.json").read_text())
    started = time.time_ns()
    records = {}
    counts = Counter()
    for state, (parent, actual, expected, policy, scope) in declared_states(spec, a.native, ledger).items():
        verdict = evaluate(actual, expected, scope)
        counts[verdict["status"]] += 1
        records[state] = {"parent_id": parent, "scope": scope, "declared_transformation": policy, **verdict}
    from rdkit import rdBase, Chem

    result = {
        "status": "completed",
        "arm": spec["arm"],
        "states": records,
        "counts": dict(counts),
        "start_ns": started,
        "end_ns": time.time_ns(),
        "source_sha256": digest(__file__),
        "molecular_gate_sha256": (
            digest(Path(__file__).parent / "molecular_gate.py")
            if (Path(__file__).parent / "molecular_gate.py").exists()
            else digest(Path(__import__("molecular_gate").__file__))
        ),
        "spec_sha256": digest(a.spec),
        "ledger_sha256": digest(a.native / "ledger.json"),
        "input_sha256": spec["input_sha256"],
        "rdkit_version": rdBase.rdkitVersion,
        "legacy_stereo_perception": Chem.GetUseLegacyStereoPerception(),
        "policy": (
            "Comparison-copy AssignStereochemistry(cleanIt=True,force=True); no native structure edits."
            " Native 3D prepared poses or declared 2D enumerated states must retain specified identity."
            " Unverified geometry remains ineligible; no lower-rank rescue."
        ),
        "labels_read": False,
        "native_outputs_modified": False,
    }
    a.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
