"""Molecular identity gate for the shared preparation-to-report workflow.

No molecule is repaired or edited in place. Explicit/implicit ordinary H are
compared as equivalent graph representations. Charge, isotope, bond order,
attached H and specified stereochemistry are retained as identity constraints.
The independent audit uses a separate canonical-key implementation.
"""

from collections import Counter
import hashlib
import json
from pathlib import Path


def _explicit_graph(mol):
    import networkx as nx
    from rdkit import Chem

    copy = Chem.Mol(mol)
    Chem.RemoveStereochemistry(copy)
    copy = Chem.AddHs(copy)
    labels = tuple(
        (a.GetAtomicNum(), a.GetFormalCharge(), a.GetIsotope(), a.GetNumRadicalElectrons(), a.GetIsAromatic())
        for a in copy.GetAtoms()
    )
    bonds = tuple(
        sorted(
            (
                min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                str(b.GetBondType()),
                b.GetIsAromatic(),
            )
            for b in copy.GetBonds()
        )
    )
    graph = nx.Graph()
    graph.add_nodes_from((i, {"identity": label}) for i, label in enumerate(labels))
    graph.add_edges_from((i, j, {"identity": (kind, aromatic)}) for i, j, kind, aromatic in bonds)
    signature = labels, bonds
    return graph, signature, Counter(labels)


class ExpectedIdentity:
    """Prepared-state identity; graph verdict cache never caches pose geometry."""

    def __init__(self, molecule):
        from rdkit import Chem

        assert molecule is not None
        self.molecule = Chem.Mol(molecule)
        self.graph, self.signature, self.labels = _explicit_graph(self.molecule)
        self.sha256 = hashlib.sha256(json.dumps(self.signature).encode()).hexdigest()
        self.stereo_query = Chem.AddHs(self.molecule)
        self._structure_verdicts = {}

    def check(self, pose):
        import networkx as nx
        import numpy as np
        from rdkit import Chem

        verdict = {"status": "invalid", "reason": None, "expected_structure_sha256": self.sha256}
        if pose is None:
            verdict["reason"] = "invalid_molecule"
            return verdict
        if pose.GetNumConformers() != 1:
            verdict["reason"] = "missing_geometry"
            return verdict
        conf = pose.GetConformer()
        if not conf.Is3D() or not np.isfinite(conf.GetPositions()).all():
            verdict["reason"] = "invalid_geometry"
            return verdict
        graph, signature, labels = _explicit_graph(pose)
        if signature not in self._structure_verdicts:
            self._structure_verdicts[signature] = (
                labels == self.labels
                and graph.number_of_edges() == self.graph.number_of_edges()
                and nx.is_isomorphic(
                    self.graph,
                    graph,
                    node_match=lambda a, b: a["identity"] == b["identity"],
                    edge_match=lambda a, b: a["identity"] == b["identity"],
                )
            )
        if not self._structure_verdicts[signature]:
            verdict["reason"] = "graph_charge_isotope_or_hydrogen_mismatch"
            verdict["observed_structure_sha256"] = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
            return verdict
        candidate = Chem.Mol(pose)
        Chem.AssignStereochemistryFrom3D(candidate, confId=0, replaceExistingTags=True)
        if not Chem.AddHs(candidate).HasSubstructMatch(self.stereo_query, useChirality=True):
            verdict["reason"] = "specified_stereochemistry_mismatch"
            return verdict
        verdict.update(status="verified", reason=None)
        return verdict


def expected_states(spec, native, ledger):
    """Read the actual native prepared states; never read activity labels."""
    from rdkit import Chem

    native = Path(native)
    result = {}
    arm = spec["arm"]
    if arm == "prodock":
        from prodock.dock.sdf_transport import normalize_sulfoxide_molecule

        for row in ledger:
            if not row["prepared"]:
                continue
            source = row["preparation"].get("out_path")
            assert source, "Prepared parent lacks its prepared-state artifact"
            molecules = list(Chem.SDMolSupplier(str(source), removeHs=False))
            assert len(molecules) == 1 and molecules[0] is not None
            # This is the existing explicit, frozen input transport policy.
            # It never restores chemistry in an engine output.
            expected, _ = normalize_sulfoxide_molecule(molecules[0])
            result[row["parent_id"]] = ExpectedIdentity(expected)
    elif arm == "dockm8":
        prepared = native / "prepared.sdf"
        for molecule in Chem.SDMolSupplier(str(prepared), removeHs=False) if prepared.stat().st_size else []:
            assert molecule is not None
            sid = molecule.GetProp("_Name")
            assert sid not in result
            result[sid] = ExpectedIdentity(molecule)
    elif arm == "easydock":
        for row in ledger:
            for state in row["states"]:
                sid = state["state_id"]
                assert sid not in result
                molecule = Chem.MolFromSmiles(state["state_smiles"]) if state["state_smiles"] else None
                if molecule is not None:
                    result[sid] = ExpectedIdentity(molecule)
    else:
        raise ValueError(f"Unknown native platform: {arm}")
    return result
