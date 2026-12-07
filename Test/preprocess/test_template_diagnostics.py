import json
from openmm.app import Topology, element
from prodock.preprocess.receptor.template_diagnostics import template_failure_context, ReceptorTemplateError


def test_modified_residue_context_and_his_alias():
    t = Topology()
    c = t.addChain("A")
    for name in ["ARG", "CME", "HIS", "CSO"]:
        r = t.addResidue(name, c)
        t.addAtom("CA", element.carbon, r)
    result = template_failure_context(
        t, ["ARG", "HID", "HIE", "HIP"], "hydrogen_preparation", ValueError("Original neighbor failure")
    )
    assert [r["residue_name"] for r in result["residue_names_absent_from_forcefield"]] == ["CME", "CSO"]
    assert result["isolated_single_residue_segments"] == []
    assert result["chemistry_changed"] is False
    assert json.loads(json.dumps(result)) == result
    assert [r.name for r in t.residues()] == ["ARG", "CME", "HIS", "CSO"]


def test_isolated_amino_acid_context():
    t = Topology()
    r = t.addResidue("MET", t.addChain("B"), "1029")
    for name, kind in [
        ("N", element.nitrogen),
        ("CA", element.carbon),
        ("C", element.carbon),
        ("O", element.oxygen),
    ]:
        t.addAtom(name, kind, r)
    result = template_failure_context(t, ["MET"], "hydrogen_preparation", ValueError("Template failure"))
    assert result["residue_names_absent_from_forcefield"] == []
    assert result["isolated_single_residue_segments"][0]["residue_id"] == "1029"
    error = ReceptorTemplateError("Template failure", result)
    assert isinstance(error, ValueError) and error.report == result
