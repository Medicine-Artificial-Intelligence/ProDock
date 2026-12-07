import pytest
from prodock.preprocess.receptor.components import protein_only_component_policy
from prodock.preprocess.receptor.preserved import prepare_preserved_receptor


def line(name, chain="A", res=501, record="HETATM"):
    return (
        f"{record:6s}    1  ZN  {name:>3s} {chain}{res:4d}       1.000   2.000   3.000  1.00 20.00          Zn  "
    )


def test_default_declares_omissions_and_first_model(tmp_path):
    p = tmp_path / "input"
    p.write_text(line("ZN") + "\nENDMDL\n" + line("HEM") + "\n")
    result = protein_only_component_policy(p)
    assert result["recipe"] == "protein_only" and result["cofactor_parameterization_supported"] is False
    assert result["omitted_heterogens"] == [{"chain": "A", "residue": "501", "name": "ZN", "atom_count": 1}]


@pytest.mark.parametrize("name", ["ZN", "HEM", "HOH"])
def test_required_component_fails_before_output(tmp_path, name):
    p = tmp_path / "input"
    p.write_text(line(name) + "\n")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="cannot preserve/parameterize"):
        prepare_preserved_receptor(p, out, required_components=[name])
    assert not out.exists()


def test_missing_requirement_is_distinct(tmp_path):
    p = tmp_path / "input"
    p.write_text(line("ZN") + "\n")
    with pytest.raises(ValueError, match="absent"):
        protein_only_component_policy(p, ["HEM"])


@pytest.mark.parametrize("required", ["ZN", [""], ["TOOLONG"], [1]])
def test_bad_declaration_rejected(tmp_path, required):
    p = tmp_path / "input"
    p.write_text("END\n")
    with pytest.raises(ValueError):
        protein_only_component_policy(p, required)
