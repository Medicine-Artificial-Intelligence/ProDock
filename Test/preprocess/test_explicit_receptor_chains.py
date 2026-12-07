import pytest
from prodock.preprocess.receptor.preserved import segment_observed_chain


def atom(i, name, resid, x, chain):
    return (
        f"ATOM  {i:5d} {name:^4s} ALA {chain}{resid:4d}    {x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 20.00          "
        f" {name[0]}  "
    )


def source(tmp_path):
    p = tmp_path / "input.pdb"
    p.write_text("\n".join([atom(1, "C", 1, 0, "X"), "TER", atom(2, "N", 1, 1.3, "Y"), "END"]) + "\n")
    return p


def test_explicit_chains_preserve_both_and_separate(tmp_path):
    src = source(tmp_path)
    out = tmp_path / "out.pdb"
    r = segment_observed_chain(src, out, chains=["X", "Y"])
    assert r["segments"] == 2 and r["author_chains"] == ["X", "Y"]
    assert [(x["author_chain"], x["segment_chain"]) for x in r["residue_mapping"]] == [("X", "A"), ("Y", "B")]
    raw = [line for line in src.read_text().splitlines() if line.startswith("ATOM")]
    new = [line for line in out.read_text().splitlines() if line.startswith("ATOM")]
    assert [line[30:54] for line in raw] == [line[30:54] for line in new]
    assert out.read_text().count("TER") == 2


def test_default_still_refuses_ambiguous_chain(tmp_path):
    with pytest.raises(ValueError, match="Specify one author chain"):
        segment_observed_chain(source(tmp_path), tmp_path / "out")


@pytest.mark.parametrize("chains", [[], ["X", "X"], "XY", ["ZZ"], ["Z"]])
def test_bad_selection_never_publishes(tmp_path, chains):
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        segment_observed_chain(source(tmp_path), out, chains=chains)
    assert not out.exists()


def test_single_chain_is_compatible(tmp_path):
    src = source(tmp_path)
    a = tmp_path / "a"
    b = tmp_path / "b"
    segment_observed_chain(src, a, chain="X")
    segment_observed_chain(src, b, chains=["X"])
    assert a.read_bytes() == b.read_bytes()
