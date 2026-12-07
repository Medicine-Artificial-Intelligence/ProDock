import pytest
from prodock.preprocess.receptor.preserved import segment_observed_chain
from prodock.preprocess.receptor import reuse, preserved


def atom(i, name="CA", residue="1", alt=" ", x=1.0, occupancy=1.0):
    return (
        f"ATOM  {i:5d} {name:^4s}{alt}ALA A{residue:>5s}   {x:8.3f}{0.0:8.3f}{0.0:8.3f}{occupancy:6.2f}{20.0:6.2f}"
        "           C  "
    )


def test_first_model_and_heterogen_policy(tmp_path):
    p = tmp_path / "in"
    out = tmp_path / "out"
    p.write_text(
        "MODEL        1\n"
        + atom(1)
        + "\n"
        + atom(2).replace("ATOM  ", "HETATM", 1)
        + "\nENDMDL\nMODEL        2\n"
        + atom(1, x=9.0)
        + "\nENDMDL\n"
    )
    segment_observed_chain(p, out)
    lines = [x for x in out.read_text().splitlines() if x.startswith("ATOM")]
    assert len(lines) == 1 and float(lines[0][30:38]) == 1.0


def test_insertion_codes_and_alternate_tie(tmp_path):
    p = tmp_path / "in"
    out = tmp_path / "out"
    p.write_text(
        "\n".join([
            atom(1, residue="1A", alt="B", x=2.0, occupancy=0.5),
            atom(2, residue="1A", alt="A", x=1.0, occupancy=0.5),
            atom(3, residue="1B", x=3.0),
            "END",
        ])
    )
    r = segment_observed_chain(p, out)
    assert [x["author_residue"] for x in r["residue_mapping"]] == ["1A", "1B"]
    assert r["residue_mapping"][0]["selected_alternate"] == "A"
    assert r["segments"] == 2  # absent C/N never invents a peptide link


@pytest.mark.parametrize("dependency", ["resources", "versions", "source"])
def test_cache_dependency_change_invalidates(tmp_path, monkeypatch, dependency):
    source = tmp_path / "input"
    source.write_text("same receptor")
    calls = []
    revision = {"value": "one"}

    def prepare(src, dst, **options):
        calls.append(1)
        dst.mkdir()
        (dst / "receptor.pdb").write_text("same")
        (dst / "topology.json").write_text("{}")
        return {"receptor_pdb": str(dst / "receptor.pdb"), "topology_path": str(dst / "topology.json")}

    monkeypatch.setattr(preserved, "prepare_preserved_receptor", prepare)
    monkeypatch.setattr(
        reuse,
        "_resources",
        lambda: {"forcefield.xml": revision["value"] if dependency == "resources" else "fixed"},
    )
    monkeypatch.setattr(
        reuse, "versions", lambda *a: {"dependency": revision["value"] if dependency == "versions" else "fixed"}
    )
    monkeypatch.setattr(
        reuse, "source_identity", lambda *a: {"source": revision["value"] if dependency == "source" else "fixed"}
    )
    a = reuse.prepare_preserved_cached(source, tmp_path / "a", cache_dir=tmp_path / "cache", seed=42)
    hit = reuse.prepare_preserved_cached(source, tmp_path / "b", cache_dir=tmp_path / "cache", seed=42)
    assert hit["reuse"]["hit"]
    revision["value"] = "two"
    b = reuse.prepare_preserved_cached(source, tmp_path / "c", cache_dir=tmp_path / "cache", seed=42)
    assert not b["reuse"]["hit"] and b["reuse"]["key"] != a["reuse"]["key"] and len(calls) == 2
