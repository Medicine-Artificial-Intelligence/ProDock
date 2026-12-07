import numpy as np
import pytest
from prodock.preprocess.receptor.added_geometry import place_added_planar_atoms


def fixture():
    atoms = [
        {"key": ["A", "1", "", "ASN", n], "element": e}
        for n, e in [("CG", "C"), ("CB", "C"), ("OD1", "O"), ("ND2", "N")]
    ]
    xyz = np.array([[0.0, 0, 0], [1.5, 0, 0], [-0.6, 1.04, 0], [-0.6, 0.8, 0]])
    return atoms, xyz, {tuple(a["key"]) for a in atoms[:3]}


def test_added_amide_repaired_without_moving_observed():
    a, x, o = fixture()
    y, changes = place_added_planar_atoms(a, x, o)
    assert np.array_equal(y[:3], x[:3]) and len(changes) == 1
    assert np.linalg.norm(y[3] - y[0]) == pytest.approx(1.33)
    assert np.linalg.norm(y[3] - y[2]) > 1.8


def test_observed_atom_never_repaired():
    a, x, o = fixture()
    o.add(tuple(a[3]["key"]))
    y, c = place_added_planar_atoms(a, x, o)
    assert np.array_equal(y, x) and not c


def test_valid_added_geometry_unchanged():
    a, x, o = fixture()
    x[3] = [-0.7, -1.1, 0]
    y, c = place_added_planar_atoms(a, x, o)
    assert np.array_equal(y, x) and not c


def test_bad_anchors_fail_closed():
    a, x, o = fixture()
    x[1] = [4, 0, 0]
    with pytest.raises(ValueError, match="anchor bond"):
        place_added_planar_atoms(a, x, o)


def test_terminal_oxygen_uses_carboxyl_length():
    a, x, o = fixture()
    for atom, name in zip(a, ["C", "CA", "O", "OXT"]):
        atom["key"][3] = "ALA"
        atom["key"][4] = name
    a[-1]["element"] = "O"
    o = {tuple(i["key"]) for i in a[:3]}
    y, c = place_added_planar_atoms(a, x, o)
    assert np.linalg.norm(y[3] - y[0]) == pytest.approx(1.25) and len(c) == 1
