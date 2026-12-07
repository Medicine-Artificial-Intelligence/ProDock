import numpy as np
from openmm.app import Topology, element
from prodock.preprocess.receptor.general_geometry import connectivity_audit


def molecule(name="UNX"):
    t = Topology()
    c = t.addChain("A")
    r = t.addResidue(name, c)
    a = t.addAtom("FIRST", element.carbon, r)
    b = t.addAtom("SECOND", element.carbon, r)
    h = t.addAtom("NEW", element.hydrogen, r)
    t.addBond(a, b)
    t.addBond(b, h)
    return t


def test_arbitrary_residue_names_and_added_atoms():
    for name in ["UNX", "ALA", "ASN"]:
        t = molecule(name)
        issues = connectivity_audit(t, np.array([[0, 0, 0], [1.5, 0, 0], [0.75, 0, 0]]), {0, 1})
        assert any(i["kind"] == "nonbonded_clash" and not i["observed_only"] for i in issues)


def test_valid_geometry_accepted():
    assert connectivity_audit(molecule(), [[0, 0, 0], [1.5, 0, 0], [2.55, 0, 0]], {0, 1}) == []


def test_observed_defect_not_repairable():
    issues = connectivity_audit(molecule(), [[0, 0, 0], [3.0, 0, 0], [4.05, 0, 0]], {0, 1})
    assert any(i["kind"] == "missing_inferred_bond" and i["observed_only"] for i in issues)


def test_cross_residue_clash_checked():
    t = molecule()
    r = t.addResidue("OTHER", next(t.chains()))
    t.addAtom("ANY", element.oxygen, r)
    issues = connectivity_audit(t, [[0, 0, 0], [1.5, 0, 0], [2.55, 0, 0], [0, 0.3, 0]], {0, 1})
    assert any(i["kind"] == "cross_residue_clash" and not i["observed_only"] for i in issues)


def test_heavy_atom_inference_difference_detected():
    t = molecule()
    list(t.atoms())[-1]
    # Separate heavy-atom topology: no reliance on hydrogen-neighbor assignment.
    t = Topology()
    r = t.addResidue("ARBITRARY", t.addChain("A"))
    a = t.addAtom("X", element.carbon, r)
    b = t.addAtom("Y", element.carbon, r)
    o = t.addAtom("Z", element.oxygen, r)
    t.addBond(a, b)
    t.addBond(b, o)
    issues = connectivity_audit(t, [[0, 0, 0], [1.5, 0, 0], [0.75, 0.8, 0]], {0, 1})
    assert any(i["kind"] == "extra_inferred_bond" and not i["observed_only"] for i in issues)


def test_guidance_compatible_with_original_no_cutoff():
    from openmm import System, NonbondedForce, HarmonicBondForce, VerletIntegrator, Platform
    from openmm.app import Simulation
    from openmm.unit import angstrom, picosecond, Quantity
    from prodock.preprocess.receptor.general_geometry import repair_added_atoms

    t = molecule()
    system = System()
    for mass in [0, 0, 1]:
        system.addParticle(mass)
    nb = NonbondedForce()
    nb.setNonbondedMethod(NonbondedForce.NoCutoff)
    for _ in range(3):
        nb.addParticle(0, 0.1, 0)
    system.addForce(nb)
    bond = HarmonicBondForce()
    bond.addBond(1, 2, 0.105, 10000)
    system.addForce(bond)
    platform = Platform.getPlatformByName("Reference")
    sim = Simulation(t, system, VerletIntegrator(0.001 * picosecond), platform)
    positions = Quantity(np.array([[0.0, 0, 0], [1.5, 0, 0], [0.75, 0.1, 0]]), angstrom)
    sim.context.setPositions(positions)
    try:
        result, report = repair_added_atoms(t, system, sim, positions, {0, 1}, platform, {}, 100, 1)
        assert report["final_issues"] == []
    except ValueError as exc:
        # A limited candidate search may decline repair, but must build a compatible context.
        assert "exhausted three candidates" in str(exc)
        assert len(exc.report["attempts"]) == 3
        assert all("guided_issues" in attempt for attempt in exc.report["attempts"])
        assert exc.report["initial_issue_atoms"]


def test_rejected_repair_diagnostics_are_serializable():
    import json
    from prodock.preprocess.receptor.general_geometry import AddedAtomRepairError

    report = {"initial_issues": [{"kind": "missing_inferred_bond", "indices": [0, 1]}], "attempts": []}
    exc = AddedAtomRepairError("Rejected", report)
    assert isinstance(exc, ValueError)
    assert json.loads(json.dumps(exc.report)) == report
    assert str(exc) == "Rejected"


def planar_fixture(angle_degrees=120):
    from openmm import System, HarmonicBondForce, HarmonicAngleForce
    from openmm.unit import nanometer, radian

    t = Topology()
    r = t.addResidue("UNNAMED", t.addChain("Z"))
    atoms = [
        t.addAtom(name, kind, r)
        for name, kind in [
            ("P", element.carbon),
            ("A", element.carbon),
            ("B", element.oxygen),
            ("X", element.nitrogen),
            ("Q", element.hydrogen),
            ("R", element.hydrogen),
        ]
    ]
    for a, b in [(0, 1), (0, 2), (0, 3), (3, 4), (3, 5)]:
        t.addBond(atoms[a], atoms[b])
    system = System()
    for _ in atoms:
        system.addParticle(12)
    bond = HarmonicBondForce()
    bond.addBond(0, 3, 0.133 * nanometer, 10000)
    for h in [4, 5]:
        bond.addBond(3, h, 0.101 * nanometer, 10000)
    system.addForce(bond)
    angles = HarmonicAngleForce()
    for a, c in [(1, 2), (1, 3), (2, 3)]:
        angles.addAngle(a, 0, c, np.deg2rad(angle_degrees) * radian, 100)
    for a, c in [(0, 4), (0, 5), (4, 5)]:
        angles.addAngle(a, 3, c, np.deg2rad(120) * radian, 100)
    system.addForce(angles)
    xyz = np.array(
        [
            [0.0, 0, 0],
            [1.5, 0, 0],
            [-0.65, 1.3 * np.sqrt(3) / 2, 0],
            [-0.6, 0.9, 0],
            [-0.6, 0.9, 1.0],
            [-0.6, 0.9, -1.0],
        ]
    )
    return t, system, xyz


def test_template_seed_uses_geometry_and_preserves_observations():
    from prodock.preprocess.receptor.general_geometry import template_planar_seed

    t, system, xyz = planar_fixture()
    result, changes = template_planar_seed(t, system, xyz, {0, 1, 2}, [{"indices": [2, 3]}])
    assert len(changes) == 1
    assert np.array_equal(result[:3], xyz[:3])
    assert np.isclose(np.linalg.norm(result[3] - result[0]), 1.33)
    assert result[3, 1] < 0
    assert changes[0]["rebuilt_hydrogens"] == [4, 5]
    for h in [4, 5]:
        assert np.isclose(np.linalg.norm(result[h] - result[3]), 1.01)
        assert np.isclose(result[h, 2], 0)
        axis = (result[0] - result[3]) / 1.33
        assert np.isclose(np.dot(axis, (result[h] - result[3]) / 1.01), -0.5)
    assert np.isclose(np.dot((result[4] - result[3]) / 1.01, (result[5] - result[3]) / 1.01), -0.5)
    assert np.array_equal(xyz, planar_fixture()[2])


def test_template_seed_declines_nonplanar_template():
    from prodock.preprocess.receptor.general_geometry import template_planar_seed

    t, system, xyz = planar_fixture(109.5)
    result, changes = template_planar_seed(t, system, xyz, {0, 1, 2}, [{"indices": [2, 3]}])
    assert changes == []
    assert np.array_equal(result, xyz)


def test_template_seed_does_not_change_observed_target():
    from prodock.preprocess.receptor.general_geometry import template_planar_seed

    t, system, xyz = planar_fixture()
    result, changes = template_planar_seed(t, system, xyz, {0, 1, 2, 3}, [{"indices": [2, 3]}])
    assert changes == []
    assert np.array_equal(result, xyz)


def test_template_seed_declines_incompatible_anchor_geometry():
    from prodock.preprocess.receptor.general_geometry import template_planar_seed

    t, system, xyz = planar_fixture()
    xyz[2] = [0, 1.3, 0]
    result, changes = template_planar_seed(t, system, xyz, {0, 1, 2}, [{"indices": [2, 3]}])
    assert changes == []
    assert np.array_equal(result, xyz)


def test_template_seed_declines_unparameterized_hydrogens():
    from openmm import HarmonicAngleForce
    from prodock.preprocess.receptor.general_geometry import template_planar_seed

    t, system, xyz = planar_fixture()
    # Keep pivot angles but remove the terminal group angle parameters.
    system.removeForce(1)
    angles = HarmonicAngleForce()
    for a, c in [(1, 2), (1, 3), (2, 3)]:
        angles.addAngle(a, 0, c, np.deg2rad(120), 100)
    system.addForce(angles)
    result, changes = template_planar_seed(t, system, xyz, {0, 1, 2}, [{"indices": [2, 3]}])
    assert changes == []
    assert np.array_equal(result, xyz)


def test_observed_extra_is_warning_only_but_other_defects_block():
    from prodock.preprocess.receptor.general_geometry import partition_connectivity_issues

    warning = {"kind": "extra_inferred_bond", "observed_only": True, "indices": [0, 1]}
    defects = [
        {"kind": kind, "observed_only": observed, "indices": [0, 1]}
        for kind, observed in [
            ("missing_inferred_bond", True),
            ("nonbonded_clash", True),
            ("cross_residue_clash", True),
            ("extra_inferred_bond", False),
        ]
    ]
    blocking, warnings = partition_connectivity_issues([warning] + defects)
    assert warnings == [warning]
    assert blocking == defects
