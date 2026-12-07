"""Experimental topology-aware repair of added atoms, with fixed observations.

No residue/atom-name special cases. Existing Amber templates supply chemistry;
unsupported templates still fail. Candidates must reproduce the intended
intra-residue connectivity under the pinned Meeko/RDKit inference algorithm.
"""

import numpy as np


class AddedAtomRepairError(ValueError):
    """A rejected repair with serializable diagnostics, never a usable artifact."""

    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def connectivity_audit(topology, xyz, observed_indices):
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds
    from scipy.spatial import cKDTree

    atoms = list(topology.atoms())
    xyz = np.asarray(xyz, dtype=float)
    if xyz.shape != (len(atoms), 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid geometry")
    bonds = {tuple(sorted((a.index, b.index))) for a, b in topology.bonds()}
    observed = set(observed_indices)
    issues = []
    for residue in topology.residues():
        group = list(residue.atoms())
        ids = [a.index for a in group]
        editable = Chem.RWMol()
        for a in group:
            if a.element is None:
                raise ValueError("Undefined atom element")
            editable.AddAtom(Chem.Atom(a.element.atomic_number))
        mol = editable.GetMol()
        conf = Chem.Conformer(len(ids))
        for i, index in enumerate(ids):
            conf.SetAtomPosition(i, xyz[index].tolist())
        mol.AddConformer(conf)
        rdDetermineBonds.DetermineConnectivity(mol)
        inferred = {tuple(sorted((ids[b.GetBeginAtomIdx()], ids[b.GetEndAtomIdx()]))) for b in mol.GetBonds()}
        members = set(ids)
        expected = {b for b in bonds if set(b) <= members}
        for kind, pairs in [
            ("extra_inferred_bond", inferred - expected),
            ("missing_inferred_bond", expected - inferred),
        ]:
            for a, b in sorted(pairs):
                issues.append(
                    {
                        "kind": kind,
                        "indices": [a, b],
                        "observed_only": a in observed and b in observed,
                        "distance_A": float(np.linalg.norm(xyz[a] - xyz[b])),
                    }
                )
    # Inference can omit very short contacts: screen every nonbonded pair directly.
    radii = [Chem.GetPeriodicTable().GetRcovalent(a.element.atomic_number) for a in atoms]
    for a, b in sorted(cKDTree(xyz).query_pairs(3.5)):
        if (a, b) in bonds:
            continue
        distance = float(np.linalg.norm(xyz[a] - xyz[b]))
        if distance < 0.75 * (radii[a] + radii[b]):
            issues.append(
                {
                    "kind": "nonbonded_clash" if atoms[a].residue == atoms[b].residue else "cross_residue_clash",
                    "indices": [a, b],
                    "observed_only": a in observed and b in observed,
                    "distance_A": distance,
                }
            )
    return issues


def partition_connectivity_issues(issues):
    """Separate ambiguous observed-atom proximity from repairable/bad geometry.

    Coordinate inference may add a bond between retained atoms which the
    downstream chemical template correctly excludes. Such extras alone are
    warnings, requiring parameterized-graph validation before qualification.
    Missing expected bonds and explicit clashes remain blocking.
    """
    warnings = [i for i in issues if i["kind"] == "extra_inferred_bond" and i["observed_only"]]
    blocking = [i for i in issues if not (i["kind"] == "extra_inferred_bond" and i["observed_only"])]
    return blocking, warnings


def template_planar_seed(topology, system, coordinates, observed_indices, issues):
    """Propose missing substituents at force-field-defined trigonal centers.

    Requires one added heavy substituent, an observed pivot and two observed
    heavy anchors, all three template angles near 120 degrees. No atom/residue
    names select candidates. Other geometries are left to the bounded search.
    """
    from openmm import HarmonicBondForce, HarmonicAngleForce
    from openmm.unit import angstrom, radian

    atoms = list(topology.atoms())
    observed = set(observed_indices)
    xyz = np.asarray(coordinates, dtype=float).copy()
    original = xyz.copy()
    adjacency = {i: set() for i in range(len(atoms))}
    for a, b in topology.bonds():
        adjacency[a.index].add(b.index)
        adjacency[b.index].add(a.index)
    lengths = {}
    angles = {}
    for force in system.getForces():
        if isinstance(force, HarmonicBondForce):
            for i in range(force.getNumBonds()):
                a, b, length, k = force.getBondParameters(i)
                lengths[tuple(sorted((a, b)))] = float(length.value_in_unit(angstrom))
        elif isinstance(force, HarmonicAngleForce):
            for i in range(force.getNumAngles()):
                a, b, c, theta, k = force.getAngleParameters(i)
                angles[(min(a, c), b, max(a, c))] = float(theta.value_in_unit(radian))

    def angle(a, b, c):
        return angles.get((min(a, c), b, max(a, c)))

    involved = sorted({i for issue in issues for i in issue["indices"]} - observed)
    changes = []
    for target in involved:
        if atoms[target].element.atomic_number <= 1:
            continue
        heavy = [i for i in adjacency[target] if atoms[i].element.atomic_number > 1]
        if len(heavy) != 1:
            continue
        pivot = heavy[0]
        if pivot not in observed:
            continue
        neighbors = sorted(adjacency[pivot])
        if len(neighbors) != 3 or target not in neighbors:
            continue
        anchors = [i for i in neighbors if i != target]
        if any(i not in observed or atoms[i].element.atomic_number <= 1 for i in anchors):
            continue
        # A terminal heavy substituent may carry added H, never another heavy atom.
        hydrogens = sorted(adjacency[target] - {pivot})
        if any(i in observed or atoms[i].element.atomic_number != 1 or len(adjacency[i]) != 1 for i in hydrogens):
            continue
        a, b = anchors
        theta_a = angle(target, pivot, a)
        theta_b = angle(target, pivot, b)
        theta_ab = angle(a, pivot, b)
        if any(t is None or not np.deg2rad(100) <= t <= np.deg2rad(140) for t in (theta_a, theta_b, theta_ab)):
            continue
        if abs(theta_a + theta_b + theta_ab - 2 * np.pi) > np.deg2rad(5):
            continue
        length = lengths.get(tuple(sorted((target, pivot))))
        if length is None or not np.isfinite(length) or length <= 0:
            continue
        u, v = xyz[a] - xyz[pivot], xyz[b] - xyz[pivot]
        if min(np.linalg.norm(u), np.linalg.norm(v)) < 1e-8:
            continue
        u /= np.linalg.norm(u)
        v /= np.linalg.norm(v)
        cosine = float(np.dot(u, v))
        if abs(cosine) > 0.95:
            continue
        actual = np.arccos(np.clip(cosine, -1, 1))
        if abs(actual - theta_ab) > np.deg2rad(15):
            continue
        weights = np.linalg.solve([[1, cosine], [cosine, 1]], [np.cos(theta_a), np.cos(theta_b)])
        direction = weights[0] * u + weights[1] * v
        if np.linalg.norm(direction) < 1e-8:
            continue
        direction /= np.linalg.norm(direction)
        if any(
            abs(np.arccos(np.clip(np.dot(direction, w), -1, 1)) - theta) > np.deg2rad(15)
            for w, theta in [(u, theta_a), (v, theta_b)]
        ):
            continue
        proposed = xyz[pivot] + length * direction
        hydrogen_positions = {}
        if hydrogens:
            # Rebuild a template-defined planar terminal group. Translation of
            # old H vectors can leave hydrogens pointing into the fixed pivot.
            # Unsupported groups retain their original geometry for the fallback.
            if len(hydrogens) != 2:
                continue
            h1, h2 = hydrogens
            ht = [angle(pivot, target, h1), angle(pivot, target, h2), angle(h1, target, h2)]
            hl = [lengths.get(tuple(sorted((target, h)))) for h in hydrogens]
            if any(t is None or not np.deg2rad(100) <= t <= np.deg2rad(140) for t in ht):
                continue
            if abs(sum(ht) - 2 * np.pi) > np.deg2rad(5):
                continue
            if any(x is None or not np.isfinite(x) or x <= 0 for x in hl):
                continue
            normal = np.cross(u, v)
            normal /= np.linalg.norm(normal)
            axis = -direction
            side = np.cross(normal, axis)
            side /= np.linalg.norm(side)
            candidates = []
            for sign in (1.0, -1.0):
                points = [
                    proposed + hl[j] * (np.cos(ht[j]) * axis + sign * (-1) ** j * np.sin(ht[j]) * side)
                    for j in range(2)
                ]
                displacement = sum(
                    float(np.sum((point - original[h]) ** 2)) for h, point in zip(hydrogens, points)
                )
                candidates.append((displacement, points))
            points = min(candidates, key=lambda candidate: candidate[0])[1]
            hydrogen_positions = dict(zip(hydrogens, points))
        xyz[target] = proposed
        for i, point in hydrogen_positions.items():
            xyz[i] = point
        changes.append(
            {
                "target": target,
                "pivot": pivot,
                "anchors": anchors,
                "rebuilt_hydrogens": hydrogens,
                "bond_length_A": length,
                "template_angles_rad": [theta_a, theta_b, theta_ab],
                "before_A": original[target].tolist(),
                "after_A": proposed.tolist(),
            }
        )
    if observed and not np.array_equal(xyz[sorted(observed)], original[sorted(observed)]):
        raise ValueError("Template seed moved observed atoms")
    return xyz, changes


def repair_added_atoms(
    topology,
    system,
    simulation,
    initial_positions,
    observed_indices,
    platform,
    properties,
    max_iterations,
    tolerance,
):
    """Bounded guided search followed by unmodified Amber minimization.

    Guided forces generate candidates only. Final acceptance/energy uses the
    original system. Nothing is published if any connectivity/clash issue remains.
    """
    from openmm import CustomBondForce, XmlSerializer, VerletIntegrator
    from openmm.app import Simulation
    from openmm.unit import angstrom, picosecond, kilojoule_per_mole, Quantity
    from rdkit import Chem

    atoms = list(topology.atoms())
    observed = set(observed_indices)
    initial = np.asarray(initial_positions.value_in_unit(angstrom))
    issues = connectivity_audit(topology, np.round(initial, 3), observed)
    report = {
        "method": "topology_guided_added_atoms_v4",
        "initial_issues": issues,
        "attempts": [],
        "observed_atoms_fixed": True,
    }
    issues, warnings = partition_connectivity_issues(issues)
    report["observed_inference_warnings"] = warnings
    report["requires_parameterized_graph_validation"] = bool(warnings)
    if not issues:
        return initial_positions, report
    if any(x["observed_only"] for x in issues):
        raise AddedAtomRepairError(
            "Geometry/inference discrepancy involves observed atoms only; fixed-heavy repair cannot resolve it",
            report,
        )
    added = set(range(len(atoms))) - observed
    if not added:
        raise ValueError("No added atoms eligible for repair")
    involved = sorted({i for issue in issues for i in issue["indices"]})
    report["initial_issue_atoms"] = [
        {
            "index": i,
            "name": atoms[i].name,
            "element": atoms[i].element.symbol,
            "residue": atoms[i].residue.name,
            "residue_id": atoms[i].residue.id,
            "chain": atoms[i].residue.chain.id,
            "observed": i in observed,
            "coordinates_A": initial[i].tolist(),
        }
        for i in involved
    ]
    seed_xyz, seed_changes = template_planar_seed(topology, system, initial, observed, issues)
    report["template_seed_changes"] = seed_changes
    report["seed_issues"] = connectivity_audit(topology, np.round(seed_xyz, 3), observed)
    seed_positions = Quantity(seed_xyz, angstrom)
    best = None
    for strength in (5000.0, 20000.0, 80000.0):
        guided = XmlSerializer.deserialize(XmlSerializer.serialize(system))
        from scipy.spatial import cKDTree

        # Explicit local pairs do not alter the original nonbonded cutoff mode.
        # A 5A candidate neighborhood allows local movement; the final global
        # audit catches contacts outside this proposal neighborhood as well.
        force = CustomBondForce("k*step(rmin-r)*(rmin-r)^2")
        force.addGlobalParameter("k", strength)
        force.addPerBondParameter("rmin")
        radii = [0.1 * Chem.GetPeriodicTable().GetRcovalent(a.element.atomic_number) for a in atoms]
        bonded = {tuple(sorted((a.index, b.index))) for a, b in topology.bonds()}
        for a, b in sorted(cKDTree(initial).query_pairs(5.0)):
            if (a, b) in bonded or (a not in added and b not in added):
                continue
            force.addBond(a, b, [1.35 * (radii[a] + radii[b])])
        guided.addForce(force)
        integrator = VerletIntegrator(0.001 * picosecond)
        proposal = Simulation(topology, guided, integrator, platform, properties)
        proposal.context.setPositions(seed_positions)
        proposal.minimizeEnergy(tolerance=tolerance, maxIterations=max_iterations)
        positions = proposal.context.getState(getPositions=True).getPositions()
        guided_xyz = np.asarray(positions.value_in_unit(angstrom))
        guided_issues = connectivity_audit(topology, np.round(guided_xyz, 3), observed)
        del proposal, integrator, guided
        # The guidance is removed: score and minimize with the original system.
        simulation.context.setPositions(positions)
        simulation.minimizeEnergy(tolerance=tolerance, maxIterations=max_iterations)
        state = simulation.context.getState(getPositions=True, getEnergy=True)
        positions = state.getPositions()
        xyz = np.asarray(positions.value_in_unit(angstrom))
        if not np.isfinite(xyz).all():
            raise ValueError("Nonfinite repaired geometry")
        if observed and np.max(np.linalg.norm(xyz[sorted(observed)] - initial[sorted(observed)], axis=1)) > 1e-8:
            raise ValueError("Repair moved observed atoms")
        # Evaluate rounded coordinates, because those are supplied to Meeko.
        remaining, final_warnings = partition_connectivity_issues(
            connectivity_audit(topology, np.round(xyz, 3), observed)
        )
        if final_warnings != warnings:
            raise ValueError("Observed-only inference warnings changed during repair")
        energy = float(state.getPotentialEnergy().value_in_unit(kilojoule_per_mole))
        report["attempts"].append(
            {
                "guidance_strength_kJ_mol_nm2": strength,
                "guided_issues": guided_issues,
                "remaining_issues": remaining,
                "original_forcefield_energy_kJ_mol": energy,
            }
        )
        if not remaining and np.isfinite(energy) and (best is None or energy < best[0]):
            best = (energy, positions)
    if best is None:
        raise AddedAtomRepairError(
            "Added-atom repair exhausted three candidates without valid geometry/connectivity", report
        )
    report["selected_energy_kJ_mol"] = best[0]
    report["final_issues"] = []
    simulation.context.setPositions(best[1])
    return best[1], report
