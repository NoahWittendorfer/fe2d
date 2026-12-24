"""Notched plate: boundary conditions of the reference curves, meshes, fracture on a coarse mesh."""
import numpy as np
import pytest

import notched_plate as plate
from fe2d import mesh as fm
from fe2d.materials.split import NoSplit
from fe2d.phasefield import PhaseFieldFracture
from fe2d.solvers.linear import Dirichlet
from fe2d.solvers.staggered import StaggeredSolver


def elastic_stiffness(mesh, bc):
    """Force per displacement of the undamaged plate."""
    problem = PhaseFieldFracture(mesh, NoSplit(plate.LAM, plate.MU), 1e6, 0.015)     # no damage
    solver = StaggeredSolver(problem, bc)
    return solver.step(solver.initial_state(), 1.0, np.inf)[2][solver.D] @ solver.u_bar


def reference_stiffness(case, u_1, u_2):
    """Secant slope of the digitised curve between two displacements, by a linear fit."""
    u, F = plate.reference(case)
    inside = (u >= u_1) & (u <= u_2)
    return np.polyfit(u[inside], F[inside], 1)[0]


def test_edge_conditions_of_the_tension_curve():
    """Top edge free in x: within 1 % of the reference. Fixed in x: 3 % stiffer, excluded."""
    mesh = plate.tension_mesh(0.004, 0.015)
    reference = reference_stiffness("tension", 0, 1.5e-3)
    free = elastic_stiffness(mesh, plate.conditions(mesh, "tension"))
    fixed = elastic_stiffness(mesh, plate.conditions(mesh, "tension").fix(mesh.node_set("top"), 0))
    assert np.isclose(free, reference, rtol=0.01)
    assert fixed / reference > 1.02


def test_edge_conditions_of_the_shear_curve():
    """Sides with u_y = 0: within 1 % of the reference. Free sides: 27 % too soft, excluded."""
    mesh = plate.tension_mesh(0.004, 0.015)
    reference = reference_stiffness("shear", 1e-3, 4e-3)
    bottom, top = mesh.node_set("bottom"), mesh.node_set("top")
    free_sides = Dirichlet().fix(bottom, 0).fix(bottom, 1).fix(top, 0, 1.0).fix(top, 1)
    assert np.isclose(elastic_stiffness(mesh, plate.conditions(mesh, "shear")), reference, rtol=0.01)
    assert elastic_stiffness(mesh, free_sides) / reference < 0.8


def test_shear_mesh():
    h = 0.0075
    mesh = plate.shear_mesh(h, [[(0.5, 0.5), (0.85, 0.0)]], 0.08)
    area = fm.corner_areas(mesh)
    assert np.isclose(area.sum(), 1.0)
    at_mouth = np.all(np.isclose(mesh.nodes, [0, 0.5]), axis=1)
    at_tip = np.all(np.isclose(mesh.nodes, [0.5, 0.5]), axis=1)
    assert at_mouth.sum() == 2 and at_tip.sum() == 1                       # notch open, tip shared
    centre = mesh.nodes[mesh.elems].mean(axis=1)
    near = np.linalg.norm(centre - [0.675, 0.25], axis=1) < 0.05
    assert np.sqrt(area[near]).max() < 1.3 * h


@pytest.fixture(scope="module")
def coarse_tension():
    problem = PhaseFieldFracture(plate.tension_mesh(0.0075, 0.015), NoSplit(plate.LAM, plate.MU), plate.GC, 0.015)
    solver = StaggeredSolver(problem, plate.conditions(problem.mesh, "tension"))
    return solver, solver.run(7e-3, 4e-4, 2e-5, 4e-4, stop=plate.broken)


def test_plate_breaks_and_the_energy_balance_holds(coarse_tension):
    """Before the peak the balance closes to 0.1 % of the work, afterwards energy is only lost."""
    _, r = coarse_tension
    gap, peak = r["work"] - r["elastic"] - r["surface"] + r["history"], np.argmax(r["force"])
    assert r["force"][-1] < 0.02 * r["force"].max()
    assert np.all(abs(gap[:peak + 1]) < 1e-3 * r["work"][peak])
    assert gap[-1] > 0.1 * r["work"][-1]


def test_crack_is_straight_with_the_expected_surface_energy(coarse_tension):
    """Gamma = 1.010 + h/(2 l) = 1.26 (test_phasefield.py) per length and Gc in the middle of the crack."""
    solver, r = coarse_tension
    mesh, d = solver.problem.mesh, r.state.d
    out = dict(nodes=mesh.nodes, elems=mesh.elems, crack_energy=plate.crack_surface_energy(solver, r.state.H))
    assert np.isclose(plate.crack_energy_per_length(out, 0.6, 0.9), 1.26, rtol=0.02)
    broken = mesh.nodes[d > 0.9]
    assert broken[:, 0].max() > 0.99 and np.all(abs(broken[:, 1] - 0.5) < 0.01)


@pytest.mark.slow
def test_peak_force_against_the_digitised_curve():
    """h = l/5, no split: peak force and displacement within 3 % of the unverified reference."""
    mesh = plate.tension_mesh(0.003, 0.015)
    problem = PhaseFieldFracture(mesh, NoSplit(plate.LAM, plate.MU), plate.GC, 0.015)
    r = StaggeredSolver(problem, plate.conditions(mesh, "tension")).run(8e-3, 4e-4, 1e-5, 4e-4, stop=plate.broken)
    u, F = plate.reference("tension")
    peak = np.argmax(r["force"])
    assert np.isclose(r["force"][peak], F.max(), rtol=0.03)
    assert np.isclose(r["t"][peak], u[np.argmax(F)], rtol=0.03)
