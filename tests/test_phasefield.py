"""Phase-field problem and staggered solver on problems with known solutions."""
import numpy as np
import pytest

import phasefield_1d as bar
from fe2d import mesh as fm
from fe2d.materials.split import SPLITS
from fe2d.phasefield import PhaseFieldFracture
from fe2d.solvers.linear import Dirichlet
from fe2d.solvers.staggered import StaggeredSolver

E, NU = 210.0, 0.3
LAM, MU = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))


def random_state(mesh, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 0.01, mesh.n_dofs), rng.uniform(0, 0.9, mesh.n_nodes)


@pytest.mark.parametrize("split", list(SPLITS))
@pytest.mark.parametrize("element", [fm.T3, fm.Q4, fm.Q8], ids=lambda e: e.name)
def test_force_is_the_derivative_of_the_energy(split, element):
    """f . du against central differences of the elastic energy."""
    mesh = fm.convert(fm.distorted_square(3), element)
    p = PhaseFieldFracture(mesh, SPLITS[split](LAM, MU), 2.7e-3, 0.1)
    u, d = random_state(mesh)
    du, h = np.random.default_rng(5).normal(size=mesh.n_dofs), 1e-7
    numeric = (p.elastic_energy(p.evaluate(u + h * du), d) - p.elastic_energy(p.evaluate(u - h * du), d)) / (2 * h)
    assert np.isclose(p.force(p.evaluate(u), d) @ du, numeric, rtol=1e-6)


def test_phase_field_equation_is_the_derivative_of_the_energy():
    """K^d d - f^d with H = psi_plus against central differences of the total energy."""
    mesh = fm.distorted_square(4)
    p = PhaseFieldFracture(mesh, SPLITS["miehe"](LAM, MU), 2.7e-3, 0.1)
    u, d = random_state(mesh)
    response = p.evaluate(u)
    H, dd, h = response[0][0], np.random.default_rng(5).normal(size=mesh.n_nodes), 1e-6
    K = p.phase_field_matrices(H)
    R = p.phase_field_product(K, d) - p.phase_field_load(H)

    def energy(d):
        return p.elastic_energy(response, d) + p.surface_energy(d)

    assert np.isclose(R @ dd, (energy(d + h * dd) - energy(d - h * dd)) / (2 * h), rtol=1e-7)


@pytest.mark.parametrize("split", list(SPLITS))
def test_homogeneous_bar(split):
    """d = 2H/(2H + Gc/l) and sigma = g E eps to round-off; for nu = 0 all splits agree."""
    result = bar.homogeneous_bar(split, steps=100)
    d, stress = bar.exact_bar(result["t"])
    assert np.allclose(result["d_max"], d, atol=1e-12)
    assert np.allclose(result["force"], stress, atol=1e-12)
    assert np.isclose(result["force"].max(), bar.STRESS_PEAK, rtol=1e-3)     # strain step 0.02


def test_energy_balance_of_the_bar_closes_with_second_order():
    """The gap comes from the trapezoidal rule for the external work only."""
    gaps = []
    for steps in (50, 100):
        r = bar.homogeneous_bar(steps=steps)
        gaps.append(abs(r["work"] - r["elastic"] - r["surface"])[-1])
    assert gaps[1] < 2e-4 and 3.5 < gaps[0] / gaps[1] < 4.5


@pytest.mark.parametrize("ratio", [1 / 2, 1 / 5, 1 / 10])
def test_crack_profile_and_surface_energy(ratio):
    """d = exp(-|x|/l). Discrete surface energy of linear elements on an infinite bar:
    with q = d_1/d_0 it is c = (1/a) (1 - q) + a (2 + q)/6 per side, a = h/l."""
    x, d, energy = bar.crack_profile(ratio, "node")
    assert np.allclose(d, np.exp(-abs(x)), atol=0.02 * (ratio / 0.5)**2 + 1e-4)
    a = ratio
    b = (1 / a + a / 3) / (1 / a - a / 6)
    q = b - np.sqrt(b**2 - 1)
    exact = (1 - q) / a + a * (2 + q) / 6
    assert np.isclose(energy, exact, rtol=1e-7)
    assert np.isclose(bar.crack_profile(ratio, "element")[2], exact + a / 2, rtol=1e-7)


def small_plate(split="miehe"):
    mesh = fm.cut(fm.rectangle(10, 10), 0.5, 0.5)
    return mesh, PhaseFieldFracture(mesh, SPLITS[split](LAM, MU), 2.7e-3, 0.2)


def test_irreversibility_under_unloading():
    """After unloading d stays; without load the plate is free of stress."""
    mesh, problem = small_plate()
    bottom, top = mesh.node_set("bottom"), mesh.node_set("top")
    bc = Dirichlet().fix(bottom, 0).fix(bottom, 1).fix(top, 1, 1.0)
    solver = StaggeredSolver(problem, bc, tol=1e-8)
    state, _, _, _ = solver.step(solver.initial_state(), 4e-3, np.inf)
    unloaded, _, R, _ = solver.step(state, 0.0, np.inf)
    assert state.d.max() > 0.1
    assert np.allclose(unloaded.d, state.d, atol=1e-7) and np.allclose(R, 0, atol=1e-9)


def test_backends_agree():
    pytest.importorskip("pypardiso")
    mesh, problem = small_plate()
    bottom, top = mesh.node_set("bottom"), mesh.node_set("top")
    bc = Dirichlet().fix(bottom, 0).fix(bottom, 1).fix(top, 1, 1.0)
    d = []
    for backend in ("pardiso", "scipy"):
        solver = StaggeredSolver(problem, bc, tol=1e-8, backend=backend)
        d.append(solver.step(solver.initial_state(), 2e-3, np.inf)[0].d)
    assert np.allclose(*d, atol=1e-9)


def test_cut_opens_the_notch():
    """Nodes left of the tip are doubled, the tip is shared, areas and edges stay."""
    mesh, _ = small_plate()
    assert mesh.n_nodes == 121 + 5
    assert np.isclose(fm.corner_areas(mesh).sum(), 1.0)
    assert len(mesh.node_set("left")) == 12
    assert np.sum(np.all(np.isclose(mesh.nodes, [0.5, 0.5]), axis=1)) == 1


def test_graded_line():
    x = fm.graded_line(0, 0.45, 0.55, 1, 0.005, 1.2)
    h = np.diff(x)
    assert x[0] == 0 and np.isclose(x[-1], 1) and np.isclose(h.min(), 0.005, rtol=0.2)
    assert np.all(h > 0) and np.max(h[1:] / h[:-1]) < 1.2 + 1e-9


def test_energy_balance_during_stable_crack_growth():
    """Double cantilever, crack growing stably from t = 0.025 to 0.030 mm. work - elastic - surface
    becomes negative, because the history field spends more than the released energy. The recorded
    term `history` accounts for it (docs/theory.md, energy balance)."""
    mesh = fm.cut(fm.rectangle(40, 20, 2.0, 1.0), 0.5, 0.5)
    problem = PhaseFieldFracture(mesh, SPLITS["none"](LAM, MU), 2.7e-3, 0.1)
    left, support = mesh.node_set("left"), mesh.node_at([2, 0.5])
    upper = np.isin(left, mesh.elems[mesh.nodes[mesh.elems].mean(axis=1)[:, 1] > 0.5])
    bc = Dirichlet().fix(left, 1, np.where(upper, 0.5, -0.5)).fix(support, 0).fix(support, 1)
    r = StaggeredSolver(problem, bc, tol=1e-4).run(0.030, 1e-3, 1e-5, 1e-3, snapshots=(0.025,))
    first = np.argmin(abs(r["t"] - 0.025))
    crack_growth = (r["surface"][-1] - r["surface"][first]) / (2.7e-3 * 1.26)
    gap = r["work"] - r["elastic"] - r["surface"]
    drift, closed = np.diff(gap[[first, -1]])[0], np.diff((gap + r["history"])[[first, -1]])[0]
    assert crack_growth > 0.05
    assert drift < -2e-3 * r["work"][-1]
    assert abs(closed) < 0.2 * abs(drift)


def test_a_plate_without_support_gives_a_clear_error():
    pytest.importorskip("pypardiso")
    mesh, problem = small_plate()
    bc = Dirichlet().fix(mesh.node_set("top"), 1, 1.0)
    solver = StaggeredSolver(problem, bc, backend="pardiso")
    with pytest.raises(np.linalg.LinAlgError, match="rigid body"):
        solver.step(solver.initial_state(), 1e-3)


def test_phase_field_solution_agrees_with_scikit_fem():
    """d and the surface energy for a prescribed field H(X) on a distorted Q4 mesh."""
    skfem = pytest.importorskip("skfem")
    from skfem.helpers import dot, grad

    Gc, l = 2.7e-3, 0.1
    mesh = fm.distorted_square(12)
    problem = PhaseFieldFracture(mesh, SPLITS["none"](LAM, MU), Gc, l)

    def history(x, y):
        return 0.2 * np.exp(-((x - 0.4)**2 + 4 * (y - 0.6)**2) / 0.02)

    @skfem.BilinearForm
    def stiffness(d, v, w):
        return (Gc / l + 2 * history(*w.x)) * d * v + Gc * l * dot(grad(d), grad(v))

    @skfem.BilinearForm
    def crack_density(d, v, w):
        return Gc * (d * v / l + l * dot(grad(d), grad(v)))

    @skfem.LinearForm
    def load(v, w):
        return 2 * history(*w.x) * v

    basis = skfem.Basis(skfem.MeshQuad(mesh.nodes.T, mesh.elems.T), skfem.ElementQuad1(), intorder=3)
    d_ref = skfem.solve(stiffness.assemble(basis), load.assemble(basis))
    H = history(*np.moveaxis(problem.quad.X, -1, 0))
    solver = StaggeredSolver(problem, Dirichlet().fix(0, 0).fix(0, 1).fix(1, 1))
    d = solver.solve_d(problem.phase_field_matrices(H), problem.phase_field_load(H))
    order = basis.nodal_dofs[0]                                   # DOF of every mesh node
    assert 0.3 < d.max() < 1
    assert np.allclose(d, d_ref[order], atol=1e-10)
    assert np.isclose(problem.surface_energy(d), 0.5 * d_ref @ crack_density.assemble(basis) @ d_ref, rtol=1e-10)
