"""Finite-strain phase-field fracture: the class PhaseFieldFracture with the energies of finite_split.py."""
import numpy as np
import pytest

from fe2d import mesh as fm
from fe2d.materials.finite_split import IncompressibleSheet, VolumetricSplit
from fe2d.materials.split import AmorSplit, NoSplit
from fe2d.phasefield import PhaseFieldFracture
from fe2d.solvers.linear import Dirichlet
from fe2d.solvers.staggered import RunFailed, StaggeredSolver, StepFailed

LAM, MU = 121.15, 80.77
MATERIALS = {"volumetric": VolumetricSplit(MU, LAM + 2 * MU / 3), "sheet": IncompressibleSheet(MU)}


@pytest.mark.parametrize("name", MATERIALS)
def test_force_and_tangent_are_derivatives(name):
    """f = dE/du and K = df/du at fixed d, large random displacements, distorted mesh"""
    mesh = fm.distorted_square(3)
    problem = PhaseFieldFracture(mesh, MATERIALS[name], 1.0, 0.3, thickness=1.7)
    rng = np.random.default_rng(3)
    u, d, du = rng.uniform(-0.05, 0.05, mesh.n_dofs), rng.uniform(0, 0.9, mesh.n_nodes), rng.normal(size=mesh.n_dofs)
    h = 1e-6
    after, before = problem.evaluate(u + h * du), problem.evaluate(u - h * du)
    response = problem.evaluate(u)
    dE = (problem.elastic_energy(after, d) - problem.elastic_energy(before, d)) / (2 * h)
    df = (problem.force(after, d) - problem.force(before, d)) / (2 * h)
    K = problem.displacement_assembler(np.arange(mesh.n_dofs)).matrix(problem.element_tangent(response, d)).toarray()
    K = np.triu(K) + np.triu(K, 1).T
    assert np.isclose(problem.force(response, d) @ du, dE, rtol=1e-7)
    assert np.allclose(K @ du, df, atol=1e-6 * abs(df).max())


def test_homogeneous_sheet():
    """Uniaxial stretch s: d = 2 W l / (2 W l + Gc), F = g(d) mu (s - s^-2) times the undeformed area.
    One element: after the peak force the homogeneous state is unstable and a finer mesh localises."""
    Gc, l = 0.05 * MU, 0.4
    mesh = fm.rectangle(1, 1, 1.0, 2.0)
    bc = Dirichlet().fix(mesh.node_set("bottom"), 1).fix(mesh.node_set("top"), 1, 1.0).fix(mesh.node_set("left"), 0)
    problem = PhaseFieldFracture(mesh, MATERIALS["sheet"], Gc, l, thickness=0.5)
    r = StaggeredSolver(problem, bc, tol=1e-10, newton_tol=1e-10).run(1.5, 0.1, 0.1, max_growth=np.inf)
    s = 1 + r["t"] / 2
    W = MU / 2 * (s**2 + 2 / s - 3)
    d = 2 * W * l / (2 * W * l + Gc)
    assert d[-1] > 0.9
    assert np.allclose(r["d_max"], d, atol=1e-8)
    F = ((1 - d)**2 + problem.k) * MU * (s - s**-2) * 0.5
    assert np.allclose(r["force"], F, atol=1e-8 * F.max())


@pytest.mark.parametrize("name, small", [("volumetric", AmorSplit(LAM, MU)), ("sheet", NoSplit(2 * MU, MU))])
def test_small_strain_limit_of_a_fracture_simulation(name, small):
    """Notched plate up to complete fracture. With u scaled by e and Gc by e^2 the force divided by e^2
    (work-conjugate to t) converges to the small-strain result, first order in e.

    The curves are compared up to the peak. The crack then jumps through the plate; its step may
    differ by one, because equilibrium is only just lost there.
    """
    mesh = fm.cut(fm.rectangle(20, 20), 0.5, 0.5)

    def curve(split, e):
        bc = (Dirichlet().fix(mesh.node_set("bottom"), 1).fix(mesh.node_at([1, 0]), 0)
              .fix(mesh.node_set("top"), 1, e))
        problem = PhaseFieldFracture(mesh, split, 2.7e-3 * e**2, 0.1)
        F = StaggeredSolver(problem, bc, tol=1e-5).run(8e-3, 4e-4, 4e-4, max_growth=np.inf)["force"] / e**2
        return F, np.flatnonzero(F > 0.5 * F.max())[-1] + 1          # step of the jump

    F, jump = curve(small, 1.0)
    peak = np.argmax(F)
    assert F[-1] < 0.05 * F.max()                                         # the crack has gone through
    errors = []
    for e in (0.1, 0.01):
        F_e, jump_e = curve(MATERIALS[name], e)
        errors.append(abs(F_e - F)[:peak + 1].max() / F.max())
        assert abs(jump_e - jump) <= 1
    assert errors[1] < 1e-4 and 7 < errors[0] / errors[1] < 13


def test_newton_step_is_shortened_when_elements_invert():
    """Prescribed compression to 10 % of the height in one step: the first iterate has J <= 0 inside."""
    mesh = fm.distorted_square(4)
    problem = PhaseFieldFracture(mesh, MATERIALS["sheet"], 1e9, 0.1)
    bottom, top = mesh.node_set("bottom"), mesh.node_set("top")
    bc = Dirichlet().fix(bottom, 1).fix(bottom, 0).fix(top, 1, -1.0).fix(top, 0)
    solver = StaggeredSolver(problem, bc)
    old = solver.initial_state()
    _, _, _, error = solver.newton(old.u, problem.evaluate(old.u), old.d, 1.2)
    assert error == np.inf
    state, _, _, _ = solver.step(old, 0.5)
    assert np.allclose(state.u[bc.dofs], 0.5 * bc.values)


def test_failed_run_returns_the_accepted_steps():
    mesh = fm.rectangle(1, 1)
    bc = Dirichlet().fix(mesh.node_set("bottom"), 1).fix(mesh.node_set("top"), 1, 1.0).fix(mesh.node_set("left"), 0)
    solver = StaggeredSolver(PhaseFieldFracture(mesh, MATERIALS["sheet"], MU, 0.1), bc)
    step = solver.step

    def fails_beyond_one_half(old, t, max_growth):
        if t > 0.5:
            raise StepFailed("test")
        return step(old, t, max_growth)

    solver.step = fails_beyond_one_half
    with pytest.raises(RunFailed, match="minimum step") as failure:
        solver.run(1.0, 0.1, 0.01)
    result = failure.value.result
    assert np.isclose(result.state.t, 0.5) and result["t"][-1] == result.state.t
    assert result.rejected > 0
