"""Element-level derivatives, rigid motion, patch tests and the Newton solver."""
import numpy as np
import pytest

from fe2d import assembly as asm
from fe2d import mesh as fm
from fe2d.elements import Q4, Q8, T3
from fe2d.hyperelastic import FBar, TotalLagrangian
from fe2d.materials.elastic import LinearElastic
from fe2d.materials.neo_hookean import InvertedElement, NeoHookean, NeoHookeanSplit, cauchy_stress, det
from fe2d.solvers.linear import Dirichlet
from fe2d.solvers.newton import StepFailed, line_search, solve_nonlinear

MU, LAM = 80.0, 120.0
MATERIAL = NeoHookean(MU, LAM)
SPLIT = NeoHookeanSplit(MU, LAM + 2 * MU / 3)
CASES = [(TotalLagrangian, T3), (TotalLagrangian, Q4), (TotalLagrangian, Q8), (FBar, Q4)]
PROBLEMS = pytest.mark.parametrize("formulation, el", CASES, ids=["T3", "Q4", "Q8", "Q4-Fbar"])
H = 1e-30


def make(formulation, el, material=MATERIAL, n=3):
    return formulation(fm.convert(fm.distorted_square(n), el), material)


def random_state(problem):
    """Random nodal displacements, scaled with the node spacing so that J stays above 0.4."""
    amplitude = 0.03 if problem.mesh.element is Q8 else 0.06
    u = np.random.default_rng(5).uniform(-amplitude, amplitude, problem.mesh.n_dofs)
    return problem._gather(u)


def prescribe_boundary(mesh, F):
    nodes = mesh.boundary_nodes()
    values = mesh.nodes[nodes] @ (F - np.eye(2)).T
    return Dirichlet().fix(nodes, 0, values[:, 0]).fix(nodes, 1, values[:, 1])


@pytest.mark.parametrize("material", [MATERIAL, SPLIT], ids=["standard", "split"])
@PROBLEMS
def test_element_tangent_is_derivative_of_force(formulation, el, material):
    """K_e = df_e/du_e by complex step (machine precision) and central differences (1e-8)."""
    problem = make(formulation, el, material)
    u_e = random_state(problem)
    K = problem.element_tangent(u_e)
    h = 1e-6
    for b in range(el.n_nodes):
        for k in range(2):
            d = np.zeros((el.n_nodes, 2))
            d[b, k] = 1
            exact = problem.element_force(u_e + 1j * H * d).imag / H
            assert np.allclose(K[..., b, k], exact, atol=1e-13 * abs(K).max(), rtol=0)
            central = (problem.element_force(u_e + h * d) - problem.element_force(u_e - h * d)) / (2 * h)
            assert np.allclose(K[..., b, k], central, atol=1e-8 * abs(K).max(), rtol=0)


@pytest.mark.parametrize("el", [T3, Q4, Q8], ids=lambda e: e.name)
def test_element_force_is_derivative_of_energy(el):
    problem = make(TotalLagrangian, el)
    u_e = random_state(problem)
    f = problem.element_force(u_e)
    h = 1e-6
    for a in range(el.n_nodes):
        for i in range(2):
            d = np.zeros((el.n_nodes, 2))
            d[a, i] = 1
            assert np.allclose(problem.element_energy(u_e + 1j * H * d).imag / H, f[:, a, i],
                               atol=1e-13 * abs(f).max(), rtol=0)
            central = (problem.element_energy(u_e + h * d) - problem.element_energy(u_e - h * d)) / (2 * h)
            assert np.allclose(central, f[:, a, i], atol=1e-8 * abs(f).max(), rtol=0)


def asymmetry(problem):
    K_e = problem.element_tangent(random_state(problem))
    return abs(K_e - np.einsum("eaibk->ebkai", K_e)).max() / abs(K_e).max()


@pytest.mark.parametrize("material", [MATERIAL, SPLIT], ids=["standard", "split"])
@pytest.mark.parametrize("el", [T3, Q4, Q8], ids=lambda e: e.name)
def test_standard_tangent_is_symmetric(el, material):
    assert asymmetry(make(TotalLagrangian, el, material)) < 1e-14


def test_fbar_tangent_symmetry_depends_on_the_material():
    """Unsymmetric in general, symmetric for W = mu/2 F:F + U(J), where F-bar equals Q1P0."""
    assert asymmetry(make(FBar, Q4, SPLIT)) > 1e-3
    assert asymmetry(make(FBar, Q4, MATERIAL)) < 1e-14


def test_fbar_equals_mean_dilatation_element():
    """f = d/du [ int mu/2 F:F dV + V U(J_0) ] with U(J) = lambda/2 (ln J)^2 - mu ln J."""
    problem = make(FBar, Q4, NeoHookean(MU, 100 * LAM))
    u_e = random_state(problem)

    def q1p0_energy(u_e):
        F, F_0, _ = problem._kinematics(u_e)
        lnJ_0 = np.log(det(F_0))[:, 0]
        volume = problem.quad.dV.sum(axis=1)
        return (np.einsum("eqiJ,eqiJ,eq->e", F, F, problem.quad.dV) * MU / 2
                + volume * (100 * LAM / 2 * lnJ_0**2 - MU * lnJ_0))

    f = problem.element_force(u_e)
    for a in range(4):
        for i in range(2):
            d = np.zeros((4, 2))
            d[a, i] = 1
            assert np.allclose(q1p0_energy(u_e + 1j * H * d).imag / H, f[:, a, i],
                               atol=1e-13 * abs(f).max(), rtol=0)


@PROBLEMS
def test_rigid_motion_gives_zero_force(formulation, el):
    """u = (Q - I) X + c with a rotation by 63 degrees."""
    problem = make(formulation, el)
    Q = np.array([[np.cos(1.1), -np.sin(1.1)], [np.sin(1.1), np.cos(1.1)]])
    u = (problem.mesh.nodes @ (Q - np.eye(2)).T + [0.3, -2.0]).ravel()
    _, P = problem.stress_strain(problem._gather(u))
    assert abs(P).max() < 1e-13 * MU
    assert abs(problem.force(u)).max() < 1e-13 * MU


@PROBLEMS
def test_tangent_at_rest_is_linear_elasticity(formulation, el):
    """At u = 0 the standard element equals phase 1. F-bar uses the dilatation of the centre."""
    problem = make(formulation, el)
    K = problem.tangent(np.zeros(problem.mesh.n_dofs))
    nu = LAM / (2 * (LAM + MU))
    K_lin = asm.stiffness(problem.mesh, problem.quad, LinearElastic(2 * MU * (1 + nu), nu, "strain").C)
    difference = abs(K - K_lin).max() / abs(K_lin).max()
    assert difference < 1e-14 if formulation is TotalLagrangian else difference > 1e-3


@pytest.mark.parametrize("F", [[[1.0, 0.6], [0.0, 1.0]], [[1.4, 0.2], [-0.1, 0.8]]], ids=["shear", "general"])
@PROBLEMS
def test_finite_strain_patch(formulation, el, F):
    """u = (F - I) X on the boundary of a distorted mesh gives F and P(F) in every element."""
    F = np.array(F)
    problem = make(formulation, el, n=4)
    mesh = problem.mesh
    result = solve_nonlinear(problem, np.zeros(mesh.n_dofs), prescribe_boundary(mesh, F), step=0.5, tol=1e-13)
    exact = (mesh.nodes @ (F - np.eye(2)).T).ravel()
    assert np.allclose(result.u, exact, atol=1e-12, rtol=0)
    F_h, P_h = problem.stress_strain(problem._gather(result.u))
    assert np.allclose(F_h, F, atol=1e-11, rtol=0)
    sigma = cauchy_stress(F_h, P_h)
    if F[1, 1] == 1:                                     # simple shear, gamma = 0.6
        assert np.allclose(sigma[..., 0, 1], MU * 0.6, rtol=1e-11)
        assert np.allclose(sigma[..., 0, 0], MU * 0.6**2, rtol=1e-10)
        assert abs(sigma[..., 1, 1]).max() < 1e-10 * MU


@PROBLEMS
def test_quadratic_convergence_and_reactions(formulation, el):
    """One large load step: the observed order log(r_n+1/r_n) / log(r_n/r_n-1) of the last
    iterations above round-off is at least 1.8, and the reactions balance the load."""
    problem = make(formulation, el, n=4)
    mesh = problem.mesh
    f = asm.traction(mesh, "right", [10.0, 25.0])
    left = mesh.node_set("left")
    bc = Dirichlet().fix(left, 0).fix(left, 1)
    result = solve_nonlinear(problem, f, bc, step=1.0, tol=1e-12)
    assert result.cutbacks == 0
    r = np.array([rec["relative"] for rec in result.history])
    r = r[r > 1e-13]
    order = np.log(r[2:] / r[1:-1]) / np.log(r[1:-1] / r[:-2])
    assert order[-1] > 1.8, (r, order)
    assert np.allclose(result.reactions.reshape(-1, 2).sum(axis=0), [-10.0, -25.0], atol=1e-9)


@pytest.mark.parametrize("traction", [[50.0, 150.0], [-200.0, 100.0]], ids=["bending", "compression"])
def test_cutback_and_line_search(traction):
    """The full load in one step inverts elements. Cutback and line search recover, and the
    result equals the solution with 50 small steps."""
    problem = make(TotalLagrangian, Q4, n=4)
    f = asm.traction(problem.mesh, "right", traction)
    left = problem.mesh.node_set("left")
    bc = Dirichlet().fix(left, 0).fix(left, 1)
    result = solve_nonlinear(problem, f, bc, step=1.0)
    assert result.cutbacks > 0 and min(rec["s"] for rec in result.history) < 1
    small = solve_nonlinear(problem, f, bc, step=0.02, max_step=0.02)
    assert small.cutbacks == 0
    assert np.allclose(result.u, small.u, atol=1e-8 * abs(small.u).max(), rtol=0)


def test_failure_is_reported():
    """A load that cannot be carried raises an error instead of returning a wrong state."""
    problem = make(TotalLagrangian, Q4, n=4)
    f = asm.traction(problem.mesh, "right", [-300.0, 0.0])
    left = problem.mesh.node_set("left")
    with pytest.raises(RuntimeError, match="load step below"):
        solve_nonlinear(problem, f, Dirichlet().fix(left, 0).fix(left, 1), step=0.5, min_step=1e-3)


def test_line_search_reports_inverted_elements_between_admissible_states():
    """J > 0 at s = 0 and s = 1, J <= 0 in between: the step must be cut back, not end the run"""
    class Problem:
        def force(self, u):
            if u[0] < 1:
                raise InvertedElement
            return np.array([5.0])

    with pytest.raises(StepFailed):
        line_search(Problem(), np.zeros(1), np.ones(1), np.array([-1.0]), np.zeros(1), np.array([0]))


def test_residual_against_scikit_fem():
    """Q8 internal force and tangent for a random state, assembled independently."""
    skfem = pytest.importorskip("skfem")
    from skfem.helpers import grad

    base = fm.distorted_square(3)
    problem = TotalLagrangian(fm.to_q8(base), MATERIAL)
    sk_mesh = skfem.MeshQuad(base.nodes.T, base.elems.T)
    basis = skfem.Basis(sk_mesh, skfem.ElementVector(skfem.ElementQuadS2()), intorder=5)
    # map our nodes to scikit-fem DOFs through their coordinates
    location, ours = basis.doflocs.T, problem.mesh.nodes
    node = np.array([np.argmin(np.linalg.norm(ours - x, axis=1)) for x in location])
    component = np.empty(basis.N, int)
    for dofs in (basis.nodal_dofs, basis.facet_dofs):
        component[dofs[0]], component[dofs[1]] = 0, 1
    ours_dof = 2 * node + component

    u = np.random.default_rng(5).uniform(-0.06, 0.06, problem.mesh.n_dofs)
    x = u[ours_dof]

    def kinematics(w):
        F = grad(w["w"]) + np.eye(2)[:, :, None, None]
        J = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
        G = np.array([[F[1, 1], -F[1, 0]], [-F[0, 1], F[0, 0]]]) / J
        return F, np.log(J), G

    @skfem.LinearForm
    def force(v, w):
        F, lnJ, G = kinematics(w)
        return np.einsum("iJ...,iJ...->...", MU * (F - G) + LAM * lnJ * G, grad(v))

    @skfem.BilinearForm
    def tangent(du, v, w):
        F, lnJ, G = kinematics(w)
        dF, dv = grad(du), grad(v)
        G_dF_G = np.einsum("iL...,kJ...,kL...->iJ...", G, G, dF)
        dP = MU * dF + LAM * np.einsum("kL...,kL...->...", G, dF) * G + (MU - LAM * lnJ) * G_dF_G
        return np.einsum("iJ...,iJ...->...", dP, dv)

    f_sk = force.assemble(basis, w=basis.interpolate(x))
    K_sk = tangent.assemble(basis, w=basis.interpolate(x)).toarray()
    f, K = problem.force(u)[ours_dof], problem.tangent(u).toarray()[np.ix_(ours_dof, ours_dof)]
    assert np.allclose(f, f_sk, atol=1e-12 * abs(f).max(), rtol=0)
    assert np.allclose(K, K_sk, atol=1e-12 * abs(K).max(), rtol=0)
