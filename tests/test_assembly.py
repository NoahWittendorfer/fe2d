"""Material, element matrices, loads, reactions and linear solver."""
import numpy as np
import pytest

from fe2d import assembly as asm
from fe2d import mesh as fm
from fe2d.elements import Q4, Q8, T3
from fe2d.materials.elastic import LinearElastic
from fe2d.solvers.linear import Dirichlet, solve_linear, solve_sparse

ELEMENTS = pytest.mark.parametrize("el", [T3, Q4, Q8], ids=lambda e: e.name)
PLANES = pytest.mark.parametrize("plane", ["strain", "stress"])


@PLANES
def test_material_against_hookes_law(plane):
    """Strains from the 3D compliance eps = ((1 + nu) sigma - nu tr(sigma) I) / E."""
    E, nu = 210.0, 0.3
    material = LinearElastic(E, nu, plane)
    H = np.array([[1e-3, 4e-4], [-2e-4, -7e-4]])
    sigma = np.zeros((3, 3))
    sigma[:2, :2] = material.response(H)[0]
    sigma[2, 2] = material.sigma_33(H)
    eps = ((1 + nu) * sigma - nu * np.trace(sigma) * np.eye(3)) / E
    assert np.allclose(eps[:2, :2], (H + H.T) / 2, atol=1e-17)
    if plane == "strain":
        assert abs(eps[2, 2]) < 1e-17


@PLANES
def test_voigt_matrix(plane):
    E, nu = 210.0, 0.3
    if plane == "stress":
        c, a, b, s = E / (1 - nu**2), 1, nu, (1 - nu) / 2
    else:
        c, a, b, s = E / ((1 + nu) * (1 - 2 * nu)), 1 - nu, nu, (1 - 2 * nu) / 2
    expected = c * np.array([[a, b, 0], [b, a, 0], [0, 0, s]])
    assert np.allclose(LinearElastic(E, nu, plane).voigt(), expected, rtol=1e-14)


@ELEMENTS
@PLANES
def test_element_stiffness_equals_B_matrix_form(el, plane):
    """The index form int N_a,J A_iJkL N_b,L equals the usual int B^T C B."""
    mesh = fm.convert(fm.distorted_square(3), el)
    quad = asm.Quadrature(mesh)
    material = LinearElastic(210.0, 0.3, plane)
    e, q, n_a, _ = quad.dNdX.shape
    B = np.zeros((e, q, 3, 2 * n_a))
    B[:, :, 0, 0::2] = B[:, :, 2, 1::2] = quad.dNdX[..., 0]
    B[:, :, 1, 1::2] = B[:, :, 2, 0::2] = quad.dNdX[..., 1]
    K_B = np.einsum("eqvm,vw,eqwn,eq->emn", B, material.voigt(), B, quad.dV, optimize=True)
    K_e = asm.element_stiffness(quad, material.C).reshape(e, 2 * n_a, 2 * n_a)
    assert np.allclose(K_e, K_B, atol=1e-13 * abs(K_B).max())


@ELEMENTS
def test_stiffness_symmetry_and_rigid_body_modes(el):
    """Each element has exactly three zero-energy modes, so no hourglass modes."""
    mesh = fm.convert(fm.distorted_square(2), el)
    quad = asm.Quadrature(mesh)
    C = LinearElastic(1.0, 0.3, "strain").C
    K = asm.stiffness(mesh, quad, C)
    assert abs(K - K.T).max() < 1e-14 * abs(K).max()
    n = 2 * el.n_nodes
    for K_e in asm.element_stiffness(quad, C).reshape(-1, n, n):
        eigenvalues = np.linalg.eigvalsh(K_e)
        assert np.all(abs(eigenvalues[:3]) < 1e-13 * eigenvalues[-1])
        assert eigenvalues[3] > 1e-3 * eigenvalues[-1]


@ELEMENTS
def test_internal_force_consistent_with_stiffness(el):
    mesh = fm.convert(fm.distorted_square(3), el)
    quad = asm.Quadrature(mesh)
    material = LinearElastic(210.0, 0.3, "strain")
    u = np.random.default_rng(1).normal(size=mesh.n_dofs)
    P, A = material.response(asm.displacement_gradient(mesh, quad, u))
    f_int = asm.internal_force(mesh, quad, P)
    assert np.allclose(f_int, asm.stiffness(mesh, quad, A) @ u, atol=1e-12 * abs(f_int).max())


@ELEMENTS
def test_load_resultants_and_reactions(el):
    """Total loads are exact and the reactions balance forces and moments."""
    t = 0.7
    mesh = fm.convert(fm.distorted_square(4), el)
    quad = asm.Quadrature(mesh, thickness=t)
    material = LinearElastic(1.0, 0.3, "stress")
    f = (asm.traction(mesh, "right", [0.3, -0.2], t)
         + asm.traction(mesh, "top", lambda X, n: 0.5 * n * X[..., :1], t)     # t = x/2 n
         + asm.body_force(mesh, quad, lambda X: np.broadcast_to([0.1, -1.0], X.shape)))
    total = t * np.array([0.3 + 0.1, -0.2 + 0.25 - 1.0])
    assert np.allclose(f.reshape(-1, 2).sum(axis=0), total, atol=1e-14)

    bc = Dirichlet().fix(mesh.node_set("left"), 0).fix(mesh.node_set("left"), 1)
    u, R = solve_linear(asm.stiffness(mesh, quad, material.C), f, bc)
    free = np.setdiff1d(np.arange(mesh.n_dofs), bc.dofs)
    assert abs(R[free]).max() < 1e-13
    assert np.allclose(R.reshape(-1, 2).sum(axis=0), -total, atol=1e-13)
    forces = (R + f).reshape(-1, 2)
    moment = np.sum(mesh.nodes[:, 0] * forces[:, 1] - mesh.nodes[:, 1] * forces[:, 0])
    assert abs(moment) < 1e-13


def test_solver_backends_agree():
    mesh = fm.to_q8(fm.distorted_square(6))
    K = asm.stiffness(mesh, asm.Quadrature(mesh), LinearElastic(1.0, 0.3, "strain").C)
    free = np.setdiff1d(np.arange(mesh.n_dofs), np.ravel(asm.element_dofs(mesh.edges["left"])))
    K_FF, f = K[free][:, free], np.random.default_rng(0).normal(size=len(free))
    x = solve_sparse(K_FF, f, "scipy")
    assert np.linalg.norm(K_FF @ x - f) < 1e-11 * np.linalg.norm(f)
    pytest.importorskip("pypardiso")
    assert np.allclose(solve_sparse(K_FF, f, "pardiso"), x, rtol=1e-9)
