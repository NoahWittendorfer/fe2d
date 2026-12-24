"""Patch test: a linear displacement field is reproduced to machine precision.

u = G X with constant G gives constant stress and no body force. Criterion, fixed before
the first run: relative error below 1e-12 in displacement and stress.
"""
import numpy as np
import pytest

from fe2d import assembly as asm
from fe2d import mesh as fm
from fe2d.elements import Q4, Q8, T3
from fe2d.materials.elastic import LinearElastic
from fe2d.solvers.linear import Dirichlet, solve_linear

TOL = 1e-12
G = np.array([[1.0e-3, 0.7e-3], [-0.2e-3, -0.5e-3]])

pytestmark = [pytest.mark.parametrize("el", [T3, Q4, Q8], ids=lambda e: e.name),
              pytest.mark.parametrize("plane", ["strain", "stress"])]


def curved_q8(mesh):
    """Move the interior midside nodes off the edge midpoints, so Q8 edges are curved."""
    boundary = mesh.boundary_nodes()
    midsides = np.setdiff1d(np.unique(mesh.elems[:, 4:]), boundary)
    nodes = mesh.nodes.copy()
    nodes[midsides] += np.random.default_rng(3).uniform(-0.02, 0.02, (len(midsides), 2))
    return fm.Mesh(nodes, mesh.elems, mesh.element, mesh.edges)


def check(mesh, material, bc, f):
    quad = asm.Quadrature(mesh)
    u, _ = solve_linear(asm.stiffness(mesh, quad, material.C), f, bc)
    exact = (mesh.nodes @ G.T).ravel()
    assert abs(u - exact).max() < TOL * abs(exact).max()
    sigma, _ = material.response(asm.displacement_gradient(mesh, quad, u))
    sigma_exact, _ = material.response(G)
    assert abs(sigma - sigma_exact).max() < TOL * abs(sigma_exact).max()


@pytest.mark.parametrize("curved", [False, True], ids=["straight", "curved"])
def test_displacement_patch(el, plane, curved):
    """u = G X on the whole boundary, interior nodes free."""
    if curved and el is not Q8:
        pytest.skip("only Q8 has curved edges")
    mesh = fm.convert(fm.distorted_square(4, amplitude=0.3), el)
    if curved:
        mesh = curved_q8(mesh)
    nodes = mesh.boundary_nodes()
    values = mesh.nodes[nodes] @ G.T
    bc = Dirichlet().fix(nodes, 0, values[:, 0]).fix(nodes, 1, values[:, 1])
    check(mesh, LinearElastic(210.0, 0.3, plane), bc, np.zeros(mesh.n_dofs))


def test_traction_patch(el, plane):
    """Exact tractions on all four edges, only the three rigid-body modes fixed."""
    mesh = fm.convert(fm.distorted_square(4, amplitude=0.3), el)
    material = LinearElastic(210.0, 0.3, plane)
    sigma, _ = material.response(G)
    f = sum(asm.traction(mesh, name, lambda X, n: n @ sigma) for name in mesh.edges)
    origin, corner = mesh.node_at([0, 0]), mesh.node_at([1, 0])
    bc = Dirichlet().fix(origin, 0).fix(origin, 1).fix(corner, 1, G[1, 0])
    check(mesh, material, bc, f)
