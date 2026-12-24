"""Linear Cook's membrane, VTU round trip and independent cross-check with scikit-fem."""
import meshio
import numpy as np
import pytest

import cook_linear
from fe2d import assembly as asm
from fe2d import mesh as fm
from fe2d.elements import Q4, Q8, T3
from fe2d.io import write_vtu
from fe2d.post import element_stresses, richardson, strain_energy

ELEMENTS = pytest.mark.parametrize("el", [T3, Q4, Q8], ids=lambda e: e.name)


def test_elements_converge_to_the_same_reference():
    """Criteria fixed before the first run: extrapolated limits within 0.1 % of each other and
    of 23.96 (secondary source, see benchmarks/cook_linear.py). Meshes up to n = 128 are needed:
    T3 is still pre-asymptotic for n = 16, 32, 64 and would extrapolate to 23.985."""
    limits = [richardson(cook_linear.study(el, [32, 64, 128])[:, 2])[0] for el in (T3, Q4, Q8)]
    assert max(limits) / min(limits) - 1 < 1e-3
    assert np.allclose(limits, cook_linear.REFERENCE, rtol=1e-3)


def test_order_matches_the_corner_singularity():
    """Q8 energy converges with order 2 alpha of the clamped-free corner, independent of 23.96."""
    _, order = richardson(cook_linear.study(Q8, [32, 64, 128])[:, 4])
    assert abs(order - 2 * cook_linear.corner_exponent()) < 0.05


@ELEMENTS
def test_strain_energy_equals_half_the_external_work(el):
    mesh, quad, u, f = cook_linear.solve(el, 8)
    assert np.isclose(strain_energy(mesh, quad, cook_linear.MATERIAL, u), f @ u / 2, rtol=1e-11)


@ELEMENTS
def test_vtu_round_trip(el, tmp_path):
    mesh, quad, u, _ = cook_linear.solve(el, 4)
    write_vtu(tmp_path / "cook.vtu", mesh, u, element_stresses(mesh, quad, cook_linear.MATERIAL, u))
    data = meshio.read(tmp_path / "cook.vtu")
    assert np.array_equal(data.cells[0].data, mesh.elems)
    assert np.allclose(data.point_data["displacement"][:, :2], u.reshape(-1, 2), rtol=1e-14)
    assert "von_Mises" in data.cell_data


@ELEMENTS
def test_against_scikit_fem(el):
    """Same mesh and quadrature order: vertex displacements agree to solver precision."""
    skfem = pytest.importorskip("skfem")
    from skfem.helpers import ddot, sym_grad, trace

    mesh, _, u, _ = cook_linear.solve(el, 8)
    base = fm.cook(8) if el is not T3 else mesh
    sk_mesh = (skfem.MeshTri if el is T3 else skfem.MeshQuad)(base.nodes.T, base.elems.T)
    sk_element = {"T3": skfem.ElementTriP1, "Q4": skfem.ElementQuad1, "Q8": skfem.ElementQuadS2}[el.name]()
    basis = skfem.Basis(sk_mesh, skfem.ElementVector(sk_element), intorder={"T3": 1, "Q4": 3, "Q8": 5}[el.name])
    material = cook_linear.MATERIAL

    @skfem.BilinearForm
    def a(u, v, w):
        return material.lam_star * trace(sym_grad(u)) * trace(sym_grad(v)) + 2 * material.mu * ddot(sym_grad(u), sym_grad(v))

    @skfem.LinearForm
    def load(v, w):
        return v[1] / 16

    right = sk_mesh.facets_satisfying(lambda x: np.isclose(x[0], 48))
    left = sk_mesh.facets_satisfying(lambda x: np.isclose(x[0], 0))
    f = load.assemble(skfem.FacetBasis(sk_mesh, basis.elem, facets=right, intorder=5))
    x = skfem.solve(*skfem.condense(a.assemble(basis), f, D=basis.get_dofs(left)))
    vertices = x[basis.nodal_dofs].T                       # (vertex, component)
    ours = u.reshape(-1, 2)[:len(vertices)]
    assert np.allclose(ours, vertices, atol=1e-9 * abs(vertices).max())
