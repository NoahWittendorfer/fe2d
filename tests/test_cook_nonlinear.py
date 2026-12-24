"""Nearly incompressible Cook's membrane against published values, see benchmarks/cook_nonlinear.py."""
import numpy as np
import pytest

import cook_nonlinear as cook
from fe2d import mesh as fm


def test_standard_q4_reproduces_opengeosys():
    """Same element, mesh and quadrature: equal to their published digits. n = 25 is left out,
    where their value is 2 % off and does not lie on the smooth curve of their other meshes."""
    for n in (4, 10):
        ours = cook.study_2(n)[0]
        assert np.isclose(ours, cook.OGS_STANDARD[cook.OGS_N == n][0], rtol=1e-4)


def test_locking_and_fbar():
    """n = 16: F-bar is within 2 % of the reference where the standard Q4 is over 40 % too stiff."""
    fbar, standard = cook.study_1("Q4 F-bar", 16), cook.study_1("Q4", 16)
    assert np.all(abs(fbar / cook.REFERENCE - 1) < 0.02)
    assert np.all(standard / cook.REFERENCE - 1 < -0.4)


@pytest.mark.slow
def test_fbar_converges_to_the_reference():
    """Extrapolated F-bar values within 0.5 %; the reference methods differ by up to 0.4 %."""
    from fe2d.post import richardson
    u = np.array([cook.study_1("Q4 F-bar", n) for n in (16, 32, 64)])
    limits = [richardson(u[:, i])[0] for i in range(4)]
    assert np.allclose(limits, cook.REFERENCE, rtol=5e-3)


@pytest.mark.parametrize("lam, matches", [(400889.8, True), (40889.8, False)])
def test_lambda_of_the_published_table(lam, matches):
    """Neunteufel et al. print lambda = 40 889.8. Their standard 9-node results (table 5.2, 5.3,
    method "std") are reproduced to all printed digits only with 400 889.8. Solved entirely with
    scikit-fem (ElementQuad2), so this also checks load, thickness and evaluation point."""
    skfem = pytest.importorskip("skfem")
    import scipy.sparse.linalg as spla
    from skfem.helpers import grad

    published = {2: [5.767, 9.902], 4: [7.236, 12.012]}          # f = 8, 16

    def kinematics(w):
        F = grad(w["w"]) + np.eye(2)[:, :, None, None]
        J = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
        return F, np.log(J), np.array([[F[1, 1], -F[1, 0]], [-F[0, 1], F[0, 0]]]) / J

    @skfem.LinearForm
    def force(v, w):
        F, lnJ, G = kinematics(w)
        return np.einsum("iJ...,iJ...->...", cook.MU * (F - G) + lam * lnJ * G, grad(v))

    @skfem.BilinearForm
    def tangent(du, v, w):
        F, lnJ, G = kinematics(w)
        dF = grad(du)
        dP = (cook.MU * dF + lam * np.einsum("kL...,kL...->...", G, dF) * G
              + (cook.MU - lam * lnJ) * np.einsum("iL...,kJ...,kL...->iJ...", G, G, dF))
        return np.einsum("iJ...,iJ...->...", dP, grad(v))

    @skfem.LinearForm
    def load(v, w):
        return v[1]

    for n, reference in published.items():
        base = fm.cook(n)
        mesh = skfem.MeshQuad(base.nodes.T, base.elems.T)
        basis = skfem.Basis(mesh, skfem.ElementVector(skfem.ElementQuad2()), intorder=5)
        right = mesh.facets_satisfying(lambda x: np.isclose(x[0], 48))
        f = load.assemble(skfem.FacetBasis(mesh, basis.elem, facets=right, intorder=5))
        fixed = basis.get_dofs(mesh.facets_satisfying(lambda x: np.isclose(x[0], 0))).all()
        free = np.setdiff1d(np.arange(basis.N), fixed)
        tip = basis.nodal_dofs[1, base.node_at([48, 60])]
        x, values = np.zeros(basis.N), []
        for t in np.arange(1.0, 17.0):                           # plain Newton, unit load steps
            for _ in range(20):
                w = basis.interpolate(x)
                R = force.assemble(basis, w=w) - t * f
                if np.linalg.norm(R[free]) < 1e-6:
                    break
                x[free] -= spla.spsolve(tangent.assemble(basis, w=w)[free][:, free].tocsc(), R[free])
            else:
                raise AssertionError("Newton did not converge")
            if t in (8, 16):
                values.append(x[tip])
        assert np.allclose(values, reference, atol=6e-4) == matches
