"""Constitutive checks: derivatives, objectivity, tangent structure, small-strain limit."""
import numpy as np
import pytest

from fe2d.materials.elastic import LinearElastic
from fe2d.materials.neo_hookean import NeoHookean, NeoHookeanSplit, cauchy_stress, det

MU, LAM = 80.0, 120.0
MATERIALS = pytest.mark.parametrize(
    "material", [NeoHookean(MU, LAM), NeoHookeanSplit(MU, LAM + 2 * MU / 3)], ids=["standard", "split"])
UNIT = np.eye(4).reshape(2, 2, 2, 2)                 # UNIT[k, L] perturbs F_kL


@pytest.fixture
def F():
    F = np.eye(2) + np.random.default_rng(0).uniform(-0.4, 0.4, (50, 2, 2))
    assert det(F).min() > 0.2 and det(F).max() > 1.4
    return F


@MATERIALS
def test_stress_and_tangent_central_differences(material, F):
    """P = dW/dF and A = dP/dF with h = 1e-6: error about h^2 plus round-off 1e-16/h."""
    h = 1e-6
    P, A = material.response(F)
    P_fd, A_fd = np.zeros_like(P), np.zeros_like(A)
    for k in range(2):
        for L in range(2):
            plus, minus = F + h * UNIT[k, L], F - h * UNIT[k, L]
            P_fd[:, k, L] = (material.energy_density(plus) - material.energy_density(minus)) / (2 * h)
            A_fd[..., k, L] = (material.response(plus)[0] - material.response(minus)[0]) / (2 * h)
    assert np.allclose(P, P_fd, atol=1e-8 * abs(P).max(), rtol=0)
    assert np.allclose(A, A_fd, atol=1e-8 * abs(A).max(), rtol=0)


@MATERIALS
def test_stress_and_tangent_complex_step(material, F):
    """The same derivatives without cancellation, to machine precision."""
    h = 1e-30
    P, A = material.response(F)
    for k in range(2):
        for L in range(2):
            Fc = F + 1j * h * UNIT[k, L]
            assert np.allclose(material.energy_density(Fc).imag / h, P[:, k, L], atol=1e-13 * abs(P).max())
            assert np.allclose(material.response(Fc)[0].imag / h, A[..., k, L], atol=1e-13 * abs(A).max())


@MATERIALS
def test_major_symmetry(material, F):
    A = material.response(F)[1]
    assert np.allclose(A, np.einsum("eiJkL->ekLiJ", A), atol=1e-14 * abs(A).max())


def test_tangent_is_material_plus_geometric_part(F):
    """A_iJkL = F_iI CC_IJKL F_kK + d_ik S_JL with S = F^-1 P and
    CC = lambda C^-1 x C^-1 + (mu - lambda ln J)(C^-1_IK C^-1_JL + C^-1_IL C^-1_JK)."""
    P, A = NeoHookean(MU, LAM).response(F)
    S = np.linalg.solve(F, P)
    Ci = np.linalg.inv(np.einsum("eiI,eiJ->eIJ", F, F))
    a = MU - LAM * np.log(det(F))
    CC = LAM * np.einsum("eIJ,eKL->eIJKL", Ci, Ci) + np.einsum(
        "e,eIJKL->eIJKL", a, np.einsum("eIK,eJL->eIJKL", Ci, Ci) + np.einsum("eIL,eJK->eIJKL", Ci, Ci))
    material_part = np.einsum("eiI,eIJKL,ekK->eiJkL", F, CC, F)
    geometric_part = np.einsum("ik,eJL->eiJkL", np.eye(2), S)
    assert np.allclose(A, material_part + geometric_part, atol=1e-13 * abs(A).max())


@MATERIALS
def test_rigid_rotation_and_objectivity(material, F):
    c, s = np.cos(1.1), np.sin(1.1)
    Q = np.array([[c, -s], [s, c]])
    assert abs(material.response(Q)[0]).max() < 1e-13 * MU
    assert np.allclose(material.response(Q @ F)[0], Q @ material.response(F)[0], atol=1e-12 * MU)


@MATERIALS
def test_simple_shear(material):
    """sigma_12 = mu gamma for both. NeoHookean: sigma_11 = mu gamma^2, sigma_22 = sigma_33 = 0.
    The split material has the deviatoric stress mu dev(b), so sigma_11 - sigma_22 is the same."""
    for gamma in (0.1, 0.5, 2.0):
        F = np.array([[1.0, gamma], [0.0, 1.0]])
        sigma = cauchy_stress(F, material.response(F)[0])
        assert np.isclose(sigma[0, 1], MU * gamma, rtol=1e-14)
        assert np.isclose(sigma[0, 0] - sigma[1, 1], MU * gamma**2, rtol=1e-13)
        if isinstance(material, NeoHookean):
            assert np.isclose(sigma[0, 0], MU * gamma**2, rtol=1e-14)
            assert abs(sigma[1, 1]) < 1e-13 * MU and abs(material.sigma_33(F)) < 1e-13 * MU
        else:
            assert np.isclose(sigma[0, 0] + sigma[1, 1] + material.sigma_33(F), 0, atol=1e-12 * MU)


@MATERIALS
def test_small_strain_limit(material):
    """The tangent at F = I is Hooke's law in plane strain with the same lambda and mu."""
    E, nu = MU * (3 * LAM + 2 * MU) / (LAM + MU), LAM / (2 * (LAM + MU))
    assert np.allclose(material.response(np.eye(2))[1], LinearElastic(E, nu, "strain").C, atol=1e-13 * MU)


def test_sigma_33_from_3d_energy():
    """sigma_33 = (1/J) dW/dF_33 at F_33 = 1, with W written for a 3D diagonal stretch."""
    F, h = np.diag([1.3, 0.9]), 1e-30
    f = 1 + 1j * h
    J, I1 = 1.3 * 0.9 * f, 1.3**2 + 0.9**2 + f**2
    K = LAM + 2 * MU / 3
    W = MU / 2 * (I1 - 3 - 2 * np.log(J)) + LAM / 2 * np.log(J)**2
    W_split = MU / 2 * (J**(-2 / 3) * I1 - 3) + K / 2 * (J - 1)**2
    assert np.isclose(NeoHookean(MU, LAM).sigma_33(F), W.imag / h / (1.3 * 0.9), rtol=1e-13)
    assert np.isclose(NeoHookeanSplit(MU, K).sigma_33(F), W_split.imag / h / (1.3 * 0.9), rtol=1e-12)
