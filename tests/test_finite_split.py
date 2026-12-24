"""Finite-strain energies for phase-field fracture."""
import numpy as np
import pytest

from fe2d.materials.finite_split import IncompressibleSheet, VolumetricSplit
from fe2d.materials.neo_hookean import InvertedElement
from fe2d.materials.split import AmorSplit, NoSplit

MU, K = 0.8, 2.1
MATERIALS = {"volumetric": VolumetricSplit(MU, K), "sheet": IncompressibleSheet(MU)}
H = np.random.default_rng(1).uniform(-0.35, 0.35, (200, 2, 2))


@pytest.mark.parametrize("name", MATERIALS)
@pytest.mark.parametrize("part", ["plus", "total"])
def test_stress_and_tangent_are_derivatives_of_the_energy(name, part):
    """Central differences, away from the kink J = 1"""
    evaluate, h = getattr(MATERIALS[name], part), 1e-6
    J = np.linalg.det(np.eye(2) + H)
    states = H[abs(J - 1) > 1e-3]
    _, P, A = evaluate(states)
    for k in range(2):
        for L in range(2):
            dH = np.zeros((2, 2))
            dH[k, L] = h
            (W_1, P_1, _), (W_0, P_0, _) = evaluate(states + dH), evaluate(states - dH)
            assert np.allclose((W_1 - W_0) / (2 * h), P[:, k, L], atol=1e-7)
            assert np.allclose((P_1 - P_0) / (2 * h), A[..., k, L], atol=1e-6)


def test_volumetric_split_degrades_no_compression():
    split = MATERIALS["volumetric"]
    W_plus, W = split.plus(H)[0], split.total(H)[0]
    J = np.linalg.det(np.eye(2) + H)
    assert np.allclose(W - W_plus, K / 2 * np.minimum(J - 1, 0)**2)
    assert np.all(W_plus >= 0) and np.any(J < 1) and np.any(J > 1)


@pytest.mark.parametrize("name", MATERIALS)
def test_objectivity(name):
    c, s = np.cos(0.7), np.sin(0.7)
    Q = np.array([[c, -s], [s, c]])
    rotated = Q @ (np.eye(2) + H) - np.eye(2)
    W, P, _ = MATERIALS[name].plus(H)
    W_r, P_r, _ = MATERIALS[name].plus(rotated)
    assert np.allclose(W_r, W) and np.allclose(P_r, Q @ P)


@pytest.mark.parametrize("name, small", [("volumetric", AmorSplit(K - 2 * MU / 3, MU)), ("sheet", NoSplit(2 * MU, MU))])
def test_small_strain_limit(name, small):
    """W, P -> small-strain energy and stress, first order in the strain. Sheet: plane stress with
    nu = 1/2 is Hooke's law in 2D with lambda = 2 mu."""
    errors = []
    for eps in (1e-3, 1e-4):
        (W, P, _), (psi, sigma, _) = MATERIALS[name].plus(eps * H), small.plus(eps * H)
        errors.append([np.max(abs(W - psi)) / psi.max(), np.max(abs(P - sigma)) / abs(sigma).max()])
    ratio = np.divide(*errors)
    assert np.all(np.array(errors[1]) < 1e-3) and np.all((ratio > 7) & (ratio < 13))


def test_sheet_in_uniaxial_tension():
    """P_11 = mu (s - s^-2) for the stretch s, F_22 = F_33 = s^(-1/2), P_22 = 0"""
    s = np.linspace(0.5, 4, 8)
    states = np.zeros((8, 2, 2))
    states[:, 0, 0], states[:, 1, 1] = s - 1, s**-0.5 - 1
    W, P, _ = MATERIALS["sheet"].plus(states)
    assert np.allclose(P[:, 0, 0], MU * (s - s**-2)) and np.allclose(P[:, 1, 1], 0)
    assert np.allclose(W, MU / 2 * (s**2 + 2 / s - 3))


@pytest.mark.parametrize("name", MATERIALS)
def test_inverted_element_is_reported(name):
    with pytest.raises(InvertedElement):
        MATERIALS[name].plus(np.array([[-1.5, 0], [0, 0.0]]))
