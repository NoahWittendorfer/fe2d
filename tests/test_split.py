"""Energy splits: sums, derivatives and characteristic strain states."""
import numpy as np
import pytest

from fe2d.materials.elastic import LinearElastic
from fe2d.materials.split import SPLITS

E, NU = 210.0, 0.3
LAM, MU = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
ALL = pytest.mark.parametrize("name", list(SPLITS))


def make(name):
    return SPLITS[name](LAM, MU)


def both(name, H):
    return make(name).plus(H), make(name).minus(H)


def random_strains(n=400):
    """Displacement gradients with all sign combinations of the principal strains."""
    return np.random.default_rng(1).normal(size=(n, 2, 2))


@ALL
def test_parts_add_up_to_hooke(name):
    H = random_strains()
    hooke = LinearElastic(E, NU, "strain")
    sigma, C = hooke.response(H)
    assert np.allclose(sum((p[0] for p in both(name, H))), hooke.energy_density(H), rtol=1e-12)
    assert np.allclose(sum((p[1] for p in both(name, H))), sigma, atol=1e-10)
    assert np.allclose(sum((p[2] for p in both(name, H))), C, atol=1e-10)


@ALL
def test_energies_are_not_negative(name):
    plus, minus = (p[0] for p in both(name, random_strains()))
    assert plus.min() >= 0 and minus.min() >= -1e-12 * plus.max()


@ALL
def test_stress_is_the_derivative_of_the_energy(name):
    """Central differences of psi_plus and psi_minus."""
    split, H, h = make(name), random_strains(), 1e-6
    for part in (split.plus, split.minus):
        numeric = np.zeros_like(H)
        for i, J in np.ndindex(2, 2):
            dH = np.zeros((2, 2))
            dH[i, J] = h
            numeric[:, i, J] = (part(H + dH)[0] - part(H - dH)[0]) / (2 * h)
        assert np.allclose(part(H)[1], numeric, atol=1e-6 * E)


@ALL
def test_tangent_is_the_derivative_of_the_stress(name):
    """States within 1e-3 of a sign change of eps_a or tr(eps) are left out: C jumps there."""
    split, H, h = make(name), random_strains(), 1e-6
    eps = np.linalg.eigvalsh((H + np.swapaxes(H, 1, 2)) / 2)
    H = H[(abs(eps).min(axis=1) > 1e-3) & (abs(eps.sum(axis=1)) > 1e-3)]
    assert len(H) > 380
    for part in (split.plus, split.minus):
        numeric = np.zeros(H.shape + (2, 2))
        for k, L in np.ndindex(2, 2):
            dH = np.zeros((2, 2))
            dH[k, L] = h
            numeric[..., k, L] = (part(H + dH)[1] - part(H - dH)[1]) / (2 * h)
        assert np.allclose(part(H)[2], numeric, atol=1e-6 * E)


def test_miehe_tangent_for_equal_principal_strains():
    split = make("miehe")
    H = np.array([0.01, -0.01])[:, None, None] * np.eye(2)
    plus = split.plus(H)[2]
    assert np.allclose(plus[0], split.C) and np.allclose(plus[1], 0)


def test_characteristic_states():
    """psi_plus for hydrostatic compression, uniaxial strain compression and pure shear."""
    pressure, uniaxial = -0.01 * np.eye(2), np.diag([-0.01, 0.0])
    shear = np.array([[0, 0.01], [0.01, 0]])
    psi = {name: [make(name).plus(H)[0] for H in (pressure, uniaxial, shear)] for name in SPLITS}
    assert np.allclose(psi["miehe"][:2], 0, atol=1e-18)         # no tensile principal strain
    assert psi["amor"][1] > 0                                   # deviatoric part still drives
    assert np.isclose(psi["none"][2], psi["amor"][2]) and np.isclose(psi["miehe"][2], psi["none"][2] / 2)
