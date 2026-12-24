"""Compressible neo-Hookean materials in plane strain, F_33 = 1.

F, P, A carry in-plane indices only. Because F_33 = 1, det F is the 2 x 2 determinant J and
the 3D invariant is I1 = F_iJ F_iJ + 1.
"""
import numpy as np

I = np.eye(2)
IDENTITY_4 = np.einsum("ik,JL->iJkL", I, I)        # dF_iJ / dF_kL


class InvertedElement(Exception):
    """J <= 0 at a quadrature point: the trial displacement is not admissible."""


def det(F):
    return F[..., 0, 0] * F[..., 1, 1] - F[..., 0, 1] * F[..., 1, 0]


def inverse_transpose(F):
    """G_iJ = (F^-T)_iJ = F^-1_Ji = dJ/dF_iJ / J"""
    cofactor = np.stack([np.stack([F[..., 1, 1], -F[..., 1, 0]], -1),
                         np.stack([-F[..., 0, 1], F[..., 0, 0]], -1)], -2)
    return cofactor / det(F)[..., None, None]


def _outer(a, b):
    """a_iJ b_kL"""
    return a[..., :, :, None, None] * b[..., None, None, :, :]


def _d_inverse_transpose(G):
    """-dG_iJ/dF_kL = G_iL G_kJ"""
    return np.einsum("...iL,...kJ->...iJkL", G, G)


def _t2(scalar):
    return scalar[..., None, None]


def _t4(scalar):
    return scalar[..., None, None, None, None]


class NeoHookean:
    """W = mu/2 (I1 - 3 - 2 ln J) + lambda/2 (ln J)^2"""

    def __init__(self, mu, lam):
        self.mu, self.lam = mu, lam

    def energy_density(self, F):
        lnJ = np.log(det(F))
        I1 = np.einsum("...iJ,...iJ->...", F, F) + 1
        return self.mu / 2 * (I1 - 3 - 2 * lnJ) + self.lam / 2 * lnJ**2

    def response(self, F):
        """P = mu (F - F^-T) + lambda ln J F^-T and A = dP/dF:

        A_iJkL = mu d_ik d_JL + lambda G_iJ G_kL + (mu - lambda ln J) G_iL G_kJ
        """
        lnJ, G = np.log(det(F)), inverse_transpose(F)
        P = self.mu * (F - G) + _t2(self.lam * lnJ) * G
        A = (self.mu * IDENTITY_4 + self.lam * _outer(G, G)
             + _t4(self.mu - self.lam * lnJ) * _d_inverse_transpose(G))
        return P, A

    def sigma_33(self, F):
        """Out-of-plane Cauchy stress P_33 / J with F_33 = 1."""
        J = det(F)
        return self.lam * np.log(J) / J


class NeoHookeanSplit:
    """W = mu/2 (J^(-2/3) I1 - 3) + K/2 (J - 1)^2, isochoric plus volumetric part.

    Same small-strain moduli as NeoHookean with lambda = K - 2 mu / 3.
    """

    def __init__(self, mu, K):
        self.mu, self.K = mu, K

    def energy_density(self, F):
        J = det(F)
        I1 = np.einsum("...iJ,...iJ->...", F, F) + 1
        return self.mu / 2 * (J**(-2 / 3) * I1 - 3) + self.K / 2 * (J - 1)**2

    def response(self, F):
        """P = mu J^(-2/3) (F - I1/3 G) + K (J - 1) J G and A = dP/dF"""
        J, G = det(F), inverse_transpose(F)
        I1 = np.einsum("...iJ,...iJ->...", F, F) + 1
        m = self.mu * J**(-2 / 3)
        p_J = self.K * (J - 1) * J                      # J U'(J)
        P = _t2(m) * (F - _t2(I1 / 3) * G) + _t2(p_J) * G
        GG_t = _d_inverse_transpose(G)
        A_iso = _t4(m) * (IDENTITY_4 - 2 / 3 * (_outer(F, G) + _outer(G, F))
                          + _t4(2 / 9 * I1) * _outer(G, G) + _t4(I1 / 3) * GG_t)
        A_vol = _t4(self.K * (2 * J - 1) * J) * _outer(G, G) - _t4(p_J) * GG_t
        return P, A_iso + A_vol

    def sigma_33(self, F):
        J = det(F)
        I1 = np.einsum("...iJ,...iJ->...", F, F) + 1
        return self.mu * J**(-5 / 3) * (1 - I1 / 3) + self.K * (J - 1)


def cauchy_stress(F, P):
    """sigma = P F^T / J"""
    return np.einsum("...iJ,...jJ->...ij", P, F) / _t2(det(F))
