"""Finite-strain energies for phase-field fracture, W = g(d) W_plus + W_minus.

Same interface as the small-strain splits in split.py: plus(H) and total(H) return W, P = dW/dF
and A = dP/dF for the displacement gradient H[..., i, J], F = I + H. Derivations in docs/theory.md.
"""
import numpy as np

from .neo_hookean import (I, IDENTITY_4, InvertedElement, NeoHookeanSplit, _d_inverse_transpose, _outer, _t2, _t4, det,
                          inverse_transpose)


def deformation_gradient(H):
    """F = I + H and J = det F > 0"""
    F = I + H
    J = det(F)
    if not np.all(J > 0):                              # also catches NaN
        raise InvertedElement
    return F, J


class VolumetricSplit:
    """Plane strain, W_plus = mu/2 (J^(-2/3) I1 - 3) + K/2 <J - 1>_+^2, W_minus = K/2 <J - 1>_-^2.

    A volume decrease neither drives the crack nor is it degraded. For small strains this is the
    split of Amor, Marigo & Maurini (AmorSplit).
    """
    convex = False                     # K can become indefinite

    def __init__(self, mu, K):
        self.mu, self.K = mu, K

    def _evaluate(self, F, K):
        material = NeoHookeanSplit(self.mu, K)
        return material.energy_density(F), *material.response(F)

    def plus(self, H):
        F, J = deformation_gradient(H)
        return self._evaluate(F, self.K * (J >= 1))

    def total(self, H):
        return self._evaluate(deformation_gradient(H)[0], self.K)


class IncompressibleSheet:
    """Incompressible neo-Hookean material in plane stress, W = mu/2 (F:F + J^-2 - 3).

    J is the in-plane determinant. Incompressibility gives F_33 = 1/J, and P_33 = 0 determines the
    pressure, so neither appears as an unknown. There is no volumetric energy: W_plus = W.
    """
    convex = False

    def __init__(self, mu):
        self.mu = mu

    def plus(self, H):
        """P = mu (F - J^-2 G),  A_iJkL = mu (d_ik d_JL + J^-2 (2 G_iJ G_kL + G_iL G_kJ))"""
        F, J = deformation_gradient(H)
        G, c = inverse_transpose(F), J**-2.0
        W = self.mu / 2 * (np.sum(F**2, axis=(-2, -1)) + c - 3)
        P = self.mu * (F - _t2(c) * G)
        A = self.mu * (IDENTITY_4 + _t4(c) * (2 * _outer(G, G) + _d_inverse_transpose(G)))
        return W, P, A

    total = plus
