"""Total Lagrangian elements: internal force and consistent tangent for given displacements.

The element-level functions take nodal displacements u_e[e, a, i], so that the tests can
differentiate them directly.
"""
import numpy as np

from .assembly import Quadrature, assemble_matrix, assemble_vector, element_stiffness
from .elements import Q4
from .materials.neo_hookean import det, inverse_transpose


class InvertedElement(Exception):
    """J <= 0 at a quadrature point: the trial displacement is not admissible."""


def _deformation_gradient(u_e, dNdX):
    """F_iJ = d_iJ + u_ai N_a,J"""
    F = np.eye(2) + np.swapaxes(u_e, 1, 2)[:, None] @ dNdX
    if not np.all(det(F).real > 0):                    # also catches NaN
        raise InvertedElement
    return F


class TotalLagrangian:
    """Standard displacement element, f_ai = int P_iJ N_a,J dV."""

    def __init__(self, mesh, material, n_points=None, thickness=1.0):
        self.mesh, self.material = mesh, material
        self.quad = Quadrature(mesh, n_points, thickness)

    # element level
    def stress_strain(self, u_e):
        """F and P at the quadrature points."""
        F = _deformation_gradient(u_e, self.quad.dNdX)
        return F, self.material.response(F)[0]

    def element_energy(self, u_e):
        F = _deformation_gradient(u_e, self.quad.dNdX)
        return np.sum(self.material.energy_density(F) * self.quad.dV, axis=1)

    def element_force(self, u_e):
        _, P = self.stress_strain(u_e)
        return self._integrate(P)

    def element_tangent(self, u_e):
        F = _deformation_gradient(u_e, self.quad.dNdX)
        return element_stiffness(self.quad, self.material.response(F)[1])

    def _integrate(self, P):
        return np.einsum("eqiJ,eqaJ,eq->eai", P, self.quad.dNdX, self.quad.dV, optimize=True)

    # global level
    def _gather(self, u):
        return u.reshape(-1, 2)[self.mesh.elems]

    def energy(self, u):
        return np.sum(self.element_energy(self._gather(u)))

    def force(self, u):
        return assemble_vector(self.mesh, self.mesh.elems, self.element_force(self._gather(u)))

    def tangent(self, u):
        return assemble_matrix(self.mesh, self.element_tangent(self._gather(u)))


class FBar(TotalLagrangian):
    """F-bar element for near-incompressibility (Q4, plane strain), after de Souza Neto et al.,
    Int. J. Solids Struct. 33 (1996) 3277-3296.

    The stress is evaluated with F_bar = r F, r = (J_0 / J)^(1/2), where J_0 = det F at the
    element centre. The in-plane exponent is 1/2, so det F_bar = J_0 while F_33 stays 1.

    Cauchy stress sigma(F_bar) with the standard virtual work in the current configuration
    gives, pulled back to the reference configuration (docs/theory.md),

        f_ai = int P_bar_iJ / r  N_a,J dV,   P_bar = P(F_bar).

    In general there is no potential and the consistent tangent is not symmetric. Exception:
    for W = mu/2 F:F + U(J) (class NeoHookean) the element is identical to the mean-dilatation
    element Q1P0, with potential int mu/2 F:F dV + V U(J_0), and the tangent is symmetric.

    Only J_0 is penalised, not J at the quadrature points, so under strong compression or
    bending of coarse meshes J can reach zero there and the load steps stall.
    """

    def __init__(self, mesh, material, n_points=None, thickness=1.0):
        if mesh.element is not Q4:
            raise ValueError("F-bar is implemented for Q4 only")
        super().__init__(mesh, material, n_points, thickness)
        self.centre = Quadrature(mesh, 1, thickness)

    def _kinematics(self, u_e):
        F = _deformation_gradient(u_e, self.quad.dNdX)
        F_0 = _deformation_gradient(u_e, self.centre.dNdX)
        r = np.sqrt(det(F_0) / det(F))[..., None, None]
        return F, F_0, r

    def stress_strain(self, u_e):
        """F_bar and P(F_bar), i.e. the state in which the material is evaluated."""
        F, _, r = self._kinematics(u_e)
        return r * F, self.material.response(r * F)[0]

    def element_energy(self, u_e):
        F, _, r = self._kinematics(u_e)
        return np.sum(self.material.energy_density(r * F) * self.quad.dV, axis=1)

    def element_force(self, u_e):
        F, _, r = self._kinematics(u_e)
        return self._integrate(self.material.response(r * F)[0] / r)

    def element_tangent(self, u_e):
        """K_aibk = int N_a,J A_bar_iJkL N_b,L dV + int N_a,J Q_iJ (g0_bk - g_bk) dV

        Q = (A_bar : F_bar - P_bar) / (2 r),  g_bk = N_b,L F^-T_kL,  g0 = g at the centre.
        """
        F, F_0, r = self._kinematics(u_e)
        P, A = self.material.response(r * F)
        Q = (np.einsum("eqiJkL,eqkL->eqiJ", A, r * F) - P) / (2 * r)
        g = np.einsum("eqbL,eqkL->eqbk", self.quad.dNdX, inverse_transpose(F))
        g_0 = np.einsum("eqbL,eqkL->eqbk", self.centre.dNdX, inverse_transpose(F_0))
        NQ = np.einsum("eqaJ,eqiJ,eq->eqai", self.quad.dNdX, Q, self.quad.dV, optimize=True)
        return element_stiffness(self.quad, A) + np.einsum("eqai,eqbk->eaibk", NQ, g_0 - g, optimize=True)
