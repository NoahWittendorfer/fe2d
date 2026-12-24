"""Phase-field model of brittle fracture, AT2. Notation as in docs/theory.md.

Small strain with the splits of materials/split.py. With the energies of materials/finite_split.py
the same equations hold in the reference configuration: sigma is then P, C is A = dP/dF.

    E(u, d) = int g(d) psi_plus(eps) + psi_minus(eps) dV + int Gc gamma(d, grad d) dV
    gamma = d^2 / (2 l) + l/2 |grad d|^2,   g(d) = (1 - d)^2 + k

Irreversibility: the history field H = max over time of psi_plus replaces psi_plus in the
phase-field equation (Miehe, Hofacker & Welschinger 2010). H is stored at the quadrature points.
"""
import numpy as np

from .assembly import Quadrature, SymmetricAssembler, element_dofs, element_stiffness, gradient_operator
from .materials.neo_hookean import det


class PhaseFieldFracture:
    def __init__(self, mesh, split, Gc, l, k=1e-7, thickness=1.0):
        self.mesh, self.split, self.Gc, self.l, self.k, self.thickness = mesh, split, Gc, l, k, thickness
        # two points per direction also for T3: the mass term N_a N_b is quadratic
        self.quad = Quadrature(mesh, max(2, mesh.element.n_stiffness), thickness)
        N, dN, dV = self.quad.N, self.quad.dNdX, self.quad.dV
        self.NN = np.einsum("qa,qb->qab", N, N)
        self.G = gradient_operator(mesh, self.quad)           # H = G u
        self.G_T = self.G.T.tocsr()
        # int Gc (N_a N_b / l + l N_a,J N_b,J) dV does not change
        self.K_gamma = Gc * (np.einsum("eq,qab->eab", dV, self.NN) / l
                             + l * np.einsum("eqaJ,eqbJ,eq->eab", dN, dN, dV, optimize=True))

    # --- fields at the quadrature points ----------------------------------------------------
    def strain(self, u):
        """H_iJ = u_i,J; the small-strain splits use its symmetric part"""
        return (self.G @ u).reshape(self.quad.dV.shape + (2, 2))

    def J(self, u):
        """det F, for finite strain"""
        return det(np.eye(2) + self.strain(u))

    def d_q(self, d):
        return d[self.mesh.elems] @ self.quad.N.T

    def g(self, d):
        """g(d) = (1 - d)^2 + k"""
        return (1 - self.d_q(d))**2 + self.k

    # --- displacement problem, d fixed --------------------------------------------------------
    def evaluate(self, u):
        """Everything that depends on u only: (psi, sigma, C)_plus and (psi, sigma, C) at the points"""
        H = self.strain(u)
        return self.split.plus(H), self.split.total(H)

    def force(self, response, d):
        """f_ai = int (g sigma_plus + sigma_minus)_iJ N_a,J dV,  sigma_minus = sigma - sigma_plus"""
        (_, sigma_plus, _), (_, sigma, _) = response
        sigma_d = sigma + (self.g(d) - 1)[..., None, None] * sigma_plus
        return self.G_T @ (sigma_d * self.quad.dV[..., None, None]).ravel()

    def element_tangent(self, response, d):
        """K_aibk = int N_a,J (g C_plus + C_minus)_iJkL N_b,L dV"""
        (_, _, C_plus), (_, _, C) = response
        return element_stiffness(self.quad, C + (self.g(d) - 1)[..., None, None, None, None] * C_plus)

    def displacement_assembler(self, free):
        dofs = element_dofs(self.mesh.elems).reshape(len(self.mesh.elems), -1)
        return SymmetricAssembler(dofs, self.mesh.n_dofs, free)

    # --- phase-field problem, H fixed ---------------------------------------------------------
    def phase_field_matrices(self, H):
        """K^d_ab = int (Gc/l + 2 H) N_a N_b + Gc l N_a,J N_b,J dV   (element matrices)"""
        n_q, n_a = self.quad.N.shape
        return self.K_gamma + ((2 * H * self.quad.dV) @ self.NN.reshape(n_q, -1)).reshape(-1, n_a, n_a)

    def phase_field_product(self, K_e, d):
        """K^d d"""
        return self.assemble_scalar((K_e @ d[self.mesh.elems][:, :, None])[:, :, 0])

    def phase_field_load(self, H):
        """f^d_a = int 2 H N_a dV"""
        f_e = (2 * H * self.quad.dV) @ self.quad.N
        return self.assemble_scalar(f_e)

    def assemble_scalar(self, f_e):
        return np.bincount(self.mesh.elems.ravel(), weights=f_e.ravel(), minlength=self.mesh.n_nodes)

    def phase_field_assembler(self, free):
        return SymmetricAssembler(self.mesh.elems, self.mesh.n_nodes, free)

    # --- energies -------------------------------------------------------------------------------
    def elastic_energy(self, response, d):
        """int g psi_plus + psi_minus dV"""
        (psi_plus, _, _), (psi, _, _) = response
        return np.sum((psi + (self.g(d) - 1) * psi_plus) * self.quad.dV)

    def surface_energy(self, d):
        """int Gc gamma dV = d . K_gamma d / 2"""
        d_e = d[self.mesh.elems]
        return 0.5 * np.einsum("ea,eab,eb->", d_e, self.K_gamma, d_e, optimize=True)
