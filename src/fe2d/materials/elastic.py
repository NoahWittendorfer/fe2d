"""Isotropic linear elasticity in plane strain or plane stress."""
import numpy as np

I = np.eye(2)


class LinearElastic:
    """sigma = lambda* tr(eps) I + 2 mu eps with in-plane eps.

    Plane strain (eps_33 = 0):    lambda* = lambda
    Plane stress (sigma_33 = 0):  lambda* = 2 lambda mu / (lambda + 2 mu)
    """

    def __init__(self, E, nu, plane):
        if plane not in ("strain", "stress"):
            raise ValueError("plane must be 'strain' or 'stress'")
        self.E, self.nu, self.plane = E, nu, plane
        self.lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        self.mu = E / (2 * (1 + nu))
        self.lam_star = (self.lam if plane == "strain"
                         else 2 * self.lam * self.mu / (self.lam + 2 * self.mu))
        # C_ijkl = lambda* d_ij d_kl + mu (d_ik d_jl + d_il d_jk)
        self.C = (self.lam_star * np.einsum("ij,kl->ijkl", I, I)
                  + self.mu * (np.einsum("ik,jl->ijkl", I, I) + np.einsum("il,jk->ijkl", I, I)))

    def response(self, H):
        """Stress P = sigma and tangent A = C for the displacement gradient H[..., i, J]."""
        eps = (H + np.swapaxes(H, -1, -2)) / 2
        trace = np.trace(eps, axis1=-2, axis2=-1)[..., None, None]
        return self.lam_star * trace * I + 2 * self.mu * eps, self.C

    def sigma_33(self, H):
        if self.plane == "stress":
            return np.zeros(H.shape[:-2])
        return self.lam * np.trace(H, axis1=-2, axis2=-1)

    def energy_density(self, H):
        """W = sigma : eps / 2 (the 33 components do no work in either case)."""
        sigma, _ = self.response(H)
        return 0.5 * np.einsum("...ij,...ij->...", sigma, H)

    def voigt(self):
        """C in Voigt order (11, 22, 12) with engineering shear strain."""
        pairs = [(0, 0), (1, 1), (0, 1)]
        return np.array([[self.C[i, j, k, l] for k, l in pairs] for i, j in pairs])
