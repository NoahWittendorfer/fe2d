"""Tension-compression splits of the small-strain energy, plane strain (eps_33 = 0).

    psi = psi_plus + psi_minus,   sigma = g(d) sigma_plus + sigma_minus,   C = g C_plus + C_minus

Only psi_plus is degraded and drives the crack. Each split defines plus(H), which returns
psi_plus, sigma_plus = d psi_plus / d eps and C_plus = d sigma_plus / d eps for the displacement
gradient H[..., i, J]. The minus parts are the rest of Hooke's law, see minus(H).
"""
import numpy as np

I = np.eye(2)
II = np.einsum("ij,kl->ijkl", I, I)
IDENTITY = (np.einsum("ik,jl->ijkl", I, I) + np.einsum("il,jk->ijkl", I, I)) / 2   # on symmetric tensors


def sym(H):
    return (H + np.swapaxes(H, -1, -2)) / 2


def trace(eps):
    return eps[..., 0, 0] + eps[..., 1, 1]


def positive(x):
    """Macaulay bracket <x>_+"""
    return np.maximum(x, 0)


def times(factor, tensor):
    """factor[...] times a constant tensor or a field of second-order tensors"""
    order = 4 if tensor.shape == (2, 2, 2, 2) else 2
    return np.reshape(factor, np.shape(factor) + (1,) * order) * tensor


class NoSplit:
    """psi_plus = psi: the crack also forms under compression and does not close."""
    convex = True                      # K is positive definite for every d
    def __init__(self, lam, mu):
        self.lam, self.mu = lam, mu
        self.C = lam * II + 2 * mu * IDENTITY

    def hooke(self, H):
        """psi = lambda/2 tr(eps)^2 + mu eps:eps,  sigma = lambda tr(eps) I + 2 mu eps,  C"""
        eps = sym(H)
        tr = trace(eps)
        psi = self.lam / 2 * tr**2 + self.mu * np.sum(eps**2, axis=(-2, -1))
        return psi, self.lam * times(tr, I) + 2 * self.mu * eps, self.C

    def total(self, H):
        return self.hooke(H)

    def plus(self, H):
        return self.hooke(H)

    def minus(self, H):
        return tuple(total - part for total, part in zip(self.hooke(H), self.plus(H)))


class AmorSplit(NoSplit):
    """Volumetric-deviatoric split (Amor, Marigo & Maurini 2009).

    psi_plus = K/2 <tr eps>_+^2 + mu e:e with the three-dimensional deviator e and
    K = lambda + 2 mu / 3. For eps_33 = 0: e:e = eps:eps - tr(eps)^2 / 3.
    """

    def plus(self, H):
        K, mu, eps = self.lam + 2 * self.mu / 3, self.mu, sym(H)
        tr = trace(eps)
        psi = K / 2 * positive(tr)**2 + mu * (np.sum(eps**2, axis=(-2, -1)) - tr**2 / 3)
        sigma = times(K * positive(tr) - 2 * mu / 3 * tr, I) + 2 * mu * eps
        return psi, sigma, times(K * (tr >= 0) - 2 * mu / 3, II) + 2 * mu * IDENTITY


class MieheSplit(NoSplit):
    """Spectral split (Miehe, Hofacker & Welschinger 2010).

    psi_plus = lambda/2 <tr eps>_+^2 + mu (<eps_1>_+^2 + <eps_2>_+^2) with the principal strains.
    The third principal strain eps_33 = 0 does not contribute.

    In 2D the eigenprojections are M_1 = (I + D)/2, M_2 = (I - D)/2 with the unit deviator
    D = (eps - tr(eps)/2 I) / radius. With h_a = 1 if eps_a >= 0, else 0, and
    theta = (<eps_1> - <eps_2>) / (eps_1 - eps_2):

        d eps_plus / d eps = h_1 M_1 M_1 + h_2 M_2 M_2 + theta (IDENTITY - M_1 M_1 - M_2 M_2)
            = theta IDENTITY + ((h_1 + h_2)/4 - theta/2) (I I + D D) + (h_1 - h_2)/4 (I D + D I)

    The theta term is the rotation of the principal axes. For eps_1 = eps_2 its limit is h_1.
    """

    def plus(self, H):
        lam, mu, eps = self.lam, self.mu, sym(H)
        tr = trace(eps)
        half = (eps[..., 0, 0] - eps[..., 1, 1]) / 2
        radius = np.hypot(half, eps[..., 0, 1])
        e1, e2 = tr / 2 + radius, tr / 2 - radius
        p1, p2 = positive(e1), positive(e2)

        distinct = radius > 1e-14
        scale = np.divide(1, radius, out=np.zeros_like(radius), where=distinct)
        D = times(scale, eps - times(tr / 2, I))
        psi = lam / 2 * positive(tr)**2 + mu * (p1**2 + p2**2)
        sigma = times(lam * positive(tr) + mu * (p1 + p2), I) + times(mu * (p1 - p2), D)

        h1, h2 = 1.0 * (e1 >= 0), 1.0 * (e2 >= 0)
        theta = np.where(distinct, (p1 - p2) * scale / 2, h1)
        a, b = (h1 + h2) / 4 - theta / 2, (h1 - h2) / 4
        # a (I I + D D) + b (I D + D I) = (a I + b D) I + (b I + a D) D
        first, second = times(a, I) + times(b, D), times(b, I) + times(a, D)
        C = (times(lam * (tr >= 0), II)
             + 2 * mu * (times(theta, IDENTITY) + first[..., None, None] * I
                         + second[..., None, None] * D[..., None, None, :, :]))
        return psi, sigma, C


SPLITS = {"none": NoSplit, "amor": AmorSplit, "miehe": MieheSplit}
