"""Error norms, energies and convergence orders."""
import numpy as np

from .assembly import Quadrature, displacement_gradient


def error_norms(mesh, u, u_exact, grad_exact):
    """|| u - u_h ||_L2 and | u - u_h |_H1 (seminorm), with an accurate quadrature rule."""
    quad = Quadrature(mesh, mesh.element.n_accurate)
    u_q = np.einsum("qa,eai->eqi", quad.N, u.reshape(-1, 2)[mesh.elems], optimize=True)
    e_u = u_q - u_exact(quad.X)
    e_H = displacement_gradient(mesh, quad, u) - grad_exact(quad.X)
    return (np.sqrt(np.einsum("eqi,eqi,eq->", e_u, e_u, quad.dV, optimize=True)),
            np.sqrt(np.einsum("eqiJ,eqiJ,eq->", e_H, e_H, quad.dV, optimize=True)))


def strain_energy(mesh, quad, material, u):
    return np.sum(material.energy_density(displacement_gradient(mesh, quad, u)) * quad.dV)


def orders(h, error):
    """Observed order between successive meshes, log(e_1/e_2) / log(h_1/h_2)."""
    h, error = np.asarray(h), np.asarray(error)
    return np.log(error[:-1] / error[1:]) / np.log(h[:-1] / h[1:])


def richardson(values, ratio=2.0):
    """Limit and observed order from the last three values of a sequence with h -> h / ratio.

    From v(h) = v_0 + c h^p:  ratio^p = (v1 - v2) / (v2 - v3),  v_0 = v3 + (v3 - v2) / (ratio^p - 1).
    """
    v1, v2, v3 = values[-3:]
    factor = (v1 - v2) / (v2 - v3)
    if factor <= 1:
        raise ValueError("sequence is not converging monotonically, no extrapolation possible")
    return v3 + (v3 - v2) / (factor - 1), np.log(factor) / np.log(ratio)


def element_stresses(mesh, quad, material, u):
    """Volume-averaged element stresses {name: (e,)}, including sigma_33 and von Mises."""
    H = displacement_gradient(mesh, quad, u)
    sigma, _ = material.response(H)
    weight = quad.dV / quad.dV.sum(axis=1, keepdims=True)
    s11, s22, s12, s33 = [np.sum(s * weight, axis=1) for s in
                          (sigma[..., 0, 0], sigma[..., 1, 1], sigma[..., 0, 1], material.sigma_33(H))]
    mises = np.sqrt(((s11 - s22)**2 + (s22 - s33)**2 + (s33 - s11)**2) / 2 + 3 * s12**2)
    return {"sigma_11": s11, "sigma_22": s22, "sigma_12": s12, "sigma_33": s33, "von_Mises": mises}
