"""Batched element integrals and sparse assembly. Notation as in docs/theory.md."""
import numpy as np
import scipy.sparse as sp

from .elements import L2, L3


class Quadrature:
    """Isoparametric map evaluated at all quadrature points of all elements.

    N[q, a], dNdX[e, q, a, J], dV[e, q] = det(J) w_q t, X[e, q, J]
    """

    def __init__(self, mesh, n_points=None, thickness=1.0):
        element = mesh.element
        xi, w = element.rule(n_points or element.n_stiffness)
        X_a = mesh.nodes[mesh.elems]                              # nodal coordinates (e, a, J)
        dN = element.grad(xi)
        self.N = element.shape(xi)
        jacobian = np.einsum("eaJ,qar->eqJr", X_a, dN, optimize=True)  # dX_J / dxi_r
        det = np.linalg.det(jacobian)
        if np.any(det <= 0):
            raise ValueError("det J <= 0 at a quadrature point")
        self.dNdX = dN @ np.linalg.inv(jacobian)             # N_a,J = N_a,r dxi_r/dX_J
        self.dV = det * w * thickness
        self.X = np.einsum("qa,eaJ->eqJ", self.N, X_a, optimize=True)


def element_dofs(elems):
    """DOF = 2 node + i, shape (e, a, i)."""
    return 2 * elems[:, :, None] + np.arange(2)


def displacement_gradient(mesh, quad, u):
    """H_iJ = u_ai N_a,J, shape (e, q, i, J)."""
    u_a = u.reshape(-1, 2)[mesh.elems]
    return np.swapaxes(u_a, 1, 2)[:, None] @ quad.dNdX


def gradient_operator(mesh, quad):
    """Sparse matrix G with H = G u, rows ordered as H[e, q, i, J].

    For many evaluations on one mesh: H = G u and f_int = G^T (P dV) are single sparse products.
    """
    n_e, n_q, n_a, _ = quad.dNdX.shape
    dofs = element_dofs(mesh.elems)                                       # (e, a, i)
    cols = np.broadcast_to(np.swapaxes(dofs, 1, 2)[:, None, :, None, :], (n_e, n_q, 2, 2, n_a))
    values = np.broadcast_to(np.swapaxes(quad.dNdX, 2, 3)[:, :, None], cols.shape)
    n_rows = 4 * n_e * n_q
    return sp.csr_matrix((values.ravel(), cols.ravel(), np.arange(0, n_a * n_rows + 1, n_a)),
                         shape=(n_rows, mesh.n_dofs))


def internal_force(mesh, quad, P):
    """f_ai = int P_iJ N_a,J dV"""
    f_e = np.einsum("eqiJ,eqaJ,eq->eai", P, quad.dNdX, quad.dV, optimize=True)
    return assemble_vector(mesh, mesh.elems, f_e)


def element_stiffness(quad, A):
    """K_aibk = int N_a,J A_iJkL N_b,L dV, with A[e, q, i, J, k, L] or constant A[i, J, k, L]"""
    A = np.broadcast_to(A, quad.dV.shape + (2, 2, 2, 2))
    AN = np.einsum("eqiJkL,eqbL,eq->eqiJbk", A, quad.dNdX, quad.dV, optimize=True)
    return np.einsum("eqaJ,eqiJbk->eaibk", quad.dNdX, AN, optimize=True)


def stiffness(mesh, quad, A):
    """Global tangent for the standard element."""
    return assemble_matrix(mesh, element_stiffness(quad, A))


def assemble_matrix(mesh, K_e):
    """Element matrices K_e[e, a, i, b, k] as COO triplets, duplicates summed in CSR."""
    n_elems, n_a = mesh.elems.shape
    K_e = K_e.reshape(n_elems, 2 * n_a, 2 * n_a)
    dofs = element_dofs(mesh.elems).reshape(n_elems, 2 * n_a)
    rows = np.broadcast_to(dofs[:, :, None], K_e.shape)
    cols = np.broadcast_to(dofs[:, None, :], K_e.shape)
    return sp.coo_matrix((K_e.ravel(), (rows.ravel(), cols.ravel())),
                         shape=(mesh.n_dofs, mesh.n_dofs)).tocsr()


def assemble_vector(mesh, connectivity, f_e):
    """Sum element vectors f_e[e, a, i] into the global vector."""
    return np.bincount(element_dofs(connectivity).ravel(), weights=f_e.ravel(), minlength=mesh.n_dofs)


class SymmetricAssembler:
    """Assembles symmetric matrices of one mesh repeatedly, free DOFs only, upper triangle.

    The CSR pattern and the position of every element entry in it are computed once, so that
    each assembly is a single weighted bincount.
    """

    def __init__(self, dofs, n_dofs, free):
        """dofs[e, m]: global DOFs of element e; free: DOFs that are solved for."""
        number = np.full(n_dofs, -1)
        number[free] = np.arange(len(free))
        m = dofs.shape[1]
        rows = np.repeat(number[dofs], m, axis=1).ravel()
        cols = np.tile(number[dofs], (1, m)).ravel()
        self.used = np.flatnonzero((rows >= 0) & (cols >= rows))
        keys = rows[self.used] * len(free) + cols[self.used]
        unique, self.position = np.unique(keys, return_inverse=True)
        row, self.indices = np.divmod(unique, len(free))
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(row, minlength=len(free)))])
        self.shape = (len(free), len(free))

    def matrix(self, K_e):
        """K_e[e, ...] with m * m entries per element"""
        data = np.bincount(self.position, weights=K_e.reshape(-1)[self.used], minlength=len(self.indices))
        return sp.csr_matrix((data, self.indices, self.indptr), shape=self.shape)


def body_force(mesh, quad, b):
    """f_ai = int N_a b_i dV for a function b(X) -> (..., 2)"""
    f_e = np.einsum("qa,eqi,eq->eai", quad.N, b(quad.X), quad.dV, optimize=True)
    return assemble_vector(mesh, mesh.elems, f_e)


def traction(mesh, edge_set, t_bar, thickness=1.0):
    """f_ai = int N_a t_i dA over a named edge set, for a constant vector or t(X, n).

    n is the outward normal: edges run counter-clockwise around the body, so the tangent
    (T1, T2) gives n = (T2, -T1).
    """
    edges = mesh.edges[edge_set]
    line = L2 if edges.shape[1] == 2 else L3
    xi, w = line.rule(line.n_accurate)
    N, dN = line.shape(xi), line.grad(xi)[..., 0]
    X_a = mesh.nodes[edges]
    tangent = np.einsum("qa,eaJ->eqJ", dN, X_a)                   # dX/dxi
    length = np.linalg.norm(tangent, axis=2)
    if callable(t_bar):
        normal = np.stack([tangent[..., 1], -tangent[..., 0]], axis=2) / length[..., None]
        t_q = t_bar(np.einsum("qa,eaJ->eqJ", N, X_a), normal)
    else:
        t_q = np.broadcast_to(np.asarray(t_bar, float), tangent.shape)
    f_e = np.einsum("qa,eqi,eq->eai", N, t_q, length * w * thickness, optimize=True)
    return assemble_vector(mesh, edges, f_e)
