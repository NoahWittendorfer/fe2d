"""Dirichlet conditions by elimination and sparse direct solution."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

try:
    import pypardiso
    from pypardiso.pardiso_wrapper import PyPardisoError
except ImportError:
    pypardiso = None


class Dirichlet:
    """Prescribed DOFs. Later conditions overwrite earlier ones on shared DOFs."""

    def __init__(self):
        self._values = {}

    def fix(self, nodes, component, value=0.0):
        """u_component = value (scalar or one value per node)."""
        nodes = np.atleast_1d(nodes)
        dofs = 2 * nodes + component
        self._values.update(zip(dofs.tolist(), np.broadcast_to(value, nodes.shape).tolist()))
        return self

    @property
    def dofs(self):
        return np.array(sorted(self._values), dtype=int)

    @property
    def values(self):
        return np.array([self._values[d] for d in sorted(self._values)], dtype=float)


def solve_sparse(K, f, backend="auto"):
    """Direct LU solution of K x = f with 'pardiso' (if installed) or 'scipy'."""
    if backend == "auto":
        backend = "pardiso" if pypardiso is not None else "scipy"
    if backend == "pardiso":
        if pypardiso is None:
            raise ImportError("pypardiso is not installed")
        return pypardiso.spsolve(K.tocsr(), f)
    if backend == "scipy":
        return spla.splu(K.tocsc()).solve(f)
    raise ValueError(f"unknown backend {backend!r}")


class SymmetricSolver:
    """Repeated direct solution with symmetric matrices of one sparsity pattern.

    The matrix is passed as its upper triangle in CSR format. PARDISO keeps the fill-in
    reducing ordering of the first call and only repeats the numerical factorisation.
    definite: positive definite, Cholesky (faster, and an indefinite matrix is reported); else LDL^T.
    """

    def __init__(self, backend="auto", definite=True):
        if backend == "auto":
            backend = "pardiso" if pypardiso is not None else "scipy"
        self.backend, self.definite = backend, definite
        self._solver = None

    def solve(self, U, f):
        if self.backend == "scipy":
            K = U + sp.triu(U, 1).T
            return spla.splu(K.tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": self.definite}).solve(f)
        if self._solver is None:
            self._solver = pypardiso.PyPardisoSolver(mtype=2 if self.definite else -2)
            self._solver.set_phase(13)       # ordering, factorisation, solution
        try:
            x = self._solver._call_pardiso(U, f[:, None])[:, 0]
        except PyPardisoError as error:
            raise np.linalg.LinAlgError("matrix is not positive definite: rigid body motion "
                                        "possible or part of the mesh cut off?") from error
        self._solver.set_phase(23)           # factorisation, solution
        return x


def solve_linear(K, f_ext, bc, backend="auto"):
    """Solve K u = f_ext with u = u_bar on the Dirichlet DOFs D; F are the free DOFs.

        K_FF u_F = f_F - K_FD u_bar

    Returns u and the residual R = K u - f_ext, which is zero on F and equals the reaction
    forces on D.
    """
    fixed = bc.dofs
    free = np.setdiff1d(np.arange(len(f_ext)), fixed)
    u = np.zeros(len(f_ext))
    u[fixed] = bc.values
    K_F = K[free]
    if len(free):
        u[free] = solve_sparse(K_F[:, free], f_ext[free] - K_F[:, fixed] @ u[fixed], backend)
    return u, K @ u - f_ext
