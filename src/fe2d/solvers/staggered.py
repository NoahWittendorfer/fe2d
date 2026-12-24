"""Staggered (alternate) solution of the phase-field problem with adaptive displacement steps.

One pass:  H = max(H_n, psi_plus(u)),  solve K^d d = f^d (linear),  one Newton iteration for
R(u; d) = 0. More Newton iterations per pass are not worth it, since d changes anyway; a step is
accepted only if both equations are satisfied. H_n belongs to the last accepted step, so
unconverged iterates never enter the history.

one_pass = True is the scheme of Miehe, Hofacker & Welschinger (2010): d is computed once per step
from the history of the last step, then R(u; d) = 0 is solved. It needs small steps.
"""
from dataclasses import dataclass, field

import numpy as np

from ..assembly import assemble_vector, element_dofs
from .linear import SymmetricSolver


class StepFailed(Exception):
    """The step is rejected; the caller cuts it back."""


class RunFailed(RuntimeError):
    """The minimum step did not converge. `result` holds everything up to the last accepted step."""

    def __init__(self, message, result):
        super().__init__(message)
        self.result = result


@dataclass
class State:
    t: float
    u: np.ndarray
    d: np.ndarray
    H: np.ndarray


@dataclass
class FractureResult:
    state: State
    records: list = field(default_factory=list)      # one dict per accepted step
    snapshots: list = field(default_factory=list)    # states at the requested values of t
    rejected: int = 0

    def __getitem__(self, name):
        """One column of the records, e.g. result["force"]."""
        return np.array([r[name] for r in self.records])


class StaggeredSolver:
    """Prescribed displacements u_D = t * bc.values, free DOFs without load.

    cracked: nodes with d = 1 from the start (an initial crack without a notch in the mesh).
    """

    def __init__(self, problem, bc, tol=1e-3, max_passes=2000, newton_tol=1e-6, one_pass=False,
                 cracked=(), backend="auto"):
        self.problem, self.tol, self.max_passes = problem, tol, max_passes
        self.newton_tol, self.one_pass = newton_tol, one_pass
        mesh = problem.mesh
        self.D, self.u_bar = bc.dofs, bc.values
        self.F = np.setdiff1d(np.arange(mesh.n_dofs), self.D)
        self.cracked = np.asarray(cracked, dtype=int)
        self.F_d = np.setdiff1d(np.arange(mesh.n_nodes), self.cracked)
        self.K_u, self.K_d = problem.displacement_assembler(self.F), problem.phase_field_assembler(self.F_d)
        self.finite_strain = problem.split.finite_strain
        self.solver_u = SymmetricSolver(backend, definite=not self.finite_strain)   # A can be indefinite
        self.solver_d = SymmetricSolver(backend)

    def initial_state(self):
        d = np.zeros(self.problem.mesh.n_nodes)
        d[self.cracked] = 1
        return State(0.0, np.zeros(self.problem.mesh.n_dofs), d, np.zeros(self.problem.quad.dV.shape))

    def solve_d(self, K_e, load):
        """K^d d = f^d with d = 1 on the cracked nodes"""
        d = np.zeros(self.problem.mesh.n_nodes)
        d[self.cracked] = 1
        rhs = load - self.problem.phase_field_product(K_e, d)
        d[self.F_d] = self.solver_d.solve(self.K_d.matrix(K_e), rhs[self.F_d])
        return d

    def newton(self, u, response, d, t):
        """One Newton iteration for R(u; d) = 0 with u_D = t u_bar.

        Finite strain: the step is halved until J stays above a tenth of its old value everywhere.
        J > 0 alone is not enough, iterates close to J = 0 get stuck there. After a shortened step
        u_D = t u_bar is not reached yet and the residual is no measure of convergence.
        Returns u, its response, R and the relative residual || R_F || / || R ||.
        """
        p = self.problem
        K_e = p.element_tangent(response, d)
        du = np.zeros_like(u)
        du[self.D] = t * self.u_bar - u[self.D]
        f = p.force(response, d) + self._apply(K_e, du)      # the prescribed increment enters as K_FD du_D
        du[self.F] = self.solver_u.solve(self.K_u.matrix(K_e), -f[self.F])
        s = 1.0
        if self.finite_strain:
            J_min = p.J(u) / 10
            while not np.all(p.J(u + s * du) > J_min):
                s /= 2
                if s < 1e-6:
                    raise StepFailed("J -> 0 along the search direction")
        u = u + s * du
        response = p.evaluate(u)
        R = p.force(response, d)
        scale = np.linalg.norm(R)
        error = np.linalg.norm(R[self.F]) / scale if scale else 0.0
        return u, response, R, error if s == 1 else np.inf

    def _apply(self, K_e, u):
        """K u from the element matrices, for all DOFs"""
        elems = self.problem.mesh.elems
        m = 2 * elems.shape[1]
        u_e = u[element_dofs(elems)].reshape(len(elems), m, 1)
        return assemble_vector(self.problem.mesh, elems, K_e.reshape(len(elems), m, m) @ u_e)

    def step(self, old, t, max_growth=np.inf):
        """One displacement step. Rejected as soon as the surface energy grows by more than max_growth.

        Converged if solving the phase-field equation again changes no nodal value of d by more
        than tol. A residual norm is not used: the history field inside a crack is so large that
        it hides the error at the crack tip.
        """
        p, u, d, error = self.problem, old.u, None, np.inf
        response = p.evaluate(u)
        H, E_old = np.maximum(old.H, response[0][0]), p.surface_energy(old.d)
        for passes in range(1, self.max_passes + 1):
            if d is None or not self.one_pass:
                d_new = self.solve_d(p.phase_field_matrices(H), p.phase_field_load(H))
                change = np.inf if d is None or self.one_pass else np.max(np.abs(d_new - d))
                if p.surface_energy(d_new) - E_old > max_growth:
                    raise StepFailed("crack grows too fast")
                if change <= self.tol and error <= self.newton_tol:
                    return State(t, u, d, H), response, R, passes - 1
                d = d_new
            u, response, R, error = self.newton(u, response, d, t)
            H = np.maximum(old.H, response[0][0])
            if self.one_pass and error <= self.newton_tol:
                return State(t, u, d, H), response, R, passes
        raise StepFailed(f"no convergence in {self.max_passes} passes")

    def run(self, t_end, step, min_step, max_step=None, max_growth=None, growth=1.5, stop=None, snapshots=(),
            verbose=False):
        """Adaptive steps in t, controlled by the growth of the surface energy per step.

        A step with more than max_growth (default 2 l Gc thickness, i.e. a crack growth of about 2 l)
        is rejected and cut to a quarter, down to min_step, where any growth is accepted. The step is
        enlarged below max_growth / 4 and halved above max_growth / 2.

        stop(records) -> True ends the run. For fixed steps set step = min_step = max_step.
        """
        max_step = max_step or step
        p = self.problem
        max_growth = max_growth or 2 * p.l * p.Gc * p.thickness
        old = self.initial_state()
        result = FractureResult(old, [dict(t=0.0, force=0.0, elastic=0.0, surface=0.0, history=0.0, work=0.0,
                                           d_max=old.d.max(), passes=0, step=0.0)])
        E_0 = p.surface_energy(old.d)                  # an initial crack is not counted
        excess = np.zeros_like(old.H)
        targets = [*sorted(snapshots), t_end]
        while old.t < t_end * (1 - 1e-12):
            target = next(s for s in targets if s > old.t * (1 + 1e-12))
            t = target if old.t + step * (1 + 1e-6) >= target else old.t + step
            smallest = t - old.t <= min_step * (1 + 1e-6)
            try:
                new, response, R, passes = self.step(old, t, np.inf if smallest else max_growth)
            except StepFailed as error:
                if smallest:
                    result.state = old
                    raise RunFailed(f"minimum step reached at t = {old.t:.6g}: {error}", result) from error
                result.rejected += 1
                step = max((t - old.t) / 4, min_step)
                continue
            last = result.records[-1]
            force = R[self.D] @ self.u_bar             # work-conjugate to t
            # surface energy that is not paid by elastic energy: int 2 (1 - d) (H - psi_plus) dd dV
            d_old, d_new = p.d_q(old.d), p.d_q(new.d)
            excess_old, excess = excess, 2 * (1 - d_new) * (new.H - response[0][0])
            history = np.sum((excess_old + excess) / 2 * (d_new - d_old) * p.quad.dV)
            result.records.append(dict(
                t=t, force=force, elastic=p.elastic_energy(response, new.d),
                surface=p.surface_energy(new.d) - E_0,
                history=last["history"] + history, work=last["work"] + (force + last["force"]) / 2 * (t - old.t),
                d_max=new.d.max(), passes=passes, step=t - old.t))
            if verbose:
                print("t = {t:.6g}  force = {force:.5g}  d_max = {d_max:.3f}  passes = {passes}".format(
                    **result.records[-1]), flush=True)
            if t in snapshots:
                result.snapshots.append(new)
            grown = result.records[-1]["surface"] - last["surface"]
            if grown < max_growth / 4:
                step = min(growth * step, max_step)
            elif grown > max_growth / 2:
                step = max(step / 2, min_step)
            old = new
            if stop is not None and stop(result.records):
                break
        result.state = old
        return result
