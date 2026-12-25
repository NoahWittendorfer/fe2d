"""Newton-Raphson with line search and adaptive proportional load steps.

Solve R(u) = f_int(u) - t f_ext = 0 with u_D = t u_bar for the load factor t from 0 to 1.
"""
from dataclasses import dataclass, field

import numpy as np

from ..hyperelastic import InvertedElement
from .linear import solve_sparse


class StepFailed(Exception):
    """The load step did not converge; the caller cuts it back."""


@dataclass
class Result:
    u: np.ndarray
    reactions: np.ndarray                          # R at the Dirichlet DOFs, zero elsewhere
    path: list = field(default_factory=list)       # (t, u) after every converged step
    history: list = field(default_factory=list)    # one dict per Newton iteration
    cutbacks: int = 0


def line_search(problem, u, du, R_0, f, free, eta=0.8, max_evaluations=10):
    """Find s in (0, 1] with |G(s)| <= eta |G(0)|, G(s) = du . R(u + s du).

    G is the slope of the potential along du. The full step is kept if it reduces the slope,
    which it does close to the solution, so quadratic convergence is not affected. Otherwise
    a zero of G is bracketed and located by regula falsi (Illinois variant). s is halved
    first while the trial state has J <= 0. Returns s and R(u + s du).
    """
    def residual(s):
        return problem.force(u + s * du) - f

    s = 1.0
    for _ in range(max_evaluations):
        try:
            R = residual(s)
            break
        except InvertedElement:
            s /= 2
    else:
        raise StepFailed("J <= 0 along the whole search direction")

    G_0, G = du[free] @ R_0[free], du[free] @ R[free]
    s_a, G_a, s_b, G_b = 0.0, G_0, s, G
    for _ in range(max_evaluations):
        if abs(G) <= eta * abs(G_0) or G_a * G_b > 0:   # good enough, or no zero in between
            break
        s = (s_a * G_b - s_b * G_a) / (G_b - G_a)
        try:
            R = residual(s)
        except InvertedElement as error:                # J > 0 at both ends does not exclude J <= 0 in between
            raise StepFailed("J <= 0 inside the search interval") from error
        G = du[free] @ R[free]
        if G * G_b < 0:
            s_a, G_a = s_b, G_b
        else:
            G_a /= 2
        s_b, G_b = s, G
    return s, R


def newton_step(problem, u, t, f_ext, bc, tol, atol, max_iterations, use_line_search, backend):
    """One load step from the converged state u to the load factor t. Returns u, R, records.

    The first iteration carries the whole increment of the prescribed displacements and is
    taken in full. Converged if ||R_F|| <= tol max(||t f_ext||, ||f_int||) + atol.
    """
    D = bc.dofs
    free = np.setdiff1d(np.arange(len(u)), D)
    f = t * f_ext
    try:
        R = problem.force(u) - f
    except InvertedElement as error:
        raise StepFailed("inadmissible initial state") from error
    records = []
    for iteration in range(1, max_iterations + 1):
        du = np.zeros_like(u)
        du[D] = t * bc.values - u[D]
        K_F = problem.tangent(u)[free]
        du[free] = solve_sparse(K_F[:, free], -(R[free] + K_F[:, D] @ du[D]), backend)
        if not np.all(np.isfinite(du)):
            raise StepFailed("singular tangent")
        if iteration > 1 and use_line_search:
            s, R = line_search(problem, u, du, R, f, free)
        else:
            s = 1.0
            try:
                R = problem.force(u + du) - f
            except InvertedElement as error:
                raise StepFailed("J <= 0") from error
        u = u + s * du
        norm = np.linalg.norm(R[free])
        scale = max(np.linalg.norm(f), np.linalg.norm(R + f))
        records.append({"t": t, "iteration": iteration, "residual": norm,
                        "relative": norm / scale if scale else 0.0,
                        "increment": np.linalg.norm(s * du), "s": s})
        if norm <= tol * scale + atol:
            return u, R, records
    raise StepFailed(f"no convergence in {max_iterations} iterations")


def solve_nonlinear(problem, f_ext, bc, step=0.1, max_step=1.0, min_step=1e-6, tol=1e-9, atol=0.0,
                    max_iterations=15, use_line_search=True, backend="auto", stops=()):
    """Adaptive load stepping: halve a failed step, enlarge by 1.5 after at most 6 iterations.

    `stops` are load factors in (0, 1) that are hit exactly, for output.
    """
    stops = [*sorted(stops), 1.0]
    u, t = np.zeros(len(f_ext)), 0.0
    result = Result(u, np.zeros_like(u), [(0.0, u)])
    while t < 1:
        target = next(s for s in stops if s > t)
        t_new = target if t + step >= target - 1e-12 else t + step
        try:
            u, R, records = newton_step(problem, u, t_new, f_ext, bc, tol, atol, max_iterations,
                                        use_line_search, backend)
        except StepFailed as error:
            result.cutbacks += 1
            step = (t_new - t) / 2                      # t_new - t may be shorter than step
            if step < min_step:
                raise RuntimeError(f"load step below {min_step} at t = {t:.6f}: {error}") from error
            continue
        t = t_new
        result.path.append((t, u))
        result.history += records
        if len(records) <= 6:
            step = min(1.5 * step, max_step)
    result.u = u
    result.reactions[bc.dofs] = R[bc.dofs]
    return result
