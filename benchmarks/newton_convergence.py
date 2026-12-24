"""Quadratic convergence of Newton's method and homogeneous simple shear.

Newton: Cook's membrane, 16 x 16 elements, the full load in one step, for the standard Q4
element (nu = 0.3) and the F-bar element (split material, nu = 0.499, unsymmetric tangent).
For comparison F-bar with an inconsistent tangent that omits the term from the element centre.
The iteration stops at the default tolerance 1e-9.

Quadratic convergence means r_n+1 <= C r_n^2 with bounded C, r the relative residual. The table
lists C_n = r_n+1 / r_n^2. For linear convergence C_n grows like 1 / r_n. C is not constant,
because soft bending and stiff volumetric residuals mix in one norm. Round-off limits r to about
1e-11 for nu = 0.499, so C is only evaluated down to r = 1e-10.

Simple shear: u = gamma X_2 e_1 on the boundary of a distorted Q4 mesh.
Exact Cauchy stress: sigma_12 = mu gamma, sigma_11 = mu gamma^2, sigma_22 = 0.
"""
import numpy as np

import _common as common
from fe2d import assembly as asm
from fe2d import mesh as fm
from fe2d.assembly import element_stiffness
from fe2d.hyperelastic import FBar, TotalLagrangian
from fe2d.materials.neo_hookean import NeoHookean, NeoHookeanSplit, cauchy_stress
from fe2d.solvers.linear import Dirichlet, solve_sparse
from fe2d.solvers.newton import solve_nonlinear

E = 240.0


def lame(nu):
    mu = E / (2 * (1 + nu))
    return mu, 2 * mu * nu / (1 - 2 * nu)


class InconsistentFBar(FBar):
    """F-bar residual with K = int N_a,J A_bar N_b,L dV only."""

    def element_tangent(self, u_e):
        F_bar, _ = self.stress_strain(u_e)
        return element_stiffness(self.quad, self.material.response(F_bar)[1])


def cook_problem(formulation, material, f=2.0):
    mesh = fm.cook(16)
    left = mesh.node_set("left")
    return (formulation(mesh, material), asm.traction(mesh, "right", [0.0, f]),
            Dirichlet().fix(left, 0).fix(left, 1))


def full_newton_steps(problem, f, bc, iterations):
    """Relative residuals of plain Newton steps, without a convergence test."""
    u, r = np.zeros(len(f)), []
    free = np.setdiff1d(np.arange(len(f)), bc.dofs)
    R = -f
    for _ in range(iterations):
        u[free] -= solve_sparse(problem.tangent(u)[free][:, free], R[free])
        R = problem.force(u) - f
        r.append(np.linalg.norm(R[free]) / max(np.linalg.norm(f), np.linalg.norm(R + f)))
    return np.array(r)


def quadratic_constants(r, floor=1e-10):
    """C_n = r_n+1 / r_n^2, nan at the start and below the round-off floor."""
    C = np.full(len(r), np.nan)
    C[1:] = np.where(r[1:] > floor, r[1:] / r[:-1]**2, np.nan)
    return C


def shear_stresses(gamma, mu, lam):
    """Cauchy stress in all quadrature points of a distorted mesh, shape (points, 2, 2)."""
    mesh = fm.distorted_square(4, amplitude=0.3)
    problem = TotalLagrangian(mesh, NeoHookean(mu, lam))
    nodes = mesh.boundary_nodes()
    bc = Dirichlet().fix(nodes, 0, gamma * mesh.nodes[nodes, 1]).fix(nodes, 1)
    result = solve_nonlinear(problem, np.zeros(mesh.n_dofs), bc, step=0.5, tol=1e-12)
    F, P = problem.stress_strain(problem._gather(result.u))
    return cauchy_stress(F, P).reshape(-1, 2, 2)


def main():
    mu, lam = lame(0.499)
    split = NeoHookeanSplit(mu, lam + 2 * mu / 3)
    cases = {"Q4, ν = 0.3": cook_problem(TotalLagrangian, NeoHookean(*lame(0.3))),
             "F-bar, ν = 0.499": cook_problem(FBar, split)}
    table, histories = [], {}
    for name, problem in cases.items():
        result = solve_nonlinear(*problem, step=1.0)
        assert result.cutbacks == 0
        r = np.array([rec["relative"] for rec in result.history])
        histories[name] = r
        print(f"\n{name}\n it   ||R||       ||R||/||f||     C_n    ||du||      s")
        for rec, C in zip(result.history, quadratic_constants(r)):
            print(f"{rec['iteration']:3d}  {rec['residual']:.3e}   {rec['relative']:.3e}   {C:8.2g}"
                  f"  {rec['increment']:.2e}  {rec['s']:.3f}")
            table.append([name, rec["iteration"], rec["residual"], rec["relative"], C, rec["increment"], rec["s"]])
    name = "F-bar, inconsistent tangent"
    histories[name] = full_newton_steps(*cook_problem(InconsistentFBar, split), 15)
    print(f"\n{name}, relative residual after 1, 5, 10, 15 iterations: "
          + ", ".join(f"{histories[name][i]:.1e}" for i in (0, 4, 9, 14)))
    table += [[name, i + 1, np.nan, r, np.nan, np.nan, 1.0] for i, r in enumerate(histories[name].tolist())]
    common.save_csv("newton_convergence", ["case", "iteration", "residual", "relative", "C", "increment", "s"], table)

    mu, lam = lame(0.3)
    gammas = np.linspace(0, 1, 11)
    sigma = np.array([shear_stresses(g, mu, lam) for g in gammas]) / mu
    exact = np.zeros((len(gammas), 1, 2, 2))
    exact[:, 0, 0, 1] = exact[:, 0, 1, 0] = gammas
    exact[:, 0, 0, 0] = gammas**2
    print(f"\nsimple shear, gamma <= 1: largest stress error / mu = {abs(sigma - exact).max():.1e}")
    common.save_csv("simple_shear", ["gamma", "sigma_12/mu", "sigma_11/mu", "sigma_22/mu", "max_error/mu"],
                    [[float(g), *map(float, (s[:, 0, 1].mean(), s[:, 0, 0].mean(), s[:, 1, 1].mean(),
                                             abs(s - x).max()))] for g, s, x in zip(gammas, sigma, exact)])
    plot(histories, gammas, sigma)


def plot(histories, gammas, sigma):
    fig, (left, right) = common.figure(1, 2, "Newton convergence and simple shear")
    for (name, r), color, marker in zip(histories.items(), common.SERIES, "soD"):
        left.semilogy(np.arange(1, len(r) + 1), r, marker=marker, color=color, label=name)
    left.set(xlabel="iteration", ylabel="relative residual", title="Full load in one step")
    left.xaxis.get_major_locator().set_params(integer=True)
    left.legend(loc="center right")
    fine = np.linspace(0, 1, 100)
    for (i, j), exact, name, color, marker in (((0, 1), fine, r"$\sigma_{12}$", common.SERIES[0], "o"),
                                               ((0, 0), fine**2, r"$\sigma_{11}$", common.SERIES[1], "s"),
                                               ((1, 1), 0 * fine, r"$\sigma_{22}$", common.SERIES[2], "D")):
        right.plot(fine, exact, color=common.INK_2, lw=1, label="exact" if (i, j) == (0, 1) else None)
        right.plot(gammas, sigma[:, :, i, j].mean(axis=1), marker, color=color, label=name)
    right.set(xlabel=r"shear $\gamma$", ylabel=r"Cauchy stress / $\mu$", title="Simple shear on a distorted mesh")
    right.legend(loc="upper left")
    common.save_figure(fig, "newton_convergence")


if __name__ == "__main__":
    main()
