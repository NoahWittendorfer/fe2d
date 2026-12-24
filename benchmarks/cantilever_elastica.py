"""Large-deflection cantilever with a dead vertical end load, compared with the elastica.

Neo-Hookean, nu = 0 (lambda = 0, mu = E / 2), plane strain, L = 1. Total load P with
P L^2 / (E I) = 1 and 10, I = h^3 / 12, applied as a uniform shear traction on the end face.
Q8 elements, one through the height. u and v are the tip displacements of the midline.

Reference: theta'' = -k cos(theta), theta(0) = 0, theta'(1) = 0 with k = P L^2 / (E I),
v / L = int sin(theta) ds, 1 - u / L = int cos(theta) ds, solved here to 1e-10. The solution
goes back to Bisshopp & Drucker, Quart. Appl. Math. 3 (1945) 272-275.

The elastica is inextensible, shear-rigid and linear in the curvature. The 2D solid is not, so
the difference is a model error of order (h / L)^2, not a discretisation error.
"""
import numpy as np
from scipy.integrate import solve_bvp

import _common as common
from fe2d import assembly as asm
from fe2d import mesh as fm
from fe2d.hyperelastic import TotalLagrangian
from fe2d.materials.neo_hookean import NeoHookean
from fe2d.post import orders
from fe2d.solvers.linear import Dirichlet
from fe2d.solvers.newton import solve_nonlinear

E = 1.0
K_LOADS = (1.0, 10.0)


def elastica(k, points=1):
    """(u/L, v/L) at the tip; with points > 1 also the deformed axis x(s), y(s)."""
    s = np.linspace(0, 1, 201)
    y = np.zeros((2, s.size))
    for k_i in np.linspace(0, k, int(np.ceil(k)) + 1)[1:]:      # continuation from the straight beam
        sol = solve_bvp(lambda s, y: np.stack([y[1], -k_i * np.cos(y[0])]),
                        lambda a, b: np.array([a[0], b[1]]), s, y, tol=1e-10, max_nodes=100_000)
        assert sol.success, sol.message
        s, y = sol.x, sol.y
    xi, w = np.polynomial.legendre.leggauss(60)

    def integral(f, end):
        return end / 2 * np.sum(w * f(sol.sol(end * (xi + 1) / 2)[0]))

    ends = [1.0] if points == 1 else np.linspace(0, 1, points)
    x = np.array([integral(np.cos, e) for e in ends])
    y = np.array([integral(np.sin, e) for e in ends])
    return (1 - x[0], y[0]) if points == 1 else (x, y)


def solve(k, slenderness, n_elements):
    """FE solution for L / h = slenderness. Returns mesh, result and (u, v) at the tip."""
    h = 1 / slenderness
    mesh = fm.to_q8(fm.rectangle(n_elements, 1, 1.0, h))
    problem = TotalLagrangian(mesh, NeoHookean(mu=E / 2, lam=0.0))
    P = k * E * h**3 / 12
    left = mesh.node_set("left")
    bc = Dirichlet().fix(left, 0).fix(left, 1)
    result = solve_nonlinear(problem, asm.traction(mesh, "right", [0.0, P / h]), bc, step=0.1)
    tip = mesh.node_at([1.0, h / 2])
    return mesh, result, (-result.u[2 * tip], result.u[2 * tip + 1])


def main():
    slenderness, n = np.array([10, 20, 40, 80]), 160
    table, errors, shapes = [], {}, {}
    for k in K_LOADS:
        exact = elastica(k)
        print(f"\nP L^2/(E I) = {k:g}: elastica u/L = {exact[0]:.5f}, v/L = {exact[1]:.5f}")
        print("  L/h     u/L      error     v/L      error   iterations  cutbacks")
        rows = []
        for ratio in slenderness:
            mesh, result, tip = solve(k, ratio, n)
            e = np.array(tip) / exact - 1
            rows.append(e)
            table.append([k, int(ratio), n, *tip, *exact, *e])
            print(f"{ratio:5d}  {tip[0]:.5f}  {e[0]:+.2e}  {tip[1]:.5f}  {e[1]:+.2e}"
                  f"  {len(result.history):6d}  {result.cutbacks:8d}")
        errors[k] = np.array(rows)
        shapes[k] = mesh, result.u
        print("  order in h/L (finest pair): u %.2f, v %.2f"
              % tuple(orders(1 / slenderness, abs(errors[k][:, i]))[-1] for i in (0, 1)))
        print(f"  mesh check, L/h = 80: change of (u, v) from {n} to {2 * n} elements:",
              " ".join(f"{a / b - 1:+.1e}" for a, b in zip(solve(k, 80, 2 * n)[2], tip)))
    common.save_csv("cantilever_elastica", ["k", "L_over_h", "n_elements", "u_L", "v_L", "u_L_ref", "v_L_ref",
                                            "rel_error_u", "rel_error_v"], table)
    plot(slenderness, errors, shapes)


def plot(slenderness, errors, shapes):
    fig, (left, right) = common.figure(1, 2, "Cantilever with end load against the elastica")
    for (k, (mesh, u)), color in zip(shapes.items(), common.SERIES):
        x, y = elastica(k, 60)
        left.plot(x, y, color=common.INK_2, lw=1.2, label="elastica" if k == K_LOADS[0] else None)
        h = mesh.nodes[:, 1].max()
        axis = np.flatnonzero(abs(mesh.nodes[:, 1] - h / 2) < 1e-12)
        axis = axis[np.argsort(mesh.nodes[axis, 0])][::16]
        points = (mesh.nodes + u.reshape(-1, 2))[axis] - [0, h / 2]
        left.plot(*points.T, "o", color=color, ms=5, label=f"Q8, $PL^2/EI$ = {k:g}")
        for i, name, marker, ls in ((0, "u", "o", "-"), (1, "v", "s", "--")):
            right.loglog(slenderness, abs(errors[k][:, i]), ls=ls, marker=marker, color=color,
                         label=f"{name}, $PL^2/EI$ = {k:g}")
    guide = abs(errors[K_LOADS[1]][0, 1]) / 6 * (slenderness[0] / slenderness)**2.0
    right.loglog(slenderness, guide, color=common.INK_2, lw=1, ls=":", label="slope $(h/L)^2$")
    left.set(xlabel="x / L", ylabel="y / L", title="Deformed midline, L/h = 80", aspect="equal")
    right.set(xlabel="slenderness L / h", ylabel="|relative difference|", title="Model difference at the tip")
    right.set_xticks(slenderness, [str(s) for s in slenderness])
    right.minorticks_off()
    left.legend(loc="upper left")
    right.legend(loc="lower left")
    common.save_figure(fig, "cantilever_elastica")


if __name__ == "__main__":
    main()
