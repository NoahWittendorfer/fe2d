"""Manufactured solution for plane-strain linear elasticity on the unit square.

u_1 = sin(pi x) cos(pi y),  u_2 = exp(x) sin(pi y / 2)
b   = -div sigma = -(mu Laplace(u) + (lambda + mu) grad(div u))

The field is not a polynomial and not divergence-free, so all material terms contribute.
Theory: L2 order p + 1, H1-seminorm order p (p = 1 for T3/Q4, p = 2 for Q8). For Q8 this
needs asymptotically parallelogram elements; on congruent trapezoids the orders drop to
2 and 1 (Arnold, Boffi & Falk, Math. Comp. 71 (2002) 909-922).
"""
import numpy as np

import _common as common
from fe2d import assembly as asm
from fe2d import mesh as fm
from fe2d.elements import Q4, Q8, T3
from fe2d.materials.elastic import LinearElastic
from fe2d.post import error_norms, orders
from fe2d.solvers.linear import Dirichlet, solve_linear

PI = np.pi
MATERIAL = LinearElastic(E=1.0, nu=0.3, plane="strain")


def u_exact(X):
    x, y = X[..., 0], X[..., 1]
    return np.stack([np.sin(PI * x) * np.cos(PI * y), np.exp(x) * np.sin(PI * y / 2)], axis=-1)


def grad_exact(X):
    """H_iJ = du_i/dX_J"""
    x, y = X[..., 0], X[..., 1]
    H11, H12 = PI * np.cos(PI * x) * np.cos(PI * y), -PI * np.sin(PI * x) * np.sin(PI * y)
    H21, H22 = np.exp(x) * np.sin(PI * y / 2), PI / 2 * np.exp(x) * np.cos(PI * y / 2)
    return np.stack([np.stack([H11, H12], -1), np.stack([H21, H22], -1)], -2)


def body_force(X):
    x, y = X[..., 0], X[..., 1]
    u1, u2 = np.moveaxis(u_exact(X), -1, 0)
    laplace = np.stack([-2 * PI**2 * u1, (1 - PI**2 / 4) * u2], -1)
    grad_div = np.stack([-PI**2 * u1 + PI / 2 * np.exp(x) * np.cos(PI * y / 2),
                         -PI**2 * np.cos(PI * x) * np.sin(PI * y) - PI**2 / 4 * u2], -1)
    return -(MATERIAL.mu * laplace + (MATERIAL.lam + MATERIAL.mu) * grad_div)


def solve(mesh, dirichlet=("left", "right", "bottom", "top")):
    """Exact u on the edges in `dirichlet`, exact tractions sigma n on the others."""
    f = asm.body_force(mesh, asm.Quadrature(mesh, mesh.element.n_accurate), body_force)
    for name in set(mesh.edges) - set(dirichlet):
        f += asm.traction(mesh, name,
                          lambda X, n: np.einsum("...ij,...j->...i", MATERIAL.response(grad_exact(X))[0], n))
    bc = Dirichlet()
    for name in dirichlet:
        nodes = mesh.node_set(name)
        values = u_exact(mesh.nodes[nodes])
        bc.fix(nodes, 0, values[:, 0]).fix(nodes, 1, values[:, 1])
    quad = asm.Quadrature(mesh)
    u, _ = solve_linear(asm.stiffness(mesh, quad, MATERIAL.C), f, bc)
    return u


def subdivided(levels, start=2):
    """Distorted coarse mesh, repeatedly subdivided: asymptotically parallelograms."""
    mesh = fm.distorted_square(start, amplitude=0.4, seed=1)
    for _ in range(levels):
        mesh = fm.subdivide(mesh)
        yield 2 * start, mesh
        start *= 2


def family(name, n_max):
    """(n, Q4 mesh) with n = 4, 8, ..., n_max elements per side."""
    if name == "subdivided":
        return list(subdivided(int(np.log2(n_max)) - 1))
    make = {"squares": lambda n: fm.rectangle(n, n), "trapezoids": fm.trapezoid_square}[name]
    return [(n, make(n)) for n in 2 ** np.arange(2, int(np.log2(n_max)) + 1)]


def convergence(element, mesh_family, n_max, **kwargs):
    """Rows (n, h, L2 error, H1 error)."""
    rows = []
    for n, q4 in family(mesh_family, n_max):
        mesh = fm.convert(q4, element)
        rows.append((n, 1 / n, *error_norms(mesh, solve(mesh, **kwargs), u_exact, grad_exact)))
    return np.array(rows)


CASES = [(T3, "subdivided"), (Q4, "subdivided"), (Q8, "subdivided"), (Q8, "trapezoids")]


def main(n_max=128):
    table, results = [], {}
    for element, name in CASES:
        r = convergence(element, name, n_max)
        results[element.name, name] = r
        p_L2, p_H1 = orders(r[:, 1], r[:, 2]), orders(r[:, 1], r[:, 3])
        print(f"\n{element.name}, {name}\n   n     L2 error  order     H1 error  order")
        for i, (n, h, e0, e1) in enumerate(r):
            o0, o1 = (p_L2[i - 1], p_H1[i - 1]) if i else (np.nan, np.nan)
            print(f"{int(n):4d}   {e0:.3e}  {o0:5.2f}    {e1:.3e}  {o1:5.2f}")
            table.append([element.name, name, int(n), h, e0, o0, e1, o1])
    common.save_csv("mms", ["element", "mesh", "n", "h", "L2_error", "L2_order", "H1_error", "H1_order"], table)
    plot(results)


def plot(results):
    fig, axes = common.figure(1, 2, "Manufactured solution: Q8 loses one order on trapezoids")
    for ax, col, title in zip(axes, (2, 3), ("L2 error", "H1-seminorm error")):
        for (element, name), r in results.items():
            style = common.STYLE[element]
            dashed = name == "trapezoids"
            ax.loglog(r[:, 1], r[:, col], ls="--" if dashed else "-", color=style["color"], marker=style["marker"],
                      mfc=common.SURFACE if dashed else style["color"],
                      label=f"{element}, {'trapezoids' if dashed else 'subdivided mesh'}")
            p = orders(r[:, 1], r[:, col])[-1]
            ax.annotate(f"{p:.2f}", (r[-1, 1], r[-1, col]), xytext=(-8, {"T3": 5, "Q4": -5}.get(element, 0)), textcoords="offset points",
                        ha="right", va="center", color=common.INK)
        ax.set(xlabel="h (side length = 1)", ylabel=title, title=f"{title}, order on the finest pair")
        ax.set_xlim(left=r[-1, 1] / 1.7)
    axes[0].legend(loc="lower right")
    common.save_figure(fig, "mms")


if __name__ == "__main__":
    main()
