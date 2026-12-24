"""Linear Cook's membrane: E = 1, nu = 1/3, plane stress, thickness 1.

Corners (0,0), (48,44), (48,60), (0,44), clamped at x = 0, uniform shear traction 1/16 on
x = 48 (total load 1). Measured: u_y at the midpoint (48, 52) of the loaded edge.

Reference 23.96 (UNVERIFIED: secondary sources only, a converged FE value, no closed form).
The Enercalc verification manual, case C-04, reports 23.92 / 23.96 for two elements on
64 x 64 meshes and quotes 23.9 as best known result from Bergan & Felippa, CMAME 50 (1985).

The clamped-free corner (0, 44) is singular, u ~ r^alpha with alpha = 0.68, so on uniform
meshes the strain energy converges with order 2 alpha = 1.36 for every element, once the
singular part dominates. This order is known independently of 23.96 and is checked too.
Limits are extrapolated with the observed order.
"""
import sys

import numpy as np
from scipy.optimize import brentq

import _common as common
from fe2d import assembly as asm
from fe2d import mesh as fm
from fe2d.elements import Q4, Q8, T3
from fe2d.io import write_vtu
from fe2d.materials.elastic import LinearElastic
from fe2d.post import element_stresses, richardson, strain_energy
from fe2d.solvers.linear import Dirichlet, solve_linear

REFERENCE = 23.96
MATERIAL = LinearElastic(E=1.0, nu=1 / 3, plane="stress")


def corner_exponent():
    """Smallest exponent alpha of the clamped-free corner with opening angle omega,

        sin^2(alpha omega) = (kappa + 1)^2 / (4 kappa) - alpha^2 sin^2(omega) / kappa,

    kappa = (3 - nu) / (1 + nu) in plane stress (Williams, J. Appl. Mech. 19 (1952) 526-528).
    """
    omega = np.pi / 2 + np.arctan(16 / 48)
    kappa = (3 - MATERIAL.nu) / (1 + MATERIAL.nu)
    return brentq(lambda a: np.sin(a * omega)**2 - (kappa + 1)**2 / (4 * kappa)
                  + a**2 * np.sin(omega)**2 / kappa, 0.3, 0.9)


def solve(element, n, backend="auto"):
    mesh = fm.convert(fm.cook(n), element)
    quad = asm.Quadrature(mesh)
    f = asm.traction(mesh, "right", [0.0, 1 / 16])
    bc = Dirichlet().fix(mesh.node_set("left"), 0).fix(mesh.node_set("left"), 1)
    u, _ = solve_linear(asm.stiffness(mesh, quad, MATERIAL.C), f, bc, backend)
    return mesh, quad, u, f


def study(element, meshes):
    """Rows (n, DOFs, u_y at (48,52), u_y at (48,60), strain energy)."""
    rows = []
    for n in meshes:
        mesh, quad, u, _ = solve(element, n)
        rows.append((n, mesh.n_dofs, u[2 * mesh.node_at([48, 52]) + 1], u[2 * mesh.node_at([48, 60]) + 1],
                     strain_energy(mesh, quad, MATERIAL, u)))
    return np.array(rows)


def main(n_max=128):
    meshes = 2 ** np.arange(1, int(np.log2(n_max)) + 1)
    results, table = {}, []
    for element in (T3, Q4, Q8):
        r = study(element, meshes)
        limit, order = richardson(r[:, 2])
        results[element.name] = r, limit
        print(f"\n{element.name}\n   n     DOFs  u_y(48,52)  u_y(48,60)    energy")
        for n, dofs, mid, corner, energy in r:
            print(f"{int(n):4d} {int(dofs):8d}  {mid:10.4f}  {corner:10.4f}  {energy:8.4f}")
            table.append([element.name, int(n), int(dofs), mid, corner, energy, mid / REFERENCE - 1])
        corner_limit, _ = richardson(r[:, 3])
        energy_limit, energy_order = richardson(r[:, 4])
        print(f"extrapolated: {limit:.4f} (order {order:.2f}), {100 * (limit / REFERENCE - 1):+.3f} % "
              f"from {REFERENCE}; corner (48,60): {corner_limit:.4f}")
        print(f"energy: {energy_limit:.4f}, order {energy_order:.3f} (corner singularity: "
              f"{2 * corner_exponent():.3f})")
    common.save_csv("cook_linear", ["element", "n", "dofs", "uy_48_52", "uy_48_60", "energy",
                                    "rel_error_to_23.96"], table)
    plot(results)
    mesh, quad, u, _ = solve(Q8, 32)
    write_vtu(common.RESULTS / "cook_linear_q8.vtu", mesh, u, element_stresses(mesh, quad, MATERIAL, u))


def plot(results):
    fig, (left, right) = common.figure(1, 2, "Linear Cook's membrane, plane stress")
    left.axhline(REFERENCE, color=common.INK_2, lw=1, ls="--")
    left.annotate(f"reference {REFERENCE} (secondary source)", (2, REFERENCE), xytext=(-4, 10),
                  textcoords="offset points", color=common.INK_2)
    for name, (r, limit) in results.items():
        left.semilogx(r[:, 0], r[:, 2], base=2, label=name, **common.STYLE[name])
        right.loglog(r[:, 0], abs(r[:, 2] / REFERENCE - 1), base=2, label=name, **common.STYLE[name])
    right.set_yscale("log", base=10)
    left.set(xlabel="elements per side", ylabel="$u_y$ at (48, 52)", title="Tip displacement", ylim=(5, 26.5))
    right.set(xlabel="elements per side", ylabel=f"|relative error| to {REFERENCE}",
              title="Relative error")
    right.axhspan(right.get_ylim()[0], 0.005 / REFERENCE, color="#efefef", zorder=0)
    right.annotate("rounding of 23.96", (2, 0.005 / REFERENCE), xytext=(0, -12),
                   textcoords="offset points", color=common.INK_2)
    for ax in (left, right):
        ax.set_xticks(results["Q8"][0][:, 0], [str(int(n)) for n in results["Q8"][0][:, 0]])
    left.legend(loc="lower right")
    common.save_figure(fig, "cook_linear")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
