"""Nearly incompressible finite-strain Cook's membrane, plane strain: locking of Q4 vs F-bar.

Corners (0,0), (48,44), (48,60), (0,44) mm, clamped at x = 0, dead shear traction f per
undeformed area on x = 48. Measured: u_y at the top corner (48, 60).

Study 1, class NeoHookean (energy of the project specification):
    mu = 80.194, lambda = 400889.8 N/mm^2, f = 8, 16, 24, 32 N/mm^2.
    Reference: Neunteufel, Pechstein & Schoeberl, "Three-field mixed finite element methods
    for nonlinear elasticity", arXiv:2009.03928, tables 5.2 and 5.3, FC-based method on
    32 x 32 elements. Their methods differ from each other by up to 0.4 %.
    The paper prints lambda = 40 889.8. tests/test_cook_nonlinear.py shows that their standard
    Q2 results are only reproduced with 400 889.8, so a digit is missing in print.

Study 2, class NeoHookeanSplit:
    E = 240.565, nu = 0.499, f = 100/16 N/mm^2.
    Reference: OpenGeoSys benchmark "Cook's membrane, F-bar" (setup after de Souza Neto et al.,
    IJSS 33 (1996) 3277-3296, not read), files CooksMembrane.prj and CooksMembraneFbar.py.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import _common as common
from fe2d import assembly as asm
from fe2d import mesh as fm
from fe2d.elements import Q4, Q8
from fe2d.hyperelastic import FBar, TotalLagrangian
from fe2d.materials.neo_hookean import NeoHookean, NeoHookeanSplit
from fe2d.post import richardson
from fe2d.solvers.linear import Dirichlet
from fe2d.solvers.newton import solve_nonlinear

MU, LAM = 80.194, 400889.8
LOADS = np.array([8.0, 16.0, 24.0, 32.0])
REFERENCE = np.array([8.506, 14.204, 18.265, 21.531])
METHODS = {"Q4": (TotalLagrangian, Q4), "Q4 F-bar": (FBar, Q4), "Q8": (TotalLagrangian, Q8)}
STYLES = {"Q4": {"color": "#f47230", "marker": "s"}, "Q4 F-bar": {"color": "#257de0", "marker": "o"},
          "Q8": {"color": "#00b894", "marker": "D"}}

E_OGS, NU_OGS = 240.565, 0.499
OGS_N = np.array([4, 10, 15, 20, 25, 30])
OGS_FBAR = np.array([6.14138, 6.74628, 6.82418, 6.85894, 6.87313, 6.89141])
OGS_STANDARD = np.array([2.28672, 2.84069, 3.37458, 3.88120, 4.24293, 4.70276])


def tip_displacements(formulation, element, material, n, loads, n_points=None):
    """u_y at (48, 60) for each traction in `loads` (increasing), computed in one run."""
    loads = np.asarray(loads, float)
    mesh = fm.convert(fm.cook(n), element)
    problem = formulation(mesh, material, n_points)
    left = mesh.node_set("left")
    result = solve_nonlinear(problem, asm.traction(mesh, "right", [0.0, loads[-1]]),
                             Dirichlet().fix(left, 0).fix(left, 1), step=0.1, stops=loads[:-1] / loads[-1])
    path, tip = dict(result.path), 2 * mesh.node_at([48, 60]) + 1
    return np.array([path[t][tip] for t in [*(loads[:-1] / loads[-1]), 1.0]])


def study_1(name, n):
    formulation, element = METHODS[name]
    return tip_displacements(formulation, element, NeoHookean(MU, LAM), n, LOADS)


def study_2(n):
    """Standard Q4 (3 x 3 points as in OpenGeoSys) and F-bar."""
    material = NeoHookeanSplit(E_OGS / (2 * (1 + NU_OGS)), E_OGS / (3 * (1 - 2 * NU_OGS)))
    return [tip_displacements(form, Q4, material, n, [6.25], 3)[0] for form in (TotalLagrangian, FBar)]


def main():
    cases = [("Q4 F-bar", 64), ("Q8", 32), ("Q4", 64), ("Q4 F-bar", 32), ("Q4", 32), ("Q8", 16),
             *[(name, n) for name in METHODS for n in (2, 4, 8)], ("Q4 F-bar", 16), ("Q4", 16)]
    with ProcessPoolExecutor(4) as pool:
        runs = {case: pool.submit(study_1, *case) for case in cases}
        ogs = list(pool.map(study_2, OGS_N.tolist()))
        results = {case: run.result() for case, run in runs.items()}

    table = []
    for name in METHODS:
        print(f"\n{name}: u_y(48,60) in mm\n   n" + "".join(f"   f = {f:<4g} error " for f in LOADS))
        for n in sorted(n for m, n in results if m == name):
            u = results[name, n]
            table += [[name, n, f, v, r, v / r - 1] for f, v, r in zip(LOADS, u, REFERENCE)]
            print(f"{n:4d}" + "".join(f"  {v:7.3f} {100 * (v / r - 1):+6.1f} %" for v, r in zip(u, REFERENCE)))
        if name == "Q4 F-bar":
            limits = [richardson([results[name, n][i] for n in (16, 32, 64)])[0] for i in range(len(LOADS))]
            print("  oo" + "".join(f"  {v:7.3f} {100 * (v / r - 1):+6.2f} %" for v, r in zip(limits, REFERENCE)))
            table += [[name, "extrapolated", f, v, r, v / r - 1] for f, v, r in zip(LOADS, limits, REFERENCE)]
    print("ref." + "".join(f"  {r:7.3f}         " for r in REFERENCE))
    common.save_csv("cook_nonlinear", ["element", "n", "f", "u_y", "reference", "rel_error"], table)

    ogs = np.array(ogs)
    print("\nOpenGeoSys setup\n   n  standard      OGS    diff     F-bar      OGS    diff")
    rows = np.column_stack([OGS_N, ogs[:, 0], OGS_STANDARD, ogs[:, 0] / OGS_STANDARD - 1,
                            ogs[:, 1], OGS_FBAR, ogs[:, 1] / OGS_FBAR - 1])
    for r in rows:
        print(f"{int(r[0]):4d}  {r[1]:8.4f} {r[2]:8.4f} {100 * r[3]:+6.2f} %  {r[4]:7.4f}  {r[5]:7.4f} {100 * r[6]:+6.2f} %")
    common.save_csv("cook_nonlinear_ogs", ["n", "standard", "standard_ogs", "rel_diff_standard", "fbar", "fbar_ogs",
                                           "rel_diff_fbar"], [[int(r[0]), *map(float, r[1:])] for r in rows])
    plot(results, ogs)


def plot(results, ogs):
    fig, axes = common.figure(1, 3, "Nearly incompressible Cook's membrane: Q4 locks, F-bar does not")
    for name in METHODS:
        n = np.array(sorted(n for m, n in results if m == name))
        u = np.array([results[name, i][-1] for i in n])
        axes[0].semilogx(n, u, base=2, label=name, **STYLES[name])
        axes[1].loglog(n, 100 * abs(u / REFERENCE[-1] - 1), base=2, label=name, **STYLES[name])
    axes[0].axhline(REFERENCE[-1], color=common.INK_2, lw=1, ls="--")
    axes[0].annotate("Neunteufel et al., 32 x 32", (2, REFERENCE[-1]), xytext=(-4, 5),
                     textcoords="offset points", color=common.INK_2)
    axes[0].set(title="f = 32 N/mm², λ/μ = 5000", ylabel="$u_y$ at (48, 60) [mm]", ylim=(0, 24.5))
    axes[1].axhspan(0.05, 0.4, color="#efefef", zorder=0)
    axes[1].annotate("spread between the reference methods", (2, 0.4), xytext=(0, -12),
                     textcoords="offset points", color=common.INK_2)
    axes[1].set_yscale("log", base=10)
    axes[1].set(title="Error for f = 32 N/mm²", ylabel="|relative error| [%]", ylim=(0.05, 200))
    for ax in axes[:2]:
        ax.set_xticks([2, 4, 8, 16, 32, 64], ["2", "4", "8", "16", "32", "64"])
    axes[2].plot(OGS_N, OGS_STANDARD, "x", color=common.INK, ms=8, mew=1.5, zorder=3, label="OpenGeoSys")
    axes[2].plot(OGS_N, OGS_FBAR, "x", color=common.INK, ms=8, mew=1.5, zorder=3)
    axes[2].plot(OGS_N, ogs[:, 0], label="Q4", **STYLES["Q4"])
    axes[2].plot(OGS_N, ogs[:, 1], label="Q4 F-bar", **STYLES["Q4 F-bar"])
    axes[2].set(title="OpenGeoSys setup, f = 6.25 N/mm²", ylabel="$u_y$ at (48, 60) [mm]", ylim=(0, 8))
    for ax in axes:
        ax.set_xlabel("elements per side")
    axes[0].legend(loc="lower right")
    axes[2].legend(loc="lower right")
    common.save_figure(fig, "cook_nonlinear")


if __name__ == "__main__":
    main()
