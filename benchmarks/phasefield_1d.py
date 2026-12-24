"""One-dimensional checks of the AT2 phase-field model (dimensionless: E = Gc = l = 1, nu = 0).

1. Homogeneous bar: d = 2 H / (2 H + Gc/l) with H = E eps^2 / 2, stress sigma = g(d) E eps.
   Peak: d = 1/4, sigma_c = 9/16 sqrt(E Gc / (3 l)), eps_c = sqrt(Gc / (3 l E)).
2. Fully developed crack: d = exp(-|x|/l), surface energy Gc per unit area. Discretely
       one node with d = 1:         Gc (1 + O(h^2 / l^2))
       one element with d = 1:      Gc (1 + h/(2 l) + O(h^2 / l^2))
   A crack that forms by itself localises in one element, hence Gc_num = Gc (1 + h/(2 l)).
3. Energy balance of the homogeneous bar: external work = elastic + surface energy.
"""
import numpy as np

import _common as common
from fe2d import mesh as fm
from fe2d.materials.split import SPLITS
from fe2d.phasefield import PhaseFieldFracture
from fe2d.solvers.linear import Dirichlet
from fe2d.solvers.staggered import StaggeredSolver

E = GC = L = 1.0
STRESS_PEAK, STRAIN_PEAK = 9 / 16 * np.sqrt(E * GC / (3 * L)), np.sqrt(GC / (3 * L * E))


def homogeneous_bar(split="none", steps=200, tol=1e-8, strain_end=2.0):
    """Bar of unit length and unit cross-section, 4 x 1 elements, strained to strain_end."""
    mesh = fm.rectangle(4, 1)
    problem = PhaseFieldFracture(mesh, SPLITS[split](0.0, E / 2), GC, L, k=0.0)
    left, right = mesh.node_set("left"), mesh.node_set("right")
    bc = Dirichlet().fix(left, 0).fix(right, 0, 1.0).fix(mesh.node_at([0, 0]), 1)
    step = strain_end / steps
    solver = StaggeredSolver(problem, bc, tol=tol)
    return solver.run(strain_end, step, step, step)


def exact_bar(strain):
    d = E * strain**2 / (E * strain**2 + GC / L)
    return d, (1 - d)**2 * E * strain


def crack_profile(h_over_l, representation, length=20.0):
    """Bar of about [-10 l, 10 l] with an initial crack at x = 0. Returns x, d and the surface energy."""
    n = round(length / h_over_l)
    n += (n % 2) != (representation == "element")         # node or element centre at x = 0
    length = n * h_over_l
    mesh = fm.rectangle(n, 1, length, 1.0)
    mesh.nodes[:, 0] -= length / 2
    half = 1e-9 if representation == "node" else 0.5 * length / n + 1e-9
    cracked = np.flatnonzero(abs(mesh.nodes[:, 0]) <= half)
    problem = PhaseFieldFracture(mesh, SPLITS["none"](0.0, E / 2), GC, L)
    solver = StaggeredSolver(problem, Dirichlet().fix(np.arange(mesh.n_nodes), 0), cracked=cracked)
    no_load = np.zeros(problem.quad.dV.shape)
    d = solver.solve_d(problem.phase_field_matrices(no_load), problem.phase_field_load(no_load))
    bottom = mesh.node_set("bottom")
    order = bottom[np.argsort(mesh.nodes[bottom, 0])]
    return mesh.nodes[order, 0], d[order], problem.surface_energy(d)


def main():
    result = homogeneous_bar()
    strain, stress, d = result["t"], result["force"], result["d_max"]
    d_exact, stress_exact = exact_bar(strain)
    i = np.argmax(stress)
    gap = result["work"] - result["elastic"] - result["surface"]
    print(f"bar: max |d - d_exact| = {abs(d - d_exact).max():.1e}, max |sigma error| = {abs(stress - stress_exact).max():.1e}")
    print(f"peak stress {stress[i]:.6f}, exact {STRESS_PEAK:.6f} ({stress[i] / STRESS_PEAK - 1:+.1e}),"
          f" at strain {strain[i]:.3f} (exact {STRAIN_PEAK:.4f}), d = {d[i]:.4f} (exact 0.25)")
    print(f"energy balance: largest |work - elastic - surface| / work_end = {abs(gap).max() / result['work'][-1]:.1e}")
    common.save_csv("phasefield_bar", ["strain", "stress", "stress_exact", "d", "d_exact", "work", "elastic", "surface"],
                    np.column_stack([strain, stress, stress_exact, d, d_exact, result["work"], result["elastic"],
                                     result["surface"]]).tolist())

    table = []
    print("\n h/l    one node   one element   1 + h/(2l)")
    for ratio in (1 / 2, 1 / 5, 1 / 10, 1 / 20):
        node, element = (crack_profile(ratio, r)[2] / GC for r in ("node", "element"))
        table.append([ratio, node, element, 1 + ratio / 2])
        print(f"{ratio:5.2f}  {node:8.4f}   {element:8.4f}      {1 + ratio / 2:8.4f}")
    common.save_csv("phasefield_profile", ["h/l", "Gamma_one_node", "Gamma_one_element", "1+h/2l"], table)
    plot(result, np.array(table))


def plot(result, table):
    fig, axes = common.figure(1, 3, "AT2 phase field in one dimension (E = Gc = l = 1)")
    fine = np.linspace(0, 2, 400)
    d_exact, stress_exact = exact_bar(fine)
    axes[0].plot(fine, stress_exact, color=common.INK_2, lw=1, label="exact")
    axes[0].plot(fine, d_exact, color=common.INK_2, lw=1)
    axes[0].plot(result["t"][::10], result["force"][::10], "o", color=common.SERIES[0], label="stress σ")
    axes[0].plot(result["t"][::10], result["d_max"][::10], "s", color=common.SERIES[1], label="phase field d")
    axes[0].set(title="Homogeneous bar", xlabel="strain")
    x = np.linspace(-6, 6, 601)
    axes[1].plot(x, np.exp(-abs(x)), color=common.INK_2, lw=1, label="exp(−|x|/l)")
    for ratio, color, marker in ((1 / 2, common.SERIES[1], "s"), (1 / 5, common.SERIES[0], "o")):
        x_h, d_h, _ = crack_profile(ratio, "node")
        inside = abs(x_h) <= 6
        axes[1].plot(x_h[inside], d_h[inside], marker, color=color, ms=5, label=f"h/l = {ratio:g}")
    axes[1].set(title="Crack profile, one node with d = 1", xlabel="x / l", ylabel="d")
    axes[2].plot(table[:, 0], table[:, 3], color=common.INK_2, lw=1, label="1 + h/(2l)")
    axes[2].plot(table[:, 0], table[:, 2], "s", color=common.SERIES[1], label="one element with d = 1")
    axes[2].plot(table[:, 0], table[:, 1], "o", color=common.SERIES[0], label="one node with d = 1")
    axes[2].set(title="Surface energy of the crack", xlabel="h / l", ylabel="Γ / Gc", xlim=(0, 0.55), ylim=(0.98, 1.3))
    for ax in axes:
        ax.legend()
    common.save_figure(fig, "phasefield_1d")


if __name__ == "__main__":
    main()
