"""Finite-strain phase-field fracture: small-strain limit, and influence of h and l on the rubber sheet.

1. Notched plate in tension of phase 3 (l = 0.015 mm, h = l/3), volumetric split. The displacement is
   scaled by e and Gc by e^2, so the same crack forms at e times the strain. For e -> 0 the curve must
   approach the Amor split at small strain.
2. Rubber sheet with a = 28 mm, material from rubber_sheet_calibration.csv (run rubber_sheet.py first).
   Griffith's criterion is evaluated with the discrete toughness Gc (1 + h/(2l)).
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import _common as common
import notched_plate as plate
import rubber_sheet as rubber
from fe2d.materials.finite_split import VolumetricSplit
from fe2d.materials.split import AmorSplit
from fe2d.phasefield import PhaseFieldFracture
from fe2d.solvers.staggered import RunFailed, StaggeredSolver

STRAINS = (0.1, 1.0, 10.0, 30.0)               # e = 10: about 6 % mean strain at the peak
A = 28
SHEETS = {"base": {}, "h = l/2": dict(h=0.5), "h = l/3": dict(h=1 / 3), "h = l/10": dict(h=0.1),
          "l = 2 mm": dict(l=2.0, h=0.4), "l = 0.5 mm": dict(l=0.5, h=0.1)}


def notched_plate(e):
    """Force / e^2 over t; e = None: small strain. u_y = e t on the top edge. The force is work-conjugate to t."""
    l = 0.015
    mesh = plate.tension_mesh(l / 3, l)
    small = e is None
    split = AmorSplit(plate.LAM, plate.MU) if small else VolumetricSplit(plate.MU, plate.LAM + 2 * plate.MU / 3)
    e = e or 1.0
    bc = plate.conditions(mesh, "tension")
    top = mesh.node_set("top")
    solver = StaggeredSolver(PhaseFieldFracture(mesh, split, plate.GC * e**2, l), bc.fix(top, 1, e))
    try:
        r = solver.run(8e-3, 2e-4, 1e-5, 2e-4, stop=plate.broken)
        print(f"plate, {'small strain' if small else f'e = {e:g}'}: complete fracture", flush=True)
    except RunFailed as failure:          # large strain: broken elements prevent convergence, after the peak
        r = failure.result
        print(f"plate, e = {e:g}: NOT CONVERGED after u/e = {r['t'][-1]:.5f} mm, {failure}", flush=True)
    t, F = r["t"], r["force"] / e**2
    common.save_csv(f"finite_strain_plate_{'small' if small else f'{e:g}'}", ["t", "force/e^2"], np.column_stack([t, F]).tolist())
    return t, F


def rubber_sheet(material, options):
    out = rubber.simulate(A, *material, stop=plate.broken, **options)
    print(f"sheet {options or 'base'}: {len(out['mesh'].elems)} elements, {int(out['passes'].sum())} passes", flush=True)
    return out["t"], out["force"]


def main():
    material = np.loadtxt(common.RESULTS / "rubber_sheet_calibration.csv", delimiter=",", skiprows=1) / 1e3
    with ProcessPoolExecutor(3) as pool:
        plates = {e: pool.submit(notched_plate, e) for e in (None, *STRAINS)}
        sheets = {name: pool.submit(rubber_sheet, material, options) for name, options in SHEETS.items()}
        elastic = {a: pool.submit(rubber.elastic_sheet, a) for a in (A - 1.0, A, A + 1.0)}
        plates, sheets, elastic = [{k: job.result() for k, job in jobs.items()} for jobs in (plates, sheets, elastic)]

    t_0, F_0 = plates[None]
    peak = np.argmax(F_0)
    rows = []
    print("notched plate, small strain: peak "
          f"{F_0[peak]:.4f} kN at t = {t_0[peak]:.5f} mm\n    e   mean strain at peak   peak / small   error up to the peak")
    for e in STRAINS:
        t, F = plates[e]
        i, both = np.argmax(F), np.linspace(0, min(t_0[peak], t[np.argmax(F)]), 200)
        error = np.max(abs(np.interp(both, t, F) - np.interp(both, t_0, F_0))) / F_0[peak]
        rows.append([e, e * t[i], F[i] / F_0[peak], error])
        print(f"{e:5g}   {100 * rows[-1][1]:8.3f} %          {rows[-1][2]:.4f}       {error:.1e}")
    common.save_csv("finite_strain_limit", ["e", "strain_at_peak", "peak_ratio", "error"], rows)

    mu, Gc = material
    u, G = rubber.energy_release_rate(elastic, A)
    u_exp = rubber.rupture(*rubber.experiment(A))
    table = []
    print(f"\nrubber sheet, a = {A} mm, experiment: rupture at {u_exp:.2f} mm\n case         peak [N]  rupture [mm]  Griffith [mm]  difference")
    for name, (t, F) in sheets.items():
        h, l = SHEETS[name].get("h", 0.2), SHEETS[name].get("l", 1.0)
        u_g, u_c = rubber.griffith_rupture(u, mu * G, Gc * (1 + h / (2 * l))), rubber.rupture(t, F)
        table.append([name, h, l, 1e3 * F.max(), u_c, u_g, u_c / u_g - 1])
        print(f"{name:12s} {table[-1][3]:7.2f}  {u_c:8.2f}      {u_g:8.2f}       {100 * table[-1][6]:+.1f} %")
    common.save_csv("rubber_sheet_studies", ["case", "h", "l", "F_peak", "u_rupture", "u_griffith", "difference"], table)
    plot(plates, rows, sheets, table)


def plot(plates, rows, sheets, table):
    blue, orange, green = common.SERIES
    fig, axes = common.figure(1, 4, "Finite-strain phase field: small-strain limit and studies on the rubber sheet, a = 28 mm")
    axes[0].plot(1e3 * plates[None][0], plates[None][1], color=common.INK, lw=1, ls="--", label="small strain, Amor")
    for e, color in ((1.0, blue), (10.0, green), (30.0, orange)):
        axes[0].plot(1e3 * plates[e][0], plates[e][1], color=color, label=f"finite strain, e = {e:g}")
    axes[0].set(title="Notched plate, scaled to the same Gc/e²", xlabel="displacement / e [µm]", ylabel="force / e² [kN]", ylim=(0, 1.1))
    axes[0].legend(loc="upper left")
    e, error = np.array(rows)[:, 0], np.array(rows)[:, 3]
    axes[1].loglog(e, error, "o-", color=blue, label="largest difference up to the peak")
    axes[1].loglog(e, error[0] * e / e[0], "--", color=common.INK_2, lw=1, label="first order")
    axes[1].set(title="Difference to the small-strain model", xlabel="strain scale e", ylabel="difference / peak force")
    axes[1].legend(loc="upper left")
    for ax, names, title in ((axes[2], ("h = l/2", "base", "h = l/10"), "Mesh size, l = 1 mm"),
                             (axes[3], ("l = 2 mm", "base", "l = 0.5 mm"), "Length scale, h = l/5")):
        u, F = rubber.experiment(A)
        ax.plot(u, 1e3 * F, color=common.INK, lw=1, ls="--", label="experiment")
        for name, color in zip(names, (orange, blue, green)):
            label = {"base": "h = l/5" if ax is axes[2] else "l = 1 mm"}.get(name, name)
            ax.plot(sheets[name][0], 1e3 * sheets[name][1], color=color, label=label)
        ax.set(title=title, xlabel="displacement [mm]", ylabel="force [N]", ylim=(0, 33))
        ax.legend(loc="upper left")
    common.save_figure(fig, "finite_strain_studies")


if __name__ == "__main__":
    main()
