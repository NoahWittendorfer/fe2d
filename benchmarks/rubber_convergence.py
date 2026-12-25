"""Rubber sheet, a = 28 mm: does the rupture displacement approach Griffith's criterion for l -> 0?

mu and Gc are unchanged (rubber_sheet_calibration.csv). Within a sequence h/l is fixed, so its discrete toughness
Gc (1 + h/(2l)) and its Griffith displacement do not depend on l:
    h = l/3, l = 2 ... 0.125 mm, tolerance 1e-4 on d;  h = l/5, l = 1 ... 0.25 mm, tolerance 1e-3 (the default).
Single runs check the tolerance, and the reference G(a, u) is computed with two mesh sizes and two differences da.
Two more quantities show where the difference comes from: the force at u = 36 mm, before the crack grows, against
the sharp crack, and the effective crack length a_eff at the last step before rupture, i.e. the sharp crack with the
same force F(a_eff, u) = F. a_eff also contains the softening by diffuse damage; it is a diagnosis, not a measurement.
The discrete toughness itself is measured in the broken ligament, for l = 1 and 0.5 mm.
Finished runs are read from rubber_conv_*.csv; delete these files to compute them again. About 2 h in total.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.interpolate import CubicSpline

import _common as common
import notched_plate as plate
import rubber_sheet as rubber
from fe2d.materials.finite_split import IncompressibleSheet
from fe2d.phasefield import PhaseFieldFracture

A = 28
U_BEFORE = 36.0                                                       # mm, all runs still without a crack
LENGTHS = np.arange(26.0, 37.0)                                       # sharp cracks for a_eff
COLUMNS = [*plate.COLUMNS, "gap"]
MAIN = [(l, 3, 1e-4) for l in (2.0, 1.0, 0.5, 0.25, 0.125)]           # l, l/h, tolerance
DEFAULT = [(l, 5, 1e-3) for l in (1.0, 0.5, 0.25)]
CHECKS = [(1.0, 3, 1e-3), (1.0, 3, 1e-5), (0.5, 3, 1e-3), (0.5, 3, 1e-5), (0.5, 5, 1e-4)]


def run(case, mu, Gc):
    """Curve and rupture displacement [mm]"""
    l, ratio, tol = case
    name = f"rubber_conv_l{l:g}_h{ratio}_tol{tol:.0e}"
    file = common.RESULTS / f"{name}.csv"
    if not file.exists():
        out = rubber.simulate(A, mu, Gc, h=l / ratio, l=l, tol=tol, band=max(1.25, min(3.0, 10 * l)), stop=plate.broken,
                              max_passes=20000)
        common.save_csv(name, COLUMNS, np.column_stack([out[c] for c in COLUMNS]).tolist())
        j = np.argmax(out["force"])
        print(f"{name}: {len(out['mesh'].elems)} elements, {int(out['passes'].sum())} passes, gap before the peak "
              f"{np.abs(out['gap'][:j + 1]).max() / out['work'][j]:.1e} W, rupture {rubber.rupture(out['t'], out['force']):.3f} mm", flush=True)
    data = np.genfromtxt(file, delimiter=",", names=True)
    return data, rubber.rupture(data["t"], data["force"])


def effective_crack(u, F, curves, mu):
    """a_eff [mm] from F(a_eff, u) = F, and G(a_eff, u). Cubic splines in a through the sharp-crack curves."""
    t = curves[0][0]
    force, energy = (CubicSpline(LENGTHS, [mu * np.interp(u, t, c[k]) for c in curves]) for k in (1, 2))
    a = force.solve(F, extrapolate=False)
    if len(a) != 1:
        raise ValueError("no unique effective crack length")
    return a[0], -energy(a[0], 1) / (2 * rubber.THICKNESS)


def toughness(l, ratio, mu, Gc, parts=((29, 32), (32, 37))):
    """Surface energy per area / Gc of the broken ligament for x in each part, |y - 100 mm| < 6 l"""
    out = rubber.simulate(A, mu, Gc, h=l / ratio, l=l, stop=plate.broken)
    mesh, d = out["mesh"], out["state"].d
    problem = PhaseFieldFracture(mesh, IncompressibleSheet(mu), Gc, l, thickness=rubber.THICKNESS)
    energy = 0.5 * np.einsum("ea,eab,eb->e", d[mesh.elems], problem.K_gamma, d[mesh.elems])
    x, y = np.moveaxis(mesh.nodes[mesh.elems], 2, 0)
    result = []
    for left, right in parts:
        inside = (x.min(axis=1) > left - 1e-9) & (x.max(axis=1) < right + 1e-9)
        width = x[inside].max() - x[inside].min()
        near = inside & (np.abs(y.mean(axis=1) - rubber.HEIGHT / 2) < 6 * l)
        result.append(energy[near].sum() / (width * rubber.THICKNESS * Gc))
    return result


def main():
    mu, Gc = np.loadtxt(common.RESULTS / "rubber_sheet_calibration.csv", delimiter=",", skiprows=1) / 1e3
    with ProcessPoolExecutor(3) as pool:
        cases = sorted({*MAIN, *DEFAULT, *CHECKS})                    # the longest first
        runs = {case: pool.submit(run, case, mu, Gc) for case in cases}
        measured = {case: pool.submit(toughness, *case, mu, Gc) for case in ((1.0, 3), (0.5, 3), (1.0, 5))}
        elastic = {(a, h): pool.submit(rubber.elastic_sheet, a, 60.0, h)
                   for h in (0.5, 0.25) for a in (A - 1.0, A - 0.5, A, A + 0.5, A + 1.0)}
        sharp = [pool.submit(rubber.elastic_sheet, a, 60.0) for a in LENGTHS]
        elastic = {key: job.result() for key, job in elastic.items()}
        sharp = [job.result() for job in sharp]
        measured = {case: job.result() for case, job in measured.items()}
        runs = {case: job.result() for case, job in runs.items()}

    print("\nmeasured toughness / Gc at x = 29-32 mm (next to the notch) and 32-37 mm, expected 1 + h/(2l)")
    for (l, ratio), values in measured.items():
        print(f"  l = {l:3g} mm, h = l/{ratio}: {values[0]:.3f}, {values[1]:.3f}, expected {1 + 0.5 / ratio:.3f}")
    print("\nrupture by Griffith with the discrete toughness, h = l/3 and l/5")
    griffith = {}
    for h in (0.5, 0.25):
        for da in (1.0, 0.5):
            u, G = rubber.energy_release_rate({a: c for (a, size), c in elastic.items() if size == h}, A, da)
            for ratio in (3, 5):
                griffith[ratio] = rubber.griffith_rupture(u, mu * G, Gc * (1 + 0.5 / ratio))
            print(f"  elastic mesh h = {h:4g} mm, da = {da:g} mm: {griffith[3]:.3f}, {griffith[5]:.3f} mm")

    F_sharp = mu * np.interp(U_BEFORE, *elastic[A, 0.25][:2])
    print(f"\nsharp crack, F({U_BEFORE:g} mm) = {1e3 * F_sharp:.3f} N, elastic mesh h = 0.5 mm: "
          f"{1e3 * mu * np.interp(U_BEFORE, *elastic[A, 0.5][:2]):.3f} N")
    print("\n  l [mm]   l/h    tol    peak [N]   rupture [mm]   Griffith [mm]   difference   F(36 mm) to sharp   a_eff - a [mm]   G(a_eff)/Gc_h")
    rows = []
    for case in [*MAIN, *DEFAULT, *CHECKS]:
        data, u_c = runs[case]
        last = np.flatnonzero(data["t"] < u_c)[-1]
        a_eff, G = effective_crack(data["t"][last], data["force"][last], sharp, mu)
        rows.append([*case, 1e3 * data["force"].max(), u_c, griffith[case[1]], u_c / griffith[case[1]] - 1,
                     np.interp(U_BEFORE, data["t"], data["force"]) / F_sharp - 1, a_eff - A, G / (Gc * (1 + 0.5 / case[1]))])
        print(f"  {case[0]:5g}     {case[1]}   {case[2]:.0e}   {rows[-1][3]:6.2f}      {u_c:7.3f}        "
              f"{rows[-1][5]:6.2f}        {100 * rows[-1][6]:+5.1f} %        {100 * rows[-1][7]:+6.2f} %            {rows[-1][8]:5.2f}            {rows[-1][9]:.3f}")
    common.save_csv("rubber_convergence", ["l", "l/h", "tol", "F_peak", "u_rupture", "u_griffith", "to_griffith", "force_before",
                                            "a_eff - a", "G_eff/Gc_h"], rows)
    plot(np.array(rows))


def plot(rows):
    main_rows, default = rows[:len(MAIN)], rows[len(MAIN):len(MAIN) + len(DEFAULT)]
    fig, axes = common.figure(1, 3, "Rubber sheet, a = 28 mm: length scale l → 0, same µ and Gc")
    for r, color, label in ((main_rows, common.SERIES[0], "h = l/3, tolerance 1e-4"), (default, common.SERIES[1], "h = l/5, tolerance 1e-3")):
        axes[0].semilogx(r[:, 0], r[:, 4], "s-", color=color, label=label)
        axes[0].axhline(r[0, 5], color=color, lw=1, ls="--", label=f"Griffith, {1 + 0.5 / r[0, 1]:.3f} Gc")
        axes[1].semilogx(r[:, 0], 100 * r[:, 6], "s-", color=color, label=label)
        axes[2].semilogx(r[:, 0], 100 * r[:, 7], "s-", color=color, label=label)
    axes[0].axhline(rubber.rupture(*rubber.experiment(A)), color=common.INK, lw=1, ls=":", label="experiment")
    axes[1].axhline(0, color=common.INK_2, lw=1, ls="--", label="Griffith, discrete toughness")
    axes[2].axhline(0, color=common.INK_2, lw=1, ls="--", label="sharp crack")
    axes[0].set(title="Rupture displacement", ylabel="displacement [mm]")
    axes[1].set(title="Rupture against Griffith", ylabel="u / u_Griffith - 1 [%]")
    axes[2].set(title=f"Force at u = {U_BEFORE:g} mm, before cracking", ylabel="F / F_sharp - 1 [%]")
    for ax in axes:
        ax.set(xlabel="l [mm]", xticks=main_rows[:, 0], xticklabels=[f"{l:g}" for l in main_rows[:, 0]])
        ax.minorticks_off()
        ax.legend(loc="best")
    common.save_figure(fig, "rubber_convergence")


if __name__ == "__main__":
    main()
