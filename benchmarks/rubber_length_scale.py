"""Rubber sheet of rubber_sheet.py with half the length scale: l = 0.5 mm, h = l/5, all five notch lengths.

mu and Gc are unchanged (rubber_sheet_calibration.csv, from the test with a = 16 mm). Needs the CSV files of
rubber_sheet.py. h/l is the same as there, so both have the same discrete toughness Gc (1 + h/(2l)) = 1.1 Gc,
and Griffith's criterion for this toughness is the common reference for l -> 0.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import _common as common
import notched_plate as plate
import rubber_sheet as rubber

L, H = 0.5, 0.1
COLUMNS = [*plate.COLUMNS, "gap"]


def run(a, mu, Gc):
    name = f"rubber_l05_a{a}"
    out = rubber.simulate(a, mu, Gc, h=H, l=L, stop=plate.broken)
    common.save_csv(name, COLUMNS, np.column_stack([out[c] for c in COLUMNS]).tolist())
    print(f"{name}: {len(out['mesh'].elems)} elements, {int(out['passes'].sum())} passes", flush=True)
    return {c: out[c] for c in COLUMNS}


def load(name):
    data = np.genfromtxt(common.RESULTS / f"{name}.csv", delimiter=",", names=True)
    return {c: data[c] for c in data.dtype.names}


def main():
    mu, Gc = np.loadtxt(common.RESULTS / "rubber_sheet_calibration.csv", delimiter=",", skiprows=1) / 1e3
    lengths = [a + da for a in rubber.NOTCHES for da in (-1.0, 0, 1.0)]
    with ProcessPoolExecutor(3) as pool:
        jobs = {a: pool.submit(run, a, mu, Gc) for a in rubber.NOTCHES}
        curves = dict(zip(lengths, pool.map(rubber.elastic_sheet, lengths)))
        fine = {a: job.result() for a, job in jobs.items()}

    rows = []
    print("\n a   peak [N] exp / l = 1 / l = 0.5        rupture [mm] exp / l = 1 / l = 0.5 / Griffith 1.1 Gc   "
          "to Griffith l = 1 / 0.5   gap before peak")
    for a, o in fine.items():
        u, F = rubber.experiment(a)
        coarse = load(f"rubber_a{a}")
        elastic_u, G = rubber.energy_release_rate(curves, a)
        u_g = rubber.griffith_rupture(elastic_u, mu * G, Gc * (1 + H / (2 * L)))
        F_exp, F_1, F_05 = (1e3 * f.max() for f in (F, coarse["force"], o["force"]))
        u_exp, u_1, u_05 = rubber.rupture(u, F), rubber.rupture(coarse["t"], coarse["force"]), rubber.rupture(o["t"], o["force"])
        j = np.argmax(o["force"])
        gap = np.abs(o["gap"][:j + 1]).max() / o["work"][j]
        rows.append([a, F_exp, F_1, F_05, F_05 / F_exp - 1, u_exp, u_1, u_05, u_05 / u_exp - 1, u_g, u_1 / u_g - 1, u_05 / u_g - 1, gap])
        print(f"{a:3d}  {F_exp:6.2f} / {F_1:6.2f} / {F_05:6.2f} ({100 * (F_05 / F_exp - 1):+5.1f} %)   {u_exp:6.2f} / {u_1:6.2f} / "
              f"{u_05:6.2f} ({100 * (u_05 / u_exp - 1):+5.1f} %) / {u_g:6.2f}   {100 * (u_1 / u_g - 1):+5.1f} / {100 * (u_05 / u_g - 1):+5.1f} %"
              f"   {100 * gap:.2f} %")
    common.save_csv("rubber_length_scale", ["a", "F_exp", "F_l1", "F_l05", "error_F", "u_exp", "u_l1", "u_l05", "error_u",
                                            "u_griffith_discrete", "l1_to_griffith", "l05_to_griffith", "gap_prepeak"], rows)
    plot(fine, np.array(rows))


def plot(fine, rows):
    fig, axes = common.figure(1, 2, "Rubber sheet with half the length scale, l = 0.5 mm, h = l/5, same µ and Gc")
    for (a, o), color in zip(fine.items(), rubber.SHADES):
        u, F = rubber.experiment(a)
        axes[0].plot(u, 1e3 * F, color=common.INK, lw=1, ls="--", label="experiment" if a == 12 else None)
        axes[0].plot(o["t"], 1e3 * o["force"], color=color, label=f"FE, a = {a} mm")
    axes[0].set(title="Force-displacement curves, l = 0.5 mm", xlabel="displacement [mm]", ylabel="force [N]", ylim=(0, 62))
    axes[0].legend(loc="upper left", ncols=2)
    a = rows[:, 0]
    axes[1].plot(a, rows[:, 9], "--", color=common.INK_2, lw=1, label="Griffith, G(a, u) = 1.1 Gc")
    axes[1].plot(a, rows[:, 5], "o", color=common.INK, label="experiment")
    axes[1].plot(a, rows[:, 7], "s-", color=common.SERIES[1], label="phase field, l = 0.5 mm")
    axes[1].plot(a, rows[:, 6], "s-", color=common.SERIES[0], label="phase field, l = 1 mm")
    axes[1].set(title="Rupture displacement", xlabel="notch length a [mm]", ylabel="displacement [mm]", ylim=(30, 75))
    axes[1].legend(loc="lower left")
    common.save_figure(fig, "rubber_length_scale")


if __name__ == "__main__":
    main()
