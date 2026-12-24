"""Influence of mesh size h, length scale l, tolerance and load step on the notched plate in tension.

Base case: no split, l = 0.015 mm, h = l/5, converged passes with tolerance 1e-3 and steps of at
most 2e-4 mm. One quantity is varied at a time. Setup: notched_plate.py. Takes several minutes.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import _common as common
import notched_plate as plate

L = 0.015


def run(name, l=L, ratio=5, step=2e-4, min_step=1e-5, **options):
    return plate.simulate("study_" + name, plate.tension_mesh(l / ratio, l), "tension", "none", l, 7e-3, step,
                          min_step, **options)


def one_pass(name, step):
    return run(name, step=step, min_step=step, one_pass=True, max_passes=50)


def main():
    with ProcessPoolExecutor(3) as pool:
        jobs = {key: pool.submit(run, name, **options) for key, name, options in (
            (("h", 10), "h_l10", dict(ratio=10)), (("l", 0.0075), "l_7.5um", dict(l=0.0075)),
            (("base", 0), "base", {}), (("h", 3), "h_l3", dict(ratio=3)), (("h", 2), "h_l2", dict(ratio=2)),
            (("l", 0.03), "l_30um", dict(l=0.03)), (("tol", 1e-2), "tol_1e-2", dict(tol=1e-2)),
            (("tol", 1e-4), "tol_1e-4", dict(tol=1e-4)), (("step", 5e-5), "step_5e-5", dict(step=5e-5)))}
        jobs |= {("one-pass", step): pool.submit(one_pass, f"onepass_{step:g}", step) for step in (1e-4, 2e-5, 5e-6)}
        out = {key: job.result() for key, job in jobs.items()}

    base = out.pop(("base", 0))
    F_0 = base["force"].max()
    rows = []
    print(f"\nbase case: peak {F_0:.4f} kN\n{'study':>10s} {'value':>8s}   peak [kN]  change     u_peak [mm]  Gamma/Gc")
    for (study, value), o in [(("base", 0), base), *sorted(out.items(), key=lambda item: (item[0][0], -item[0][1]))]:
        i = np.argmax(o["force"])
        toughness = plate.crack_energy_per_length(o, 0.6, 0.9) if o["force"][-1] < 0.05 * F_0 else np.nan
        rows.append([study, value, o["force"][i], o["force"][i] / F_0 - 1, o["t"][i], toughness])
        print(f"{study:>10s} {value:8g}   {o['force'][i]:.4f}   {100 * rows[-1][3]:+6.2f} %    {o['t'][i]:.5f}      {toughness:.4f}")
    common.save_csv("fracture_studies", ["study", "value", "F_peak", "rel_change", "u_peak", "Gamma/Gc"], rows)
    plot(base, out, rows)


def plot(base, out, rows):
    fig, axes = common.figure(1, 4, "Notched plate in tension: influence of h, l and the load steps")

    def curve(ax, o, color, label, **style):
        ax.plot(1e3 * o["t"], o["force"], color=color, label=label, **style)

    blue, orange, green = common.SERIES
    curve(axes[0], out["h", 2], orange, "h = l/2")
    curve(axes[0], base, blue, "h = l/5")
    curve(axes[0], out["h", 10], green, "h = l/10")
    axes[0].set(title="Mesh size, l = 0.015 mm")
    curve(axes[1], out["l", 0.03], orange, "l = 0.03 mm")
    curve(axes[1], base, blue, "l = 0.015 mm")
    curve(axes[1], out["l", 0.0075], green, "l = 0.0075 mm")
    axes[1].set(title="Length scale, h = l/5")
    curve(axes[2], base, common.INK, "converged passes", lw=1)
    for step, color in ((1e-4, orange), (2e-5, blue), (5e-6, green)):
        curve(axes[2], out["one-pass", step], color, f"one pass, Δu = {1e3 * step:g} µm")
    axes[2].set(title="One-pass scheme")
    for ax in axes[:3]:
        ax.set(xlabel="displacement [µm]", ylabel="force [kN]", ylim=(0, 0.95))
        ax.legend(loc="upper left")
    ratios = np.linspace(0, 0.55, 10)
    axes[3].plot(ratios, 1 + ratios / 2, color=common.INK_2, lw=1, label="1 + h/(2l)")
    measured = [(0.2, rows[0][5])] + [(1 / v, g) for s, v, _, _, _, g in rows if s == "h"]
    axes[3].plot(*np.array(measured).T, "o", color=blue, label="measured, 0.6 < x < 0.9 mm")
    axes[3].set(title="Surface energy of the crack", xlabel="h / l", ylabel="Γ / Gc", ylim=(0.98, 1.4))
    axes[3].legend(loc="upper left")
    common.save_figure(fig, "fracture_studies")


if __name__ == "__main__":
    main()
