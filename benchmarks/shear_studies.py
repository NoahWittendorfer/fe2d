"""Influence of mesh size h, length scale l, tolerance and scheme on the notched plate in shear.

Miehe split. Base case l = 0.015 mm, h = l/5 is read from notched_shear.py, run that first.
One quantity is varied at a time. `--plot` only evaluates the saved CSV files.

Scaled curves: if l is small compared to the crack length, crack growth obeys u, F ~ sqrt(Gc). With
the discrete toughness Gc (1 + h/(2l)), F and u divided by sqrt(1 + h/(2l)) should not depend on h.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import _common as common
import notched_plate as plate
from notched_shear import LOWER

L, T_END = 0.015, 0.0135
CASES = {"h_l2": dict(ratio=2), "h_l3": dict(ratio=3), "l_30um": dict(l=0.03), "h_l3_tol_1e-4": dict(ratio=3, tol=1e-4),
         "onepass_2e-5": dict(step=2e-5, min_step=2e-5, one_pass=True, max_passes=50),
         "onepass_1e-5": dict(step=1e-5, min_step=1e-5, one_pass=True, max_passes=50)}


def run(name, l=L, ratio=5, step=3e-4, min_step=1e-5, **options):
    mesh = plate.shear_mesh(l / ratio, [LOWER], max(0.06, 4 * l))
    return plate.simulate("shear_study_" + name, mesh, "shear", "miehe", l, T_END, step, min_step, **options)


def main():
    if "--plot" not in sys.argv:
        with ProcessPoolExecutor(3) as pool:
            for job in [pool.submit(run, name, **options) for name, options in CASES.items()]:
                job.result()
    files = {"base": "shear_miehe_l15um"} | {name: "shear_study_" + name for name in CASES}
    out = {name: np.genfromtxt(common.RESULTS / f"{file}.csv", delimiter=",", names=True) for name, file in files.items()}
    u_ref, F_ref = plate.reference("shear")

    points = (0.0095, 0.0105, 0.0115, 0.0125)
    rows = []
    print("\n" + " " * 16 + "peak [kN]  u_peak [mm]" + "".join(f"  F({1e3 * u:g} µm)" for u in points))
    for name, u, F in [("reference", u_ref, F_ref)] + [(n, o["t"], o["force"]) for n, o in out.items()]:
        i = np.argmax(F)
        rows.append([name, F[i], u[i], *np.interp(points, u, F, right=np.nan)])
        print(f"{name:15s} {F[i]:.4f}     {u[i]:.5f}   " + "".join(f"  {value:9.4f}" for value in rows[-1][3:]))
    common.save_csv("shear_studies", ["case", "F_peak", "u_peak", *(f"F_{1e3 * u:g}um" for u in points)], rows)

    fig, axes = common.figure(1, 4, "Notched plate in shear, Miehe split: influence of h, l and the scheme")
    blue, orange, green = common.SERIES
    panels = (("Mesh size, l = 0.015 mm", (("h_l2", orange, "h = l/2"), ("h_l3", green, "h = l/3"), ("base", blue, "h = l/5"))),
              ("Length scale, h = l/5", (("l_30um", orange, "l = 0.03 mm"), ("base", blue, "l = 0.015 mm"))),
              ("One-pass scheme, h = l/5", (("onepass_2e-5", orange, "one pass, Δu = 0.02 µm"),
                                           ("onepass_1e-5", green, "one pass, Δu = 0.01 µm"), ("base", blue, "converged passes"))))
    for ax, (title, curves) in zip(axes, panels):
        ax.plot(1e3 * u_ref, F_ref, color=common.INK, lw=1, ls="--", label="digitised reference (unverified)")
        for name, color, label in curves:
            ax.plot(1e3 * out[name]["t"], out[name]["force"], color=color, label=label)
        ax.set(title=title, xlabel="displacement [µm]", ylabel="force [kN]", ylim=(0, 0.85))
        ax.legend(loc="upper left")
    for name, ratio, color in (("h_l2", 2, orange), ("h_l3", 3, green), ("base", 5, blue)):
        s = np.sqrt(1 + 1 / (2 * ratio))
        axes[3].plot(1e3 * out[name]["t"] / s, out[name]["force"] / s, color=color, label=f"h = l/{ratio}")
    axes[3].set(title="Mesh size, scaled with the discrete toughness", xlabel="u / √(1 + h/(2l)) [µm]",
                ylabel="F / √(1 + h/(2l)) [kN]", ylim=(0, 0.85))
    axes[3].legend(loc="upper left")
    common.save_figure(fig, "shear_studies")


if __name__ == "__main__":
    main()
