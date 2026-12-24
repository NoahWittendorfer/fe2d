"""Notched plate in shear for the three energy splits. Setup: notched_plate.py. l = 0.015 mm, h = l/5.

With the Miehe or Amor split only the lower, tensile crack forms. Without a split the crack
also grows where the material is compressed, which gives a second, unphysical branch. The mesh
is refined along the expected path of each case; a path outside the fine zone would be visible
in the figure. Takes several minutes.
"""
from concurrent.futures import ProcessPoolExecutor

import _common as common
import notched_plate as plate

LOWER = [(0.5, 0.5), (0.58, 0.32), (0.7, 0.14), (0.85, 0.02), (1.0, 0.0)]
UPPER = [(x, 1 - y) for x, y in LOWER]


def run(split, l=0.015, ratio=5, t_end=0.0135, step=3e-4, min_step=1e-5, width=0.06, **options):
    name = f"shear_{split}_l{1e3 * l:g}um" + (f"_h{ratio:g}" if ratio != 5 else "")
    mesh = plate.shear_mesh(l / ratio, [LOWER, UPPER] if split == "none" else [LOWER], width)
    return plate.simulate(name, mesh, "shear", split, l, t_end, step, min_step, vtu=True, **options)


def main():
    with ProcessPoolExecutor(3) as pool:
        none, amor, miehe = pool.map(run, ("none", "amor", "miehe"))
    outs = [none, amor, miehe]
    plate.report(outs, "shear")

    fig, axes = common.figure(2, 3, "Notched plate in shear, l = 0.015 mm, h = l/5")
    u, F = plate.reference("shear")
    axes[0, 0].plot(1e3 * u, F, color=common.INK, lw=1, ls="--", label="Miehe et al. 2010, digitised (unverified)")
    for o, color, label in zip(outs, common.SERIES, ("no split", "Amor", "Miehe")):
        axes[0, 0].plot(1e3 * o["t"], o["force"], color=color, label=label)
    axes[0, 0].set(title="Force-displacement curve", xlabel="displacement [µm]", ylabel="force [kN]", ylim=(0, 0.75))
    axes[0, 0].legend(loc="upper left")
    plate.draw_energies(axes[0, 1], miehe, "Energy balance, Miehe split")
    plate.draw_energies(axes[0, 2], none, "Energy balance, no split")
    axes[0, 1].legend(loc="upper left")
    for ax, o, title in zip(axes[1], outs, ("No split", "Amor split", "Miehe split")):
        field = plate.draw_crack(ax, o, f"{title}, u = {1e3 * o['t'][-1]:.1f} µm")
    fig.colorbar(field, ax=axes[1, 2], label="d")
    common.save_figure(fig, "notched_shear")


if __name__ == "__main__":
    main()
