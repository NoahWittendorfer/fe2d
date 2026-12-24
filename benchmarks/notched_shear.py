"""Notched plate in shear for the three energy splits. Setup: notched_plate.py. l = 0.015 mm, h = l/5.

The top edge moves to the right, so the material below the notch tip is in tension and the crack
must grow down to the right. Without a split tension and compression are equivalent: the path up
to the right is as good as the one down. Both are refined in that case; the solution follows one
of them, which one is decided by the small asymmetry of the mesh.
The fine zone follows the paths found in a first run. Takes about an hour.
"""
from concurrent.futures import ProcessPoolExecutor

import _common as common
import notched_plate as plate

LOWER = [(0.5, 0.5), (0.58, 0.32), (0.7, 0.14), (0.85, 0.02), (1.0, 0.0)]                # Miehe split
LOWER_2 = [(0.5, 0.5), (0.58, 0.38), (0.7, 0.2), (0.8, 0.1), (0.87, 0.08), (1.0, 0.07)]  # Amor, no split
UPPER_2 = [(x, 1 - y) for x, y in LOWER_2]
PATHS = {"none": [LOWER_2, UPPER_2], "amor": [LOWER_2], "miehe": [LOWER]}


def run(split, l=0.015, ratio=5, t_end=0.0135, step=3e-4, min_step=1e-5, width=0.06, **options):
    name = f"shear_{split}_l{1e3 * l:g}um" + (f"_h{ratio:g}" if ratio != 5 else "")
    mesh = plate.shear_mesh(l / ratio, PATHS[split], width)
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
