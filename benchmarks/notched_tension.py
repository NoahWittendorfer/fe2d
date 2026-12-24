"""Notched plate in tension: force-displacement curve, energy balance, crack. Setup: notched_plate.py.

Three splits with l = 0.015 mm and one run with l = 0.0075 mm, all with h = l/5. Takes several minutes.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import _common as common
import notched_plate as plate


def run(split, l, ratio=5, step=2e-4, min_step=1e-5, **options):
    name = f"tension_{split}_l{1e3 * l:g}um" + (f"_h{ratio:g}" if ratio != 5 else "")
    return plate.simulate(name, plate.tension_mesh(l / ratio, l), "tension", split, l, 8e-3, step, min_step,
                          vtu=True, **options)


def main():
    with ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(run, *case) for case in
                (("none", 0.0075), ("miehe", 0.015), ("amor", 0.015), ("none", 0.015))]
        fine, miehe, amor, none = [job.result() for job in jobs]
    outs = [none, amor, miehe, fine]
    plate.report(outs, "tension")
    print("\nsurface energy of the crack per length and Gc, 0.6 < x < 0.9 mm (theory 1 + h/(2 l) = 1.10):")
    rows = [[o["name"], plate.crack_energy_per_length(o, 0.6, 0.9)] for o in outs]
    for name, value in rows:
        print(f"{name:28s} {value:.4f}")
    common.save_csv("notched_tension_toughness", ["name", "Gamma/Gc"], rows)

    fig, axes = common.figure(1, 4, "Notched plate in tension, l = 0.015 mm, h = l/5")
    u, F = plate.reference("tension")
    for ax in axes[:2]:
        ax.plot(1e3 * u, F, color=common.INK, lw=1, ls="--", label="Miehe et al. 2010, digitised (unverified)")
        for o, color, label in zip(outs, [*common.SERIES, "#8b5fd3"],
                                   ("no split", "Amor", "Miehe", "no split, l = 0.0075 mm")):
            ax.plot(1e3 * o["t"], o["force"], color=color, label=label)
        ax.set(xlabel="displacement [µm]", ylabel="force [kN]")
    axes[0].set(title="Force-displacement curve", ylim=(0, 1.1))
    axes[0].legend(loc="upper left")
    axes[1].set(title="Peak, enlarged", xlim=(5, 5.9), ylim=(0.55, 0.75))
    plate.draw_energies(axes[2], miehe, "Energy balance, Miehe split")
    axes[2].legend(loc="upper left")
    field = plate.draw_crack(axes[3], miehe, "Phase field after fracture, Miehe split")
    fig.colorbar(field, ax=axes[3], label="d")
    common.save_figure(fig, "notched_tension")


if __name__ == "__main__":
    main()
