"""Double-edge-notched rubber sheet in tension, five notch lengths, compared with experiments.

Experiment: Hocine, Abdelaziz & Imad, Int. J. Fract. 117 (2002) 1-23, SBR sheet 80 x 200 x 3 mm. The
paper was not accessible. Geometry, clamping and curves are taken from Arunachala et al., CMAME 410
(2023) 115982, sec. 4.1; the curves were read from the vector graphics of their Fig. 4(b).

Model: incompressible neo-Hookean sheet in plane stress, AT2, sharp notches, clamped ends. The left half is meshed.
Calibration without any phase-field run, from the test with a = 16 mm only:
    mu: least-squares fit of the elastic curve to the loading branch,
    Gc: Griffith, energy release rate G(a, u) of the elastic sheet at the measured rupture displacement.
The other four notch lengths are predictions. About 15 minutes.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from matplotlib.collections import PolyCollection

import _common as common
import notched_plate as plate
from fe2d import mesh as fm
from fe2d.materials.finite_split import IncompressibleSheet
from fe2d.phasefield import PhaseFieldFracture
from fe2d.solvers.linear import Dirichlet
from fe2d.solvers.staggered import StaggeredSolver

NOTCHES, CALIBRATION = (12, 16, 20, 24, 28), 16
WIDTH, HEIGHT, THICKNESS, L = 80.0, 200.0, 3.0, 1.0
REFERENCE = common.RESULTS.parent / "reference" / "hocine2002_dent_arunachala2023.csv"
SHADES = ["#9ec5f4", "#6da7ec", "#3987e5", "#1c5cab", "#0d366b"]      # short to long notch


def experiment(a):
    """Displacement [mm] and force [kN]"""
    data = np.loadtxt(REFERENCE, delimiter=",", skiprows=3)
    return data[data[:, 0] == a, 1], data[data[:, 0] == a, 2] / 1e3


def rupture(u, F):
    """Displacement at which the force has dropped to half of its peak"""
    i = np.argmax(F)
    return np.interp(-F[i] / 2, -F[i:], u[i:])


def sheet(a, h, growth=1.3, band=3.0):
    """Left half, tensor-product mesh with spacing h within `band` of the ligament, notch at mid-height"""
    n = int(np.ceil(band / h))
    x = fm.graded_line(0, a - n * h, a, a, h, growth)
    x = np.concatenate([x, np.linspace(a, WIDTH / 2, round((WIDTH / 2 - a) / h) + 1)[1:]])
    y = fm.graded_line(0, HEIGHT / 2 - n * h, HEIGHT / 2 + n * h, HEIGHT, h, growth)
    return fm.cut(fm.tensor_product(x, y), HEIGHT / 2, a)


def simulate(a, mu, Gc, h=L / 5, l=L, t_end=80.0, step=2.0, min_step=0.02, stop=None, snapshots=(), band=3.0,
             **options):
    mesh = sheet(a, h, band=band)
    problem = PhaseFieldFracture(mesh, IncompressibleSheet(mu), Gc, l, thickness=THICKNESS)
    bottom, top = mesh.node_set("bottom"), mesh.node_set("top")
    bc = Dirichlet().fix(bottom, 0).fix(bottom, 1).fix(top, 0).fix(top, 1, 1.0).fix(mesh.node_set("right"), 0)
    result = StaggeredSolver(problem, bc, **options).run(t_end, step, min_step, step, stop=stop, snapshots=snapshots)
    out = {c: result[c] for c in plate.COLUMNS}
    for name in ("force", "work", "elastic", "surface", "history"):
        out[name] = 2 * out[name]                                      # both halves
    out["gap"] = out["work"] - out["elastic"] - out["surface"] + out["history"]
    return out | dict(mesh=mesh, state=result.state, snapshots=result.snapshots)


def elastic_sheet(a, t_end=80.0, h=0.5):
    """Curves for mu = 1 without damage (Gc -> infinity). F and the energy are proportional to mu."""
    out = simulate(a, 1.0, 1e9, h=h, t_end=t_end)
    return out["t"], out["force"], out["elastic"]


def energy_release_rate(curves, a, da=1.0):
    """G / mu = -dU/da / (2 t) at fixed displacement, two crack tips. Central difference."""
    return curves[a][0], -(curves[a + da][2] - curves[a - da][2]) / (2 * da) / (2 * THICKNESS)


def griffith_rupture(u, G, Gc):
    """Displacement at which G(a, u) reaches Gc"""
    if not G[0] < Gc < G[-1]:
        raise ValueError("G does not reach Gc within the computed displacements")
    return np.interp(Gc, G, u)


def calibrate(curves):
    u, F = experiment(CALIBRATION)
    loading = slice(0, np.argmax(F) + 1)
    f = np.interp(u[loading], *curves[CALIBRATION][:2])
    mu = f @ F[loading] / (f @ f)
    return mu, mu * np.interp(rupture(u, F), *energy_release_rate(curves, CALIBRATION))


def run(a, mu, Gc, u_c):
    name = f"rubber_a{a}"
    out = simulate(a, mu, Gc, stop=plate.progress(name), snapshots=(round(0.85 * u_c, 1),))
    common.save_csv(name, [*plate.COLUMNS, "gap"], np.column_stack([out[c] for c in [*plate.COLUMNS, "gap"]]).tolist())
    print(f"{name}: {len(out['mesh'].elems)} elements, {int(out['passes'].sum())} passes", flush=True)
    return out


def main():
    with ProcessPoolExecutor(3) as pool:
        lengths = [a + da for a in NOTCHES for da in (-1.0, 0, 1.0)]
        curves = dict(zip(lengths, pool.map(elastic_sheet, lengths)))
        mu, Gc = calibrate(curves)
        print(f"calibration, a = {CALIBRATION} mm: mu = {1e3 * mu:.4f} N/mm^2, Gc = {1e3 * Gc:.3f} N/mm")
        griffith = {}
        for a in NOTCHES:                                             # rupture where G(a, u) = Gc
            u, G = energy_release_rate(curves, a)
            griffith[a] = griffith_rupture(u, mu * G, Gc)
        outs = dict(zip(NOTCHES, pool.map(run, NOTCHES, [mu] * 5, [Gc] * 5, griffith.values())))

    rows = []
    print("\n a   peak [N] exp / FE        rupture [mm] exp / FE / Griffith       G at rupture  rms   gap before peak")
    for a, o in outs.items():
        u, F = experiment(a)
        i, j = np.argmax(F), np.argmax(o["force"])
        both = np.linspace(0, min(u[i], o["t"][j]), 200)
        rms = np.sqrt(np.mean((np.interp(both, o["t"], o["force"]) - np.interp(both, u[:i + 1], F[:i + 1]))**2)) / F[i]
        u_c, u_fe = rupture(u, F), rupture(o["t"], o["force"])
        G = mu * np.interp(u_c, *energy_release_rate(curves, a))
        rows.append([a, 1e3 * F[i], 1e3 * o["force"][j], o["force"][j] / F[i] - 1, u_c, u_fe, u_fe / u_c - 1, griffith[a],
                     1e3 * G, rms, np.abs(o["gap"][:j + 1]).max() / o["work"][j]])
        r = rows[-1]
        print(f"{a:3d}  {r[1]:6.2f} / {r[2]:6.2f} ({100 * r[3]:+5.1f} %)  {u_c:6.2f} / {u_fe:6.2f} ({100 * r[6]:+5.1f} %) / {r[7]:6.2f}"
              f"      {r[8]:.2f} N/mm    {100 * rms:.1f} %   {100 * r[10]:.2f} %")
    common.save_csv("rubber_sheet_summary", ["a", "F_exp", "F_fe", "error_F", "u_exp", "u_fe", "error_u", "u_griffith",
                                             "G_exp", "rms_loading", "gap_prepeak"], rows)
    common.save_csv("rubber_sheet_calibration", ["mu [N/mm^2]", "Gc [N/mm]"], [[1e3 * mu, 1e3 * Gc]])
    plot(outs, np.array(rows), mu, Gc)


def draw_sheet(ax, mesh, state, title):
    """Deformed sheet, both halves, loading direction horizontal, elements with d > 0.95 left out"""
    d = state.d[mesh.elems].mean(axis=1)
    x = mesh.nodes + state.u.reshape(-1, 2)
    for corner in (x, np.array([WIDTH, 0]) + x * [-1, 1]):
        field = PolyCollection(corner[mesh.elems[d < 0.95]][..., ::-1], array=d[d < 0.95], cmap="Blues", edgecolors="face",
                               linewidths=0.1, rasterized=True)
        field.set_clim(0, 1)
        ax.add_collection(field)
    ax.set(xlim=(-5, 265), ylim=(-5, 85), aspect="equal", title=title, xlabel="y [mm]", ylabel="x [mm]")
    ax.grid(False)
    return field


def plot(outs, rows, mu, Gc):
    fig, axes = common.figure(1, 4, f"Double-edge-notched rubber sheet, µ = {1e3 * mu:.3f} N/mm², Gc = {1e3 * Gc:.2f} N/mm "
                                    f"from a = {CALIBRATION} mm, l = 1 mm, h = l/5")
    for (a, o), color in zip(outs.items(), SHADES):
        u, F = experiment(a)
        axes[0].plot(u, 1e3 * F, color=common.INK, lw=1, ls="--", label="experiment" if a == 12 else None)
        axes[0].plot(o["t"], 1e3 * o["force"], color=color, label=f"FE, a = {a} mm")
    axes[0].set(title="Force-displacement curves", xlabel="displacement [mm]", ylabel="force [N]", ylim=(0, 62))
    axes[0].legend(loc="upper left", ncols=2)
    a, u_c, u_fe, u_g = rows[:, 0], rows[:, 4], rows[:, 5], rows[:, 7]
    axes[1].plot(a, u_c, "o", color=common.INK, label="experiment")
    axes[1].plot(a, u_g, "--", color=common.INK_2, lw=1, label="Griffith, G(a, u) = Gc")
    axes[1].plot(a, u_fe, "s-", color=common.SERIES[0], label="phase field")
    axes[1].plot(CALIBRATION, u_c[1], "o", ms=14, mfc="none", color=common.SERIES[1], label="used for the calibration")
    axes[1].set(title="Rupture displacement", xlabel="notch length a [mm]", ylabel="displacement [mm]", ylim=(30, 75))
    axes[1].legend(loc="lower left")
    o = outs[CALIBRATION]
    for key, color, label in (("work", common.INK, "external work W"), ("elastic", common.SERIES[0], "elastic"),
                              ("surface", common.SERIES[1], "surface"), ("history", "#8b5fd3", "surplus of the history field"),
                              ("gap", common.SERIES[2], "released in jumps (gap)")):
        axes[2].plot(o["t"], o[key], color=color, label=label)
    axes[2].set(title=f"Energy balance, a = {CALIBRATION} mm", xlabel="displacement [mm]", ylabel="energy [J]")
    axes[2].legend(loc="upper left")
    field = draw_sheet(axes[3], o["mesh"], o["snapshots"][0], f"Deformed sheet, u = {o['snapshots'][0].t:.1f} mm")
    fig.colorbar(field, ax=axes[3], label="d", shrink=0.45)
    common.save_figure(fig, "rubber_sheet")


if __name__ == "__main__":
    main()
