"""Shared setup of the single-edge notched plate, 1 x 1 mm with a sharp notch from (0, 0.5) to (0.5, 0.5) mm.

Material and loading: Miehe, Hofacker & Welschinger, CMAME 199 (2010) 2765-2778:
lambda = 121.15, mu = 80.77 kN/mm^2, Gc = 2.7e-3 kN/mm, plane strain.
Tension: bottom fixed, top u_y = t, u_x free. Shear: bottom fixed, top u_x = t, u_y = 0,
sides u_y = 0.

The paper was not accessible. The reference curves below were digitised by the authors of
PhaseFieldX (github.com/CastillonMiguel/phasefieldx) without stating figure, l or split:
UNVERIFIED, copied to benchmarks/reference/. The edge conditions
follow from the elastic slope of these curves: see tests/test_notched_plate.py.
"""
import time
from pathlib import Path

import numpy as np
from matplotlib.collections import PolyCollection

import _common as common
from fe2d import mesh as fm
from fe2d.io import write_vtu
from fe2d.materials.split import SPLITS
from fe2d.phasefield import PhaseFieldFracture
from fe2d.solvers.linear import Dirichlet
from fe2d.solvers.staggered import StaggeredSolver

LAM, MU, GC = 121.15, 80.77, 2.7e-3


def tension_mesh(h, l, growth=1.3):
    """Tensor-product mesh, spacing h within 2 l of the crack path y = 0.5, x > 0.5."""
    n = int(np.ceil(2 * l / h))
    x = fm.graded_line(0, 0.5 - n * h, 0.5, 0.5, h, growth)
    x = np.concatenate([x, np.linspace(0.5, 1, int(np.ceil(0.5 / h - 1e-9)) + 1)[1:]])
    y = fm.graded_line(0, 0.5 - n * h, 0.5 + n * h, 1, h, growth)
    return fm.cut(fm.tensor_product(x, y), 0.5, 0.5)


def shear_mesh(h, paths, width, h_max=0.05):
    """Unstructured Q4 mesh (gmsh), spacing h within `width` of the polylines `paths`.

    The size grows linearly to h_max at distance width + 0.3 mm. The notch is a
    line embedded in the mesh, which is opened by fm.cut. gmsh finally splits all its elements
    into quadrilaterals of half the size, hence the target size 2 h.
    """
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        geo = gmsh.model.geo
        corner = {name: geo.addPoint(x, y, 0) for name, x, y in (
            ("mouth", 0, 0.5), ("bl", 0, 0), ("br", 1, 0), ("tr", 1, 1), ("tl", 0, 1), ("tip", 0.5, 0.5))}
        order = ["mouth", "bl", "br", "tr", "tl", "mouth"]
        lines = [geo.addLine(corner[a], corner[b]) for a, b in zip(order[:-1], order[1:])]
        surface = geo.addPlaneSurface([geo.addCurveLoop(lines)])
        notch = geo.addLine(corner["mouth"], corner["tip"])
        guides = []
        for path in paths:
            points = [geo.addPoint(x, y, 0) for x, y in path]
            guides += [geo.addLine(a, b) for a, b in zip(points[:-1], points[1:])]
        geo.synchronize()
        gmsh.model.mesh.embed(1, [notch], 2, surface)
        for name, members in (("left", [lines[0], lines[4]]), ("bottom", [lines[1]]), ("right", [lines[2]]),
                              ("top", [lines[3]])):
            gmsh.model.addPhysicalGroup(1, members, name=name)
        field = gmsh.model.mesh.field
        distance, size = field.add("Distance"), field.add("Threshold")
        field.setNumbers(distance, "CurvesList", guides)
        field.setNumber(distance, "Sampling", 200)
        for option, value in (("InField", distance), ("SizeMin", 2 * h), ("SizeMax", 2 * h_max),
                              ("DistMin", width), ("DistMax", width + 0.3)):
            field.setNumber(size, option, value)
        field.setAsBackgroundMesh(size)
        for option, value in (("MeshSizeExtendFromBoundary", 0), ("MeshSizeFromPoints", 0), ("Algorithm", 8),
                              ("RecombineAll", 1), ("SubdivisionAlgorithm", 1)):
            gmsh.option.setNumber("Mesh." + option, value)
        gmsh.model.mesh.generate(2)
        return fm.cut(fm.from_gmsh(), 0.5, 0.5)
    finally:
        gmsh.finalize()


def conditions(mesh, case):
    bottom, top = mesh.node_set("bottom"), mesh.node_set("top")
    bc = Dirichlet().fix(bottom, 0).fix(bottom, 1)
    if case == "tension":
        return bc.fix(top, 1, 1.0)
    sides = np.union1d(mesh.node_set("left"), mesh.node_set("right"))
    return bc.fix(sides, 1).fix(top, 0, 1.0).fix(top, 1).fix(bottom, 1)


def reference(case):
    """Digitised curve (u, F), see above."""
    path = Path(__file__).resolve().parent / "reference" / f"miehe2010_{case}_phasefieldx.csv"
    return np.loadtxt(path, delimiter=",", skiprows=3).T


def broken(records, fraction=0.02):
    """Stop once the force has dropped below a fraction of its peak."""
    return records[-1]["force"] < fraction * max(r["force"] for r in records)


COLUMNS = ["t", "force", "work", "elastic", "surface", "history", "d_max", "passes", "step"]


def progress(name, every=10):
    """Stop criterion that also prints every tenth step."""
    def stop(records):
        if len(records) % every == 0:
            r = records[-1]
            print(f"  {name}: step {len(records) - 1}, u = {r['t']:.5f} mm, F = {r['force']:.4f} kN", flush=True)
        return broken(records)
    return stop


def simulate(name, mesh, case, split, l, t_end, step, min_step, k=1e-7, vtu=False, **options):
    """Run one case; saves <name>.csv and returns the curves and the final phase field."""
    start = time.perf_counter()
    problem = PhaseFieldFracture(mesh, SPLITS[split](LAM, MU), GC, l, k)
    solver = StaggeredSolver(problem, conditions(mesh, case), **options)
    result = solver.run(t_end, step, min_step, step, stop=progress(name))
    out = {c: result[c] for c in COLUMNS}
    out |= dict(name=name, d=result.state.d, nodes=mesh.nodes, elems=mesh.elems, l=l, split=split,
                gap=out["work"] - out["elastic"] - out["surface"] + out["history"], seconds=time.perf_counter() - start,
                rejected=result.rejected, crack_energy=crack_surface_energy(solver, result.state.H))
    common.save_csv(name, [*COLUMNS, "gap"], np.column_stack([out[c] for c in [*COLUMNS, "gap"]]).tolist())
    if vtu:
        write_vtu(common.RESULTS / f"{name}.vtu", mesh, result.state.u, point_data={"d": result.state.d})
    i = np.argmax(out["force"])
    print(f"{name:28s} {len(mesh.elems):6d} elements  peak {out['force'][i]:.4f} kN at {out['t'][i]:.5f} mm"
          f"  {int(out['passes'].sum()):5d} passes  {len(out['t']) - 1:4d} steps  {out['seconds']:5.0f} s", flush=True)
    return out


def crack_surface_energy(solver, H):
    """int Gc gamma dV of every element for the crack alone.

    AT2 also damages the intact plate a little (d of about 0.04 at the peak load), which adds up
    over the whole area. Therefore d is solved again with H only where 2 H l / Gc > 50 (d > 0.98).
    """
    p = solver.problem
    H = np.where(2 * H * p.l / p.Gc > 50, H, 0)
    d_e = solver.solve_d(p.phase_field_matrices(H), p.phase_field_load(H))[p.mesh.elems]
    return 0.5 * np.einsum("ea,eab,eb->e", d_e, p.K_gamma, d_e)


def crack_energy_per_length(out, x1, x2):
    """Surface energy in x1 < x < x2 per length and Gc, for a crack along x on a tensor-product
    mesh. Theory for a crack localised in one element row: 1 + h/(2 l)."""
    x = out["nodes"][out["elems"], 0]
    inside = (x.min(axis=1) > x1 - 1e-9) & (x.max(axis=1) < x2 + 1e-9)
    length = x[inside].max() - x[inside].min()
    return out["crack_energy"][inside].sum() / (GC * length)


def report(outs, case):
    """Peak force and pre-peak curve against the digitised reference."""
    u_ref, F_ref = reference(case)
    i = np.argmax(F_ref)
    rows = []
    print(f"\nreference (unverified): peak {F_ref[i]:.4f} kN at {u_ref[i]:.5f} mm")
    for o in outs:
        j = np.argmax(o["force"])
        before = o["t"] <= 0.9 * u_ref[i]
        rms = np.sqrt(np.mean((o["force"][before] - np.interp(o["t"][before], u_ref, F_ref))**2)) / F_ref[i]
        drop = np.diff(o["gap"])
        rows.append([o["name"], o["split"], o["l"], o["force"][j], o["force"][j] / F_ref[i] - 1, o["t"][j],
                     o["t"][j] / u_ref[i] - 1, rms, np.abs(o["gap"][:j + 1]).max() / o["work"][j], drop.max() / o["work"][-1]])
        print(f"{o['name']:28s} peak {rows[-1][3]:.4f} kN ({100 * rows[-1][4]:+.1f} %) at {rows[-1][5]:.5f} mm"
              f" ({100 * rows[-1][6]:+.1f} %), pre-peak rms {100 * rms:.1f} % of the peak,"
              f" energy gap before the peak {100 * rows[-1][8]:.2f} %, largest jump {100 * rows[-1][9]:.1f} % of the work")
    common.save_csv(f"notched_{case}_summary", ["name", "split", "l", "F_peak", "rel_error_F", "u_peak", "rel_error_u",
                                                "rms_prepeak", "gap_prepeak", "largest_jump"], rows)
    return rows


def draw_crack(ax, out, title):
    field = PolyCollection(out["nodes"][out["elems"]], array=out["d"][out["elems"]].mean(axis=1), cmap="Blues",
                           edgecolors="face", linewidths=0.1, rasterized=True)
    field.set_clim(0, 1)
    ax.add_collection(field)
    ax.plot([0, 0.5], [0.5, 0.5], color=common.INK, lw=1)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", title=title, xlabel="x [mm]", ylabel="y [mm]")
    ax.grid(False)
    return field


def draw_energies(ax, out, title):
    scale = 1e3                                                      # kN mm = J, plotted in mJ
    for key, color, label in (("work", common.INK, "external work W"), ("elastic", common.SERIES[0], "elastic"),
                              ("surface", common.SERIES[1], "surface"),
                              ("history", "#8b5fd3", "surplus of the history field"),
                              ("gap", common.SERIES[2], "released in jumps (gap)")):
        ax.plot(1e3 * out["t"], scale * out[key], color=color, label=label)
    ax.set(title=title, xlabel="displacement [µm]", ylabel="energy [mJ]")
