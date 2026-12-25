"""The application's calculation layer against analytical solutions, equilibrium and wrong input."""
import copy

import numpy as np
import pytest

from fe2d_app.model import InputError, build_mesh, solve
from fe2d_app.shapes import SHAPES


def project(kind="plate", analysis="linear", edges=None, **changes):
    shape = {"kind": kind} | {key: default for key, _, default in SHAPES[kind].parameters}
    p = dict(shape=shape, analysis=analysis, plane="stress", thickness=1.0, fineness="medium",
             material=dict(E=210000, nu=0.3, Gc=2.7), fracture=dict(model="small", split="amor", path="straight", l=4.0),
             edges=edges or {"left": {"type": "clamped"}, "right": {"type": "force", "Fx": 0, "Fy": -100}})
    p = copy.deepcopy(p)
    for key, value in changes.items():
        p[key] = p[key] | value if isinstance(value, dict) and key != "edges" else value
    return p


def run(p):
    out = dict(frames=[], notes=[])

    def emit(kind, **data):
        if kind == "frame":
            out["frames"].append(data)
        elif kind == "mesh":
            out.update(data)
        elif kind == "note":
            out["notes"].append(data["text"])
    solve(p, emit)
    out["nodes"] = np.array(out["mesh"]["nodes"])
    return out


def field(out, name, frame=-1):
    return out["frames"][frame]["values"][out["fields"].index(name)]


def at(out, x, y):
    return int(np.argmin(np.linalg.norm(out["nodes"] - [x, y], axis=1)))


def test_cantilever_against_timoshenko():
    """v = F L^3 / (3 E I) + 6 F L / (5 G A); the clamp also suppresses the warping, hence 0.5 %"""
    out = run(project(thickness=5.0))
    E, G, I, A = 210000, 210000 / 2.6, 5 * 20**3 / 12, 100
    exact = 100 * 200**3 / (3 * E * I) + 6 * 100 * 200 / (5 * G * A)
    assert np.isclose(-field(out, "uy")[at(out, 200, 10)], exact, rtol=5e-3)
    # bending stress F (L - x) y / I in the middle of the beam, away from both ends
    assert np.isclose(field(out, "s11")[at(out, 100, 20)], 100 * 100 * 10 / I, rtol=5e-3)


@pytest.mark.parametrize("kind", ["plate", "tapered", "hole", "bracket", "notched"])
def test_reactions_balance_the_loads(kind):
    edges = {"left": {"type": "clamped"}, "right": {"type": "force", "Fx": 30, "Fy": -100}, "top": {"type": "pressure", "p": 0.5}}
    out = run(project(kind, edges=edges, thickness=2.0))
    frame = out["frames"][-1]
    total = np.array(frame["reactions"]["left"]) + sum(np.array(f) for f in frame["applied"].values())
    assert np.allclose(total, 0, atol=1e-6 * 100)
    p = SHAPES[kind].parameters
    width = {"plate": 200, "hole": 100, "bracket": 25, "notched": 100}.get(kind)
    if width:                                                     # pressure pushes against the part, here downwards
        assert np.allclose(frame["applied"]["top"], [0, -0.5 * width * 2], atol=1e-6)
    assert p


def test_stress_concentration_at_a_hole():
    """Tension, d/W = 1/3: Kt = 2 + (1 - d/W)^3 = 2.296 on the net section (Heywood), about 2.30 in Peterson"""
    edges = {"left": {"type": "fix_x"}, "bottom": {"type": "free"}, "right": {"type": "force", "Fx": 4000, "Fy": 0}}
    p = project("hole", edges=edges, shape={"W": 200, "x": 100}, fineness="fine")
    p["edges"]["left"] = {"type": "clamped"}
    out = run(p)
    assert np.isclose(field(out, "s11")[at(out, 100, 40)], 2.30 * 4000 / 40, rtol=0.02)


def test_pressure_in_a_hole_opens_it():
    out = run(project("hole", edges={"left": {"type": "clamped"}, "hole": {"type": "pressure", "p": 10}}))
    r = out["nodes"] - [50, 30]
    rim = np.isclose(np.linalg.norm(r, axis=1), 10)
    assert rim.sum() > 20                                          # midside nodes lie on the circle as well
    u = np.stack([field(out, "ux"), field(out, "uy")], axis=1)
    middle = u[rim].mean(axis=0)
    assert np.all(np.sum((u[rim] - middle) * r[rim], axis=1) > 0)
    assert np.isclose(field(out, "s1")[rim].max(), 10 * 1.6, rtol=0.35)   # infinite plate: s_theta = p, finite plate more


def test_large_deflection_matches_a_direct_calculation():
    """Same beam as in a script with fe2d (40 x 4 Q8): tip (-17.983, -52.275) mm"""
    p = project(analysis="large", plane="strain", shape={"L": 100, "H": 10}, material={"E": 10}, thickness=1.0,
                edges={"left": {"type": "clamped"}, "right": {"type": "force", "Fx": 0, "Fy": -0.2}})
    out = run(p)
    tip = at(out, 100, 5)
    assert np.allclose([field(out, "ux")[tip], field(out, "uy")[tip]], [-17.983, -52.275], rtol=1e-3)
    assert np.allclose(out["frames"][-1]["reactions"]["left"], [0, 0.2], atol=1e-6)
    assert len(out["frames"]) == 11 and out["frames"][0]["u_max"] == 0


def test_rubber_sheet_in_uniaxial_tension():
    """Incompressible neo-Hookean, plane stress: P = mu (lambda - lambda^-2), mu = E / 3"""
    edges = {"left": {"type": "fix_x"}, "bottom": {"type": "fix_y"}, "right": {"type": "displacement", "ux": 100, "uy": ""}}
    out = run(project(analysis="large", shape={"L": 100, "H": 40}, material={"E": 3.0}, edges=edges, thickness=2.0))
    frame = out["frames"][-1]
    assert np.isclose(frame["force"], 1.0 * (2 - 2**-2) * 40 * 2, rtol=1e-6) and np.isclose(frame["displacement"], 100)
    assert np.allclose(field(out, "s11"), 2 * (2 - 2**-2), rtol=1e-5)              # Cauchy stress = lambda P


def test_nearly_incompressible_plane_strain_uses_fbar():
    p = project(analysis="large", plane="strain", material={"E": 3.0, "nu": 0.499})
    assert build_mesh(p)[0].element.name == "Q4"
    assert build_mesh(project(analysis="large", plane="strain"))[0].element.name == "Q8"


@pytest.mark.parametrize("model, E, Gc, u", [("small", 210000, 2.7, 0.12),
                                              pytest.param("rubber", 0.7, 2.16, 90.0, marks=pytest.mark.slow)])
def test_notched_plate_breaks(model, E, Gc, u):
    edges = {"bottom": {"type": "clamped"}, "top": {"type": "displacement", "ux": 0 if model == "rubber" else "", "uy": u}}
    out = run(project("notched", "fracture", edges, material={"E": E, "Gc": Gc}, fineness="coarse",
                      fracture={"model": model, "l": 10.0}))
    force = np.array([f["force"] for f in out["frames"]])
    assert force[-1] < 0.02 * force.max() and "broken" in out["notes"][0]
    peak = out["frames"][int(np.argmax(force))]
    assert np.allclose(np.array(peak["reactions"]["bottom"]) + peak["reactions"]["top"], 0, atol=1e-3 * force.max())
    assert field(out, "d").max() > 0.95 and field(out, "d", 0).max() == 0


@pytest.mark.parametrize("change, message", [
    (dict(edges={"right": {"type": "force", "Fx": 1}}), "freely"),
    (dict(edges={"left": {"type": "fix_x"}, "right": {"type": "force", "Fx": 1}}), "freely"),
    (dict(edges={"left": {"type": "clamped"}}), "no load"),
    (dict(edges={"left": {"type": "clamped"}, "right": {"type": "force"}}), "enter a force"),
    (dict(edges={"left": {"type": "clamped"}, "right": {"type": "displacement"}}), "enter a displacement"),
    (dict(material={"nu": 0.5}), "Poisson"), (dict(material={"E": "abc"}), "Young"), (dict(thickness=0), "Thickness"),
    (dict(shape={"L": -1}), "Length"), (dict(shape={"H": float("nan")}), "Height"),
    (dict(analysis="fracture"), "prescribed displacements"),
    (dict(analysis="fracture", fracture={"l": 0.05}), "elements"),
])
def test_wrong_input_is_explained(change, message):
    with pytest.raises(InputError, match=message):
        run(project(**change))
