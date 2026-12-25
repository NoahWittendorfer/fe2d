"""Parametric shapes: size of the part and element size -> mesh with named edges.

Lengths in mm. Every shape has a list of parameters for the input form and a function that
returns a Q4 mesh; `refine` describes where a crack is expected.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np

from fe2d import mesh as fm
from fe2d.elements import Q4


class InputError(ValueError):
    """The input cannot be calculated; the message is shown to the user."""


@dataclass(frozen=True)
class Shape:
    name: str
    parameters: list                 # (key, label, default)
    build: Callable                  # (p, h, band) -> Q4 mesh; band: half width of the fine zone at a notch
    check: Callable                  # p -> message or None
    smallest: Callable               # p -> smallest dimension, for the default element size
    area: Callable
    edges: dict                      # edge name -> label


def _need(*conditions):
    return next((message for ok, message in conditions if not ok), None)


# --- structured shapes --------------------------------------------------------------------------
def _count(length, h, least=2):
    return max(least, int(np.ceil(length / h - 1e-6)))


def _plate(p, h, band):
    return fm.rectangle(_count(p["L"], h), _count(p["H"], h), p["L"], p["H"])


def _tapered(p, h, band):
    """Height varies linearly from H1 at the left to H2 at the right, symmetric about the axis."""
    mesh = fm.rectangle(_count(p["L"], h), _count(max(p["H1"], p["H2"]), h), p["L"], 1.0)
    x, r = mesh.nodes.T
    height = p["H1"] + (p["H2"] - p["H1"]) * x / p["L"]
    y = max(p["H1"], p["H2"]) / 2 + (r - 0.5) * height
    return fm.Mesh(np.stack([x, y], axis=1), mesh.elems, Q4, mesh.edges)


def _line_through(c, lo, hi, end, h, growth):
    """Grid lines on [0, end] through c, spacing h between lo and hi, growing outside"""
    left = fm.graded_line(0, max(lo, 0), c, c, h, growth)
    right = fm.graded_line(c, c, min(hi, end), end, h, growth)
    return np.concatenate([left, right[1:]])


def _notched(p, h, band):
    """Sharp notch from the left edge at mid-height. With `band` the zone from the tip to the right
    edge is fine (crack growth), otherwise only the surroundings of the tip."""
    W, H, a = p["W"], p["H"], p["a"]
    if band is None:                                              # stress analysis: fine at the tip only
        fine = min(h, a / 8, (W - a) / 8) / 4
        x = _line_through(a, a - 4 * fine, a + 4 * fine, W, fine, 1.25)
        y = _line_through(H / 2, H / 2 - 4 * fine, H / 2 + 4 * fine, H, fine, 1.25)
    else:
        x = _line_through(a, a - band, W, W, h, 1.3)
        y = _line_through(H / 2, H / 2 - band, H / 2 + band, H, h, 1.3)
    return fm.cut(fm.tensor_product(x, y), H / 2, a)


# --- shapes meshed with gmsh ----------------------------------------------------------------------
def _gmsh(draw, h, fine=(), h_fine=None):
    """draw(geo) returns {edge name: curves} and the closed loops. Only quadrilaterals: gmsh splits each
    element of a first mesh into elements of half the size, hence the target size 2 h."""
    import gmsh

    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        names, loops, curves = draw(gmsh.model.geo)
        gmsh.model.geo.addPlaneSurface([gmsh.model.geo.addCurveLoop(loop) for loop in loops])
        gmsh.model.geo.synchronize()
        for name, members in names.items():
            gmsh.model.addPhysicalGroup(1, members, name=name)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 2 * h)
        if curves:                                                # finer towards holes and fillets
            field = gmsh.model.mesh.field
            distance, size = field.add("Distance"), field.add("Threshold")
            field.setNumbers(distance, "CurvesList", curves)
            field.setNumber(distance, "Sampling", 100)
            for option, value in (("InField", distance), ("SizeMin", 2 * h_fine), ("SizeMax", 2 * h),
                                  ("DistMin", 0), ("DistMax", 8 * h)):
                field.setNumber(size, option, value)
            field.setAsBackgroundMesh(size)
        for option, value in (("MeshSizeExtendFromBoundary", 0), ("MeshSizeFromPoints", 0), ("Algorithm", 8),
                              ("RecombineAll", 1), ("SubdivisionAlgorithm", 1)):
            gmsh.option.setNumber("Mesh." + option, value)
        gmsh.model.mesh.generate(2)
        return fm.from_gmsh()
    finally:
        gmsh.finalize()


def _polygon(geo, points):
    tags = [geo.addPoint(x, y, 0) for x, y in points]
    return tags, [geo.addLine(a, b) for a, b in zip(tags, tags[1:] + tags[:1])]


def _hole(p, h, band):
    W, H, r, x, y = p["W"], p["H"], p["D"] / 2, p["x"], p["y"]

    def draw(geo):
        _, (bottom, right, top, left) = _polygon(geo, [(0, 0), (W, 0), (W, H), (0, H)])
        centre = geo.addPoint(x, y, 0)
        rim = [geo.addPoint(x + r * c, y + r * s, 0) for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1))]
        arcs = [geo.addCircleArc(a, centre, b) for a, b in zip(rim, rim[1:] + rim[:1])]
        names = {"bottom": [bottom], "right": [right], "top": [top], "left": [left], "hole": arcs}
        return names, [[bottom, right, top, left], arcs], arcs
    return _gmsh(draw, h, h_fine=h if band else min(h, r / 6))


def _bracket(p, h, band):
    """L-shape: vertical arm at the left, horizontal arm at the bottom, fillet in the inner corner"""
    W, H, b, r = p["W"], p["H"], p["b"], p["r"]

    def draw(geo):
        if r > 0:
            corner = [(b + r, b), (b, b + r)]
        else:
            corner = [(b, b)]
        tags, lines = _polygon(geo, [(0, 0), (W, 0), (W, b), *corner, (b, H), (0, H)])
        names = {"bottom": [lines[0]], "right": [lines[1]], "top": [lines[-2]], "left": [lines[-1]]}
        if r == 0:
            names["inner"] = [lines[2], lines[3]]
            return names, [lines], []
        arc = geo.addCircleArc(tags[3], geo.addPoint(b + r, b + r, 0), tags[4])
        geo.remove([(1, lines[3])])
        lines[3] = arc
        names["inner"] = [lines[2], arc, lines[4]]
        return names, [lines], [arc]
    return _gmsh(draw, h, h_fine=h if band else min(h, r / 5) if r > 0 else h)


def curved(kind, p):
    """Circular arcs of the shape as (edge name, centre, radius), to place the midside nodes on them"""
    if kind == "hole":
        return [("hole", (p["x"], p["y"]), p["D"] / 2)]
    if kind == "bracket" and p["r"] > 0:
        return [("inner", (p["b"] + p["r"], p["b"] + p["r"]), p["r"])]
    return []


SIDES = {"left": "Left edge", "right": "Right edge", "top": "Top edge", "bottom": "Bottom edge"}
SHAPES = {
    "plate": Shape("Beam or plate", [("L", "Length", 200.0), ("H", "Height", 20.0)], _plate, lambda p: None,
                   lambda p: min(p["L"], p["H"]), lambda p: p["L"] * p["H"], SIDES),
    "tapered": Shape("Tapered beam", [("L", "Length", 200.0), ("H1", "Height left", 40.0), ("H2", "Height right", 15.0)],
                     _tapered, lambda p: None, lambda p: min(p["L"], p["H1"], p["H2"]),
                     lambda p: p["L"] * (p["H1"] + p["H2"]) / 2, SIDES),
    "hole": Shape("Plate with a hole", [("W", "Width", 100.0), ("H", "Height", 60.0), ("D", "Hole diameter", 20.0),
                                        ("x", "Hole centre x", 50.0), ("y", "Hole centre y", 30.0)], _hole,
                  lambda p: _need((p["D"] / 2 < min(p["x"], p["W"] - p["x"], p["y"], p["H"] - p["y"]) * 0.98,
                                   "The hole must lie inside the plate.")),
                  lambda p: min(p["W"], p["H"]), lambda p: p["W"] * p["H"] - np.pi * p["D"]**2 / 4,
                  SIDES | {"hole": "Hole"}),
    "bracket": Shape("L-bracket", [("W", "Width", 100.0), ("H", "Height", 100.0), ("b", "Arm thickness", 25.0),
                                   ("r", "Fillet radius", 10.0)], _bracket,
                     lambda p: _need((p["b"] + p["r"] < 0.95 * min(p["W"], p["H"]),
                                      "Arm thickness plus fillet radius must be smaller than width and height.")),
                     lambda p: 2 * p["b"], lambda p: p["b"] * (p["W"] + p["H"] - p["b"]),
                     {"left": "Left edge", "right": "End of the horizontal arm", "top": "End of the vertical arm",
                      "bottom": "Bottom edge", "inner": "Inner edge"}),
    "notched": Shape("Notched plate", [("W", "Width", 100.0), ("H", "Height", 100.0), ("a", "Notch length", 50.0)], _notched,
                     lambda p: _need((p["a"] < 0.95 * p["W"], "The notch must be shorter than the plate is wide.")),
                     lambda p: min(p["W"], p["H"]), lambda p: p["W"] * p["H"], SIDES),
}
MAY_BE_ZERO = {"r"}


def parameters(kind, values):
    """Checked parameters of a shape"""
    if kind not in SHAPES:
        raise InputError("Unknown shape.")
    p = {}
    for key, label, _ in SHAPES[kind].parameters:
        try:
            p[key] = float(values[key])
        except (KeyError, TypeError, ValueError):
            raise InputError(f"{label}: please enter a number.") from None
        if not np.isfinite(p[key]) or p[key] < 0 or (p[key] == 0 and key not in MAY_BE_ZERO):
            raise InputError(f"{label} must be positive.")
        if p[key] > 1e5 or 0 < p[key] < 1e-3:
            raise InputError(f"{label} must be between 0.001 and 100 000 mm.")
    message = SHAPES[kind].check(p)
    if message:
        raise InputError(message)
    return p


def element_size(kind, p, fineness):
    """Default element size: at least four elements across the smallest dimension"""
    medium = min(SHAPES[kind].smallest(p) / 4, np.sqrt(SHAPES[kind].area(p) / 800))
    return medium * {"coarse": 2.0, "medium": 1.0, "fine": 0.5}[fineness]
