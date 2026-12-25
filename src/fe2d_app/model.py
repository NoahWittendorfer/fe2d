"""From the input form to fe2d and back.

Input in mm, N and N/mm^2 (MPa), fracture toughness in N/mm; the solver works in kN and kN/mm^2.
`solve` calls emit(kind, **data) for the mesh, for every load step ("frame") and for notes, so that
the results appear while the calculation runs.
"""
import numpy as np

from fe2d import mesh as fm
from fe2d.assembly import Quadrature, displacement_gradient, stiffness, traction
from fe2d.elements import Q4, Q8
from fe2d.hyperelastic import FBar, TotalLagrangian
from fe2d.materials.elastic import LinearElastic
from fe2d.materials.finite_split import IncompressibleSheet
from fe2d.materials.neo_hookean import NeoHookean, cauchy_stress
from fe2d.materials.split import AmorSplit, MieheSplit
from fe2d.phasefield import PhaseFieldFracture
from fe2d.solvers.linear import Dirichlet, solve_linear
from fe2d.solvers.newton import solve_nonlinear
from fe2d.solvers.staggered import RunFailed, StaggeredSolver

from . import shapes
from .shapes import SHAPES, InputError

LIMITS = {"linear": 40000, "large": 10000, "fracture": 45000}                   # elements
CONDITIONS = ("free", "clamped", "fix_x", "fix_y", "displacement", "force", "pressure")
STRESSES = ["s11", "s22", "s12", "s1"]
MPA, NEWTON = 1e3, 1e3                                                          # per kN/mm^2, per kN


def number(value, label, low=None, high=None, strict=True):
    """Checked number; the limits are excluded unless strict = False"""
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise InputError(f"{label}: please enter a number.") from None
    outside = not np.isfinite(x) or (low is not None and (x <= low if strict else x < low)) or (high is not None and x >= high)
    if outside:
        limits = [f"{'greater than' if strict else 'at least'} {low:g}"] if low is not None else []
        limits += [f"less than {high:g}"] if high is not None else []
        raise InputError(f"{label} must be " + (" and ".join(limits) or "a finite number") + ".")
    return x


# --- mesh -------------------------------------------------------------------------------------------
def oriented(mesh):
    """Boundary edges with the body on their left, as traction() needs them for the outward normal"""
    directed = np.stack([mesh.elems, np.roll(mesh.elems, -1, axis=1)], axis=2).reshape(-1, 2)
    keys = np.sort(directed[:, 0] * mesh.n_nodes + directed[:, 1])

    def turn(edge):
        key = edge[:, 0] * mesh.n_nodes + edge[:, 1]
        found = keys[np.minimum(np.searchsorted(keys, key), len(keys) - 1)] == key
        return np.where(found[:, None], edge, edge[:, ::-1])
    return fm.Mesh(mesh.nodes, mesh.elems, mesh.element, {name: turn(e) for name, e in mesh.edges.items()})


def with_midside_nodes(mesh, kind, p):
    """Q8 mesh; midside nodes on circular edges are moved onto the circle"""
    mesh = fm.to_q8(mesh)
    for name, centre, radius in shapes.curved(kind, p):
        edge = mesh.edges[name]
        on_arc = np.all(np.abs(np.linalg.norm(mesh.nodes[edge[:, :2]] - centre, axis=2) - radius) < 1e-6 * radius, axis=1)
        middle = edge[on_arc, 2]
        r = mesh.nodes[middle] - centre
        mesh.nodes[middle] = centre + radius * r / np.linalg.norm(r, axis=1)[:, None]
    return mesh


def build_mesh(project):
    """Mesh for the shape and analysis, and the element size h (along the crack path for fracture)"""
    kind, analysis = project["shape"]["kind"], project["analysis"]
    if analysis not in LIMITS:
        raise InputError("Unknown analysis.")
    p = shapes.parameters(kind, project["shape"])
    fineness = project.get("fineness", "medium")
    if fineness not in ("coarse", "medium", "fine"):
        raise InputError("Unknown mesh setting.")
    band = None
    if analysis == "fracture":
        l = number(project["fracture"].get("l"), "Crack width l", 0)
        h = l / {"coarse": 3, "medium": 5, "fine": 8}[fineness]
        band = max(p.values()) if project["fracture"].get("path") == "unknown" else 3 * l
        area = SHAPES[kind].area(p)
        expected = area / h**2
        if kind == "notched":
            expected = min(expected, (p["W"] - p["a"] + band) * 2 * band / h**2)
    else:
        h = shapes.element_size(kind, p, fineness)
        expected = SHAPES[kind].area(p) / h**2
    if expected > 1.3 * LIMITS[analysis]:
        raise InputError(_too_fine(expected, analysis))
    mesh = oriented(SHAPES[kind].build(p, h, band))
    if len(mesh.elems) > LIMITS[analysis]:
        raise InputError(_too_fine(len(mesh.elems), analysis))
    if analysis == "linear" or (analysis == "large" and not _nearly_incompressible(project)):
        mesh = with_midside_nodes(mesh, kind, p)
    return mesh, h


def _too_fine(n, analysis):
    advice = "a larger crack width l or a coarser mesh" if analysis == "fracture" else "a coarser mesh"
    return f"This needs about {n:,.0f} elements, more than the limit of {LIMITS[analysis]:,}. Choose {advice}.".replace(",", " ")


def _nearly_incompressible(project):
    """F-bar elements for plane strain with nu > 0.45, where standard elements lock"""
    return project["plane"] == "strain" and number(project["material"].get("nu"), "Poisson's ratio", 0, 0.5, False) > 0.45


# --- supports and loads -----------------------------------------------------------------------------
class Conditions:
    """Dirichlet conditions, nodal loads [kN] and the edge that owns each prescribed DOF"""

    def __init__(self, project, mesh, thickness):
        self.mesh, self.bc, self.owner = mesh, Dirichlet(), {}
        self.load, self.edge_load = np.zeros(mesh.n_dofs), {}
        edges = {name: project["edges"].get(name, {}) for name in mesh.edges}
        kinds = {name: e.get("type", "free") for name, e in edges.items()}
        if any(k not in CONDITIONS for k in kinds.values()):
            raise InputError("Unknown edge condition.")
        labels = SHAPES[project["shape"]["kind"]].edges
        # supports last: at a corner shared with a displaced edge the support wins
        for name in sorted(edges, key=lambda name: kinds[name] != "displacement"):
            e, kind, label = edges[name], kinds[name], labels[name]
            if kind == "displacement":
                given = [i for i in (0, 1) if e.get("u" + "xy"[i]) not in (None, "")]
                if not given:
                    raise InputError(f"{label}: enter a displacement in x or y.")
                for i in given:
                    self._fix(name, i, number(e["u" + "xy"[i]], f"{label}, displacement"))
            elif kind in ("clamped", "fix_x", "fix_y"):
                for i in {"clamped": (0, 1), "fix_x": (0,), "fix_y": (1,)}[kind]:
                    self._fix(name, i, 0.0)
            elif kind == "force":
                F = np.array([number(e.get(c) or 0, f"{label}, force") for c in ("Fx", "Fy")]) / NEWTON
                if not F.any():
                    raise InputError(f"{label}: enter a force in x or y.")
                self._add(name, traction(mesh, name, F / (self._length(name) * thickness), thickness))
            elif kind == "pressure":
                pressure = number(e.get("p"), f"{label}, pressure") / MPA
                if pressure == 0:
                    raise InputError(f"{label}: enter a pressure.")
                self._add(name, traction(mesh, name, lambda X, n: -pressure * n, thickness))
        self.kinds = kinds
        self._check()

    def _fix(self, name, i, value):
        nodes = self.mesh.node_set(name)
        self.bc.fix(nodes, i, value)
        self.owner.update((2 * int(n) + i, name) for n in nodes)

    def _add(self, name, f):
        self.load += f
        self.edge_load[name] = f

    def _length(self, name):
        ones = traction(self.mesh, name, [1.0, 0.0])
        return ones.sum()

    def _check(self):
        """At least one load, and no rigid body motion: rank 3 of translations and rotation at the fixed DOFs"""
        dofs = self.bc.dofs
        x, y = (self.mesh.nodes - self.mesh.nodes.mean(axis=0)).T / np.ptp(self.mesh.nodes)
        modes = np.zeros((self.mesh.n_dofs, 3))
        modes[0::2, 0], modes[1::2, 1], modes[0::2, 2], modes[1::2, 2] = 1, 1, -y, x
        if len(dofs) == 0 or np.linalg.matrix_rank(modes[dofs], tol=1e-6) < 3:
            free = "move or turn" if len(dofs) else "move"
            raise InputError(f"The part can still {free} freely. Add a support, for example clamp one edge.")
        if not self.load.any() and not self.bc.values.any():
            raise InputError("There is no load yet. Give one edge a force, a pressure or a displacement.")

    def reactions(self, R):
        """Support forces [N] by edge from the residual R [kN]"""
        out = {}
        for name in dict.fromkeys(self.owner.values()):
            dofs = np.array([d for d, owner in self.owner.items() if owner == name])
            out[name] = [NEWTON * R[dofs[dofs % 2 == i]].sum() for i in (0, 1)]
        return out

    def monitor(self):
        """Edge and direction for the force-displacement curve: the first loaded edge"""
        for name, kind in self.kinds.items():
            if kind == "displacement":
                dofs = [d for d, owner in self.owner.items() if owner == name]
                index = {d: v for d, v in zip(self.bc.dofs.tolist(), self.bc.values)}
                direction = np.array([max((index[d] for d in dofs if d % 2 == i), key=abs, default=0.0) for i in (0, 1)])
                if direction.any():
                    return name, direction / np.linalg.norm(direction)
        for name, f in self.edge_load.items():
            total = f.reshape(-1, 2).sum(axis=0)
            if np.linalg.norm(total) > 1e-9 * np.abs(f).sum():
                return name, total / np.linalg.norm(total)
        return None, np.array([0.0, 1.0])                         # e.g. pressure in a hole: no resultant


# --- fields at the nodes ------------------------------------------------------------------------------
class NodalAverage:
    """Values at the quadrature points -> nodes: bilinear fit in each element, then the mean of the
    adjacent elements weighted with their areas"""

    def __init__(self, mesh, quad, n_points):
        def basis(xi):
            x, y = xi.T
            return np.stack([np.ones_like(x), x, y, x * y], axis=1)
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [0, -1], [1, 0], [0, 1], [-1, 0]], float)
        xi, _ = mesh.element.rule(n_points)
        self.E = basis(corners[:mesh.element.n_nodes]) @ np.linalg.pinv(basis(xi))     # (a, q)
        self.mesh, self.area = mesh, quad.dV.sum(axis=1)
        self.weight = self._sum(np.broadcast_to(self.area[:, None], mesh.elems.shape))

    def _sum(self, values):
        return np.bincount(self.mesh.elems.ravel(), weights=np.ravel(values), minlength=self.mesh.n_nodes)

    def __call__(self, values):
        return self._sum((values @ self.E.T) * self.area[:, None]) / self.weight


def stress_fields(average, sigma, sigma_33=None):
    """Nodal stresses [MPa]; the von Mises stress if sigma_33 is given; s1: larger in-plane principal stress"""
    s11, s22, s12 = (MPA * average(s) for s in (sigma[..., 0, 0], sigma[..., 1, 1], (sigma[..., 0, 1] + sigma[..., 1, 0]) / 2))
    s1 = (s11 + s22) / 2 + np.hypot((s11 - s22) / 2, s12)
    fields = [s11, s22, s12, s1]
    if sigma_33 is not None:
        s33 = MPA * average(sigma_33)
        fields.insert(0, np.sqrt(((s11 - s22)**2 + (s22 - s33)**2 + (s33 - s11)**2) / 2 + 3 * s12**2))
    return fields


class Frames:
    """Sends one load step: displacements, nodal fields and the numbers for curves and tables"""

    def __init__(self, emit, mesh, conditions, thickness, damage=False):
        self.emit, self.mesh, self.conditions, self.thickness = emit, mesh, conditions, thickness
        self.fields = ["ux", "uy", *(["d"] if damage else ["mises"]), *STRESSES]
        self.edge, self.direction = conditions.monitor()
        self.nodes = mesh.node_set(self.edge) if self.edge else None

    def send(self, t, u, fields, R):
        u_n = u.reshape(-1, 2)
        reactions = self.conditions.reactions(R)
        applied = {name: (NEWTON * t * f.reshape(-1, 2).sum(axis=0)).tolist() for name, f in self.conditions.edge_load.items()}
        if self.edge:
            force = float(np.dot(reactions.get(self.edge) if self.edge in reactions else applied[self.edge], self.direction))
            displacement = float((u_n[self.nodes] @ self.direction).mean())
        else:
            force, displacement = float(t), float(np.linalg.norm(u_n, axis=1).max())
        values = np.stack([u_n[:, 0], u_n[:, 1], *fields]).astype(np.float32)
        self.emit("frame", t=float(t), force=force, displacement=displacement, reactions=reactions, applied=applied,
                  low=values.min(axis=1).tolist(), high=values.max(axis=1).tolist(),
                  u_max=float(np.linalg.norm(u_n, axis=1).max()), values=values)


# --- analyses -----------------------------------------------------------------------------------------
class SheetMaterial:
    """IncompressibleSheet with the interface of the hyperelastic materials: response(F), sigma_33 = 0"""

    def __init__(self, mu):
        self.sheet = IncompressibleSheet(mu)

    def energy_density(self, F):
        return self.sheet.plus(F - np.eye(2))[0]

    def response(self, F):
        return self.sheet.plus(F - np.eye(2))[1:]

    def sigma_33(self, F):
        return np.zeros(F.shape[:-2])


def sheet_cauchy_stress(F, P):
    """sigma = P F^T: with the thickness stretch F_33 = 1 / J the volume ratio is 1, not the in-plane J"""
    return P @ np.swapaxes(F, -1, -2)


def solve_small(project, mesh, conditions, thickness, frames, emit):
    E, nu = _elastic(project)
    material = LinearElastic(E, nu, project["plane"])
    problem = _Quadrature(mesh, thickness)
    u, R = solve_linear(stiffness(mesh, problem.quad, material.C), conditions.load, conditions.bc)
    H = displacement_gradient(mesh, problem.quad, u)
    frames.send(1.0, u, stress_fields(problem.average, material.response(H)[0], material.sigma_33(H)), R)


class _Quadrature:
    def __init__(self, mesh, thickness):
        self.quad = Quadrature(mesh, None, thickness)
        self.average = NodalAverage(mesh, self.quad, mesh.element.n_stiffness)


def solve_large(project, mesh, conditions, thickness, frames, emit):
    if project["plane"] == "stress":
        material = SheetMaterial(number(project["material"].get("E"), "Young's modulus", 0) / MPA / 3)     # nu = 1/2
    else:
        E, nu = _elastic(project)
        material = NeoHookean(E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu)))
    element = FBar if mesh.element is Q4 else TotalLagrangian

    class Problem(element):
        iterations = 0

        def tangent(self, u):
            Problem.iterations += 1
            emit("progress", text=f"Newton iteration {Problem.iterations}")
            return super().tangent(u)

    problem = Problem(mesh, material, thickness=thickness)
    average = NodalAverage(mesh, problem.quad, mesh.element.n_stiffness)
    cauchy = sheet_cauchy_stress if project["plane"] == "stress" else cauchy_stress
    try:
        result = solve_nonlinear(problem, conditions.load, conditions.bc, step=0.1, max_step=0.1, min_step=1e-4)
    except RuntimeError as error:
        raise InputError("The calculation did not converge at the full load. The part probably buckles, folds onto itself or "
                         f"is stretched too far. Try a smaller load or a finer mesh. ({error})") from error
    for t, u in result.path:
        F, P = problem.stress_strain(u.reshape(-1, 2)[mesh.elems])
        frames.send(t, u, stress_fields(average, cauchy(F, P), material.sigma_33(F)),
                    problem.force(u) - t * conditions.load)


def solve_fracture(project, mesh, conditions, thickness, frames, emit):
    fracture = project["fracture"]
    Gc = number(project["material"].get("Gc"), "Fracture toughness", 0) / 1e3                      # kN/mm
    l = number(fracture.get("l"), "Crack width l", 0)
    if conditions.edge_load:
        raise InputError("Crack growth is calculated with prescribed displacements. Replace the force or pressure "
                         "by a displacement of that edge.")
    if fracture.get("model") == "rubber":
        split = IncompressibleSheet(number(project["material"].get("E"), "Young's modulus", 0) / MPA / 3)
    else:
        E, nu = _elastic(project)
        lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
        split = {"amor": AmorSplit, "miehe": MieheSplit}[fracture.get("split", "amor")](lam, mu)
    problem = PhaseFieldFracture(mesh, split, Gc, l, thickness=thickness)
    average = NodalAverage(mesh, problem.quad, max(2, mesh.element.n_stiffness))

    def send(state, response, R):
        (_, plus, _), (_, total, _) = response
        sigma = total + (problem.g(state.d) - 1)[..., None, None] * plus
        if split.finite_strain:                                                    # P -> Cauchy stress
            sigma = sheet_cauchy_stress(np.eye(2) + problem.strain(state.u), sigma)
        frames.send(state.t, state.u, [state.d, *stress_fields(average, sigma)], R)

    class Solver(StaggeredSolver):
        """Reports every accepted step"""

        def step(self, old, t, max_growth=np.inf):
            emit("progress", text=f"Load step to {100 * t:.1f} %", fraction=old.t)
            state, response, R, passes = super().step(old, t, max_growth)
            send(state, response, R)
            return state, response, R, passes

    solver = Solver(problem, conditions.bc)
    start = solver.initial_state()
    send(start, problem.evaluate(start.u), np.zeros(mesh.n_dofs))
    peak = 0.0

    def broken(records):
        nonlocal peak
        peak = max(peak, records[-1]["force"])
        return records[-1]["force"] < 0.02 * peak

    try:
        result = solver.run(1.0, 0.04, 0.001, 0.04, stop=broken)
    except RunFailed as error:
        emit("note", level="warning", text=f"The calculation stopped early: {error}. The steps up to there are shown.")
        return
    if broken(result.records):
        emit("note", level="result", text="The part is broken through: the force has dropped below 2 % of its peak.")
    elif result.records[-1]["d_max"] < 0.95:
        emit("note", level="warning", text="No crack has formed yet. Increase the displacement to load the part further.")
    else:
        emit("note", level="warning", text="The crack has started but has not cut through the part at this displacement.")


def _elastic(project):
    """E [kN/mm^2] and nu"""
    material = project["material"]
    return number(material.get("E"), "Young's modulus", 0) / MPA, number(material.get("nu"), "Poisson's ratio", 0, 0.5, False)


SOLVERS = {"linear": solve_small, "large": solve_large, "fracture": solve_fracture}


def describe_mesh(mesh, h):
    return dict(nodes=np.round(mesh.nodes, 9).tolist(), elems=mesh.elems.tolist(),
                edges={name: e.tolist() for name, e in mesh.edges.items()}, h=float(h))


def solve(project, emit):
    if project.get("plane") not in ("strain", "stress"):
        raise InputError("Choose thin or thick part.")
    thickness = number(project.get("thickness"), "Thickness", 0)
    emit("progress", text="Building the mesh")
    mesh, h = build_mesh(project)
    conditions = Conditions(project, mesh, thickness)
    frames = Frames(emit, mesh, conditions, thickness, damage=project["analysis"] == "fracture")
    emit("mesh", mesh=describe_mesh(mesh, h), fields=frames.fields, monitor=frames.edge, direction=frames.direction.tolist())
    emit("progress", text="Solving")
    SOLVERS[project["analysis"]](project, mesh, conditions, thickness, frames, emit)


def rebuild(description):
    """Mesh object for the VTU export"""
    elems = np.array(description["elems"])
    return fm.Mesh(np.array(description["nodes"]), elems, Q8 if elems.shape[1] == 8 else Q4)
