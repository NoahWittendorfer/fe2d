"""Meshes: generation, distortion, refinement and conversion between element types.

All structured meshes are built with Q4 elements and then converted:
    to_t3 splits every quadrilateral along a diagonal,
    to_q8 adds the edge midpoints (straight edges).
"""
from dataclasses import dataclass, field

import numpy as np

from .elements import Q4, Q8, T3, Element


@dataclass
class Mesh:
    nodes: np.ndarray            # (n_nodes, 2) coordinates X
    elems: np.ndarray            # (n_elems, element.n_nodes) connectivity, counter-clockwise
    element: Element
    edges: dict = field(default_factory=dict)  # name -> (m, 2) or (m, 3) boundary edges

    def __post_init__(self):
        if np.any(corner_areas(self) <= 0):
            raise ValueError("mesh contains inverted elements (nodes not counter-clockwise)")

    @property
    def n_nodes(self):
        return len(self.nodes)

    @property
    def n_dofs(self):
        return 2 * self.n_nodes

    def node_set(self, name):
        return np.unique(self.edges[name])

    def boundary_nodes(self):
        """Nodes on all named edge sets together."""
        return np.unique(np.concatenate([e.ravel() for e in self.edges.values()]))

    def node_at(self, point, tol=1e-9):
        distance = np.linalg.norm(self.nodes - np.asarray(point), axis=1)
        if distance.min() > tol:
            raise ValueError(f"no node at {point}")
        return int(distance.argmin())


def corner_areas(mesh):
    """Signed area of the polygon through the corner nodes (shoelace formula)."""
    n_corners = 3 if mesh.element is T3 else 4
    x, y = np.moveaxis(mesh.nodes[mesh.elems[:, :n_corners]], 2, 0)
    return 0.5 * np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1)


# --- structured Q4 meshes -------------------------------------------------------------------
def rectangle(nx, ny, lx=1.0, ly=1.0):
    """nx x ny Q4 elements on [0, lx] x [0, ly]"""
    return tensor_product(np.linspace(0, lx, nx + 1), np.linspace(0, ly, ny + 1))


def tensor_product(x, y):
    """Q4 mesh with the grid lines x_i and y_j; node (i, j) has number j (nx + 1) + i."""
    nx, ny = len(x) - 1, len(y) - 1
    x, y = np.meshgrid(x, y)
    number = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    elems = np.stack([number[:-1, :-1], number[:-1, 1:], number[1:, 1:], number[1:, :-1]], axis=2)
    edges = {
        "bottom": np.stack([number[0, :-1], number[0, 1:]], axis=1),
        "right": np.stack([number[:-1, -1], number[1:, -1]], axis=1),
        "top": np.stack([number[-1, 1:], number[-1, :-1]], axis=1),
        "left": np.stack([number[1:, 0], number[:-1, 0]], axis=1),
    }
    return Mesh(np.stack([x.ravel(), y.ravel()], axis=1), elems.reshape(-1, 4), Q4, edges)


def graded_line(start, a, b, end, h, growth=1.2):
    """Grid lines on [start, end] with spacing h in [a, b] and growing spacing outside.

    The spacings outside are a geometric series with ratio <= growth, scaled to fit exactly.
    """
    def outside(length):
        if length <= 1e-12:
            return np.zeros(0)
        n = int(np.ceil(np.log(1 + length / h * (growth - 1) / growth) / np.log(growth)))
        steps = h * growth**np.arange(1, n + 1)
        return np.cumsum(steps * length / steps.sum())

    inner = np.linspace(a, b, round((b - a) / h) + 1)
    lines = np.concatenate([a - outside(a - start)[::-1], inner, b + outside(end - b)])
    lines[0], lines[-1] = start, end                         # exact in spite of rounding
    return lines


def cut(mesh, y, x_tip):
    """Sharp notch along the grid line y for x < x_tip: the nodes on it are doubled and the
    elements above get the copies. The tip node is shared."""
    on_line = np.abs(mesh.nodes[:, 1] - y) < 1e-9
    split = np.flatnonzero(on_line & (mesh.nodes[:, 0] < x_tip - 1e-9))
    copy = np.arange(mesh.n_nodes)
    copy[split] = mesh.n_nodes + np.arange(len(split))

    def relabel(connectivity):
        above = mesh.nodes[connectivity].mean(axis=1)[:, 1] > y
        return np.where(above[:, None], copy[connectivity], connectivity)

    edges = {name: relabel(e) for name, e in mesh.edges.items()}
    return Mesh(np.vstack([mesh.nodes, mesh.nodes[split]]), relabel(mesh.elems), mesh.element, edges)


def distorted_square(n, amplitude=0.25, seed=0):
    """Unit square, n x n Q4 with interior nodes moved randomly by up to amplitude * h."""
    mesh = rectangle(n, n)
    interior = np.setdiff1d(np.arange(mesh.n_nodes), mesh.boundary_nodes())
    shift = np.random.default_rng(seed).uniform(-amplitude / n, amplitude / n, (len(interior), 2))
    nodes = mesh.nodes.copy()
    nodes[interior] += shift
    return Mesh(nodes, mesh.elems, Q4, mesh.edges)


def trapezoid_square(n):
    """Unit square, n x n congruent trapezoids (n even), Arnold, Boffi & Falk (2002), sec. 4.

    All elements are similar to (0,0), (1/2,0), (1/2,2/3), (0,1/3). They do not approach
    parallelograms as n grows, so the Q8 element loses one order of convergence.
    """
    if n % 2:
        raise ValueError("n must be even")
    mesh = rectangle(n, n)
    i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
    offset = np.where(j % 2 == 0, 0.0, np.where(i % 2 == 0, -1 / 3, 1 / 3)) / n
    nodes = mesh.nodes + np.stack([np.zeros(offset.size), offset.ravel()], axis=1)
    return Mesh(nodes, mesh.elems, Q4, mesh.edges)


def cook(n):
    """Cook's membrane, n x n Q4: corners (0,0), (48,44), (48,60), (0,44)."""
    mesh = rectangle(n, n)
    s, r = mesh.nodes.T
    lower, upper = 44 * s, 44 + 16 * s
    return Mesh(np.stack([48 * s, lower + r * (upper - lower)], axis=1), mesh.elems, Q4, mesh.edges)


# --- refinement and conversion --------------------------------------------------------------
def _edge_midpoints(mesh):
    """Number the midpoint of each unique Q4 edge.

    Returns the midpoint coordinates, their node numbers per element (e, 4), and a function
    that looks up the numbers for given node pairs.
    """
    pairs = np.sort(np.stack([mesh.elems, np.roll(mesh.elems, -1, axis=1)], axis=2), axis=2)
    keys = pairs[..., 0] * mesh.n_nodes + pairs[..., 1]      # one integer per edge
    unique, inverse = np.unique(keys, return_inverse=True)
    first, second = np.divmod(unique, mesh.n_nodes)
    midpoints = (mesh.nodes[first] + mesh.nodes[second]) / 2

    def number(edge):
        lo, hi = np.sort(edge, axis=1).T
        return mesh.n_nodes + np.searchsorted(unique, lo * mesh.n_nodes + hi)

    return midpoints, mesh.n_nodes + inverse.reshape(keys.shape), number


def to_t3(mesh):
    """Split every Q4 along the diagonal 1-3."""
    a, b, c, d = mesh.elems.T
    elems = np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])
    return Mesh(mesh.nodes, elems, T3, mesh.edges)


def to_q8(mesh):
    """Add midside nodes at the edge midpoints."""
    midpoints, mid, number = _edge_midpoints(mesh)
    edges = {name: np.column_stack([e, number(e)]) for name, e in mesh.edges.items()}
    return Mesh(np.vstack([mesh.nodes, midpoints]), np.hstack([mesh.elems, mid]), Q8, edges)


def convert(mesh, element):
    """Q4 mesh to the requested element type."""
    return {"T3": to_t3, "Q4": lambda m: m, "Q8": to_q8}[element.name](mesh)


def subdivide(mesh):
    """Split every Q4 into four by joining the midpoints of opposite edges.

    Repeated subdivision makes the elements asymptotically parallelograms.
    """
    midpoints, mid, number = _edge_midpoints(mesh)
    centres = mesh.nodes[mesh.elems].mean(axis=1)
    centre = mesh.n_nodes + len(midpoints) + np.arange(len(centres))
    corner = mesh.elems
    children = [np.stack([corner[:, a], mid[:, a], centre, mid[:, a - 1]], axis=1) for a in range(4)]
    edges = {}
    for name, e in mesh.edges.items():
        m = number(e)
        edges[name] = np.concatenate([np.stack([e[:, 0], m], axis=1), np.stack([m, e[:, 1]], axis=1)])
    return Mesh(np.vstack([mesh.nodes, midpoints, centres]), np.concatenate(children), Q4, edges)


# --- gmsh -------------------------------------------------------------------------------------
_GMSH_2D = {2: T3, 3: Q4, 16: Q8}


def from_gmsh():
    """Read the mesh of the current gmsh model. Physical curves become the edge sets.

    For Q8 set Mesh.ElementOrder = 2 and Mesh.SecondOrderIncomplete = 1 before meshing.
    """
    import gmsh

    types, _, node_tags = gmsh.model.mesh.getElements(2)
    if len(types) != 1 or types[0] not in _GMSH_2D:
        raise ValueError(f"need exactly one supported 2D element type, got gmsh types {list(types)}")
    element = _GMSH_2D[types[0]]
    elem_tags = np.asarray(node_tags[0], dtype=np.int64).reshape(-1, element.n_nodes)

    tags, xyz, _ = gmsh.model.mesh.getNodes()
    order = np.argsort(tags)
    tags, xyz = np.asarray(tags, dtype=np.int64)[order], np.asarray(xyz).reshape(-1, 3)[order]
    used = np.unique(elem_tags)                              # drops free geometry points
    nodes = xyz[np.searchsorted(tags, used), :2]

    edges = {}
    n_edge_nodes = 3 if element is Q8 else 2
    for dim, group in gmsh.model.getPhysicalGroups(1):
        parts = []
        for curve in gmsh.model.getEntitiesForPhysicalGroup(dim, group):
            _, _, edge_nodes = gmsh.model.mesh.getElements(1, curve)
            parts.append(np.asarray(edge_nodes[0], dtype=np.int64).reshape(-1, n_edge_nodes))
        edges[gmsh.model.getPhysicalName(dim, group)] = np.searchsorted(used, np.concatenate(parts))
    return Mesh(nodes, np.searchsorted(used, elem_tags), element, edges)
