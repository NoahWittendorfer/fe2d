"""Areas, orientation, node order, boundary edges and gmsh import."""
import numpy as np
import pytest

from fe2d import mesh as fm
from fe2d.assembly import Quadrature
from fe2d.elements import Q4, Q8, T3

ELEMENTS = [T3, Q4, Q8]


@pytest.mark.parametrize("el", ELEMENTS, ids=lambda e: e.name)
@pytest.mark.parametrize("make, area", [
    (lambda: fm.rectangle(3, 2, 3.0, 0.5), 1.5),
    (lambda: fm.distorted_square(5), 1.0),
    (lambda: fm.trapezoid_square(4), 1.0),
    (lambda: fm.subdivide(fm.distorted_square(3)), 1.0),
    (lambda: fm.cook(4), 48 * (44 + 16) / 2),
], ids=["rectangle", "distorted", "trapezoid", "subdivided", "cook"])
def test_area_and_boundary_length(el, make, area):
    q4 = make()
    mesh = fm.convert(q4, el)
    assert np.isclose(Quadrature(mesh).dV.sum(), area, rtol=1e-13)
    # closed boundary, counter-clockwise: int x n_x ds = area
    flux = 0
    for e in mesh.edges.values():
        (x0, y0), (x1, y1) = np.moveaxis(mesh.nodes[e[:, :2]], 1, 0).transpose(0, 2, 1)
        flux += np.sum((x0 + x1) / 2 * (y1 - y0))
    assert np.isclose(flux, area, rtol=1e-13)


def test_q8_node_order_and_sharing():
    mesh = fm.to_q8(fm.distorted_square(3))
    corners = mesh.nodes[mesh.elems[:, :4]]
    assert np.allclose(mesh.nodes[mesh.elems[:, 4:]], (corners + np.roll(corners, -1, axis=1)) / 2)
    assert mesh.n_nodes == 16 + 24                       # vertices + unique edges of a 3 x 3 mesh
    for e in mesh.edges.values():
        assert np.allclose(mesh.nodes[e[:, 2]], mesh.nodes[e[:, :2]].mean(axis=1))


def test_trapezoids_are_congruent():
    areas = fm.corner_areas(fm.trapezoid_square(8))
    assert np.allclose(areas, 1 / 64)


def test_inverted_elements_are_rejected():
    mesh = fm.rectangle(1, 1)
    with pytest.raises(ValueError):
        fm.Mesh(mesh.nodes, mesh.elems[:, ::-1], Q4)


@pytest.mark.parametrize("el", ELEMENTS, ids=lambda e: e.name)
def test_gmsh_plate_with_hole(el):
    """Physical curves arrive as edge sets; curved Q8 edges converge to the circle."""
    gmsh = pytest.importorskip("gmsh")
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        plate, _ = occ.cut([(2, occ.addRectangle(0, 0, 0, 1, 1))], [(2, occ.addDisk(0.5, 0.5, 0, 0.2, 0.2))])
        occ.synchronize()
        curves = [c for _, c in gmsh.model.getEntities(1)]
        hole = [c for c in curves if gmsh.model.getType(1, c) != "Line"]
        gmsh.model.addPhysicalGroup(1, hole, name="hole")
        gmsh.model.addPhysicalGroup(1, [c for c in curves if c not in hole], name="outer")
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.05)
        if el is not T3:
            gmsh.option.setNumber("Mesh.RecombineAll", 1)
            gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)     # all quadrilaterals
        if el is Q8:
            gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)
            gmsh.option.setNumber("Mesh.ElementOrder", 2)
        gmsh.model.mesh.generate(2)
        mesh = fm.from_gmsh()
    finally:
        gmsh.finalize()
    assert mesh.element is el
    radius = np.linalg.norm(mesh.nodes[mesh.node_set("hole")] - 0.5, axis=1)
    assert np.allclose(radius, 0.2, atol=1e-6)
    error = abs(Quadrature(mesh).dV.sum() - (1 - np.pi * 0.2**2))
    assert error < (1e-5 if el is Q8 else 2e-3)
