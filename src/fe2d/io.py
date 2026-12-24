"""VTU output for ParaView."""
import meshio
import numpy as np


def write_vtu(path, mesh, u, cell_data=None, point_data=None):
    """Write displacements u and optional fields {name: array}.

    Coordinates and displacements get a zero third component, as VTK expects. The Q8 node
    order (corners, then midsides) is the VTK order, so no permutation is needed.
    """
    def to_3d(a):
        return np.column_stack([a, np.zeros(len(a))])

    meshio.Mesh(
        to_3d(mesh.nodes),
        [(mesh.element.meshio_type, mesh.elems)],
        point_data={"displacement": to_3d(u.reshape(-1, 2)), **(point_data or {})},
        cell_data={name: [np.asarray(values)] for name, values in (cell_data or {}).items()},
    ).write(path)
