"""Shape functions N[q, a] and reference gradients dN[q, a, alpha] = dN_a/dxi_alpha."""
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .quadrature import gauss_line, gauss_quad, gauss_triangle


@dataclass(frozen=True)
class Element:
    name: str
    n_nodes: int
    shape: Callable      # N(xi)
    grad: Callable       # dN/dxi(xi)
    rule: Callable       # quadrature family, called with the number of points per direction
    n_stiffness: int     # points per direction for the stiffness matrix
    n_accurate: int      # points per direction for loads and error norms
    meshio_type: str


# --- triangle, reference vertices (0,0), (1,0), (0,1) ------------------------------------
def _n_t3(xi):
    x, y = xi.T
    return np.stack([1 - x - y, x, y], axis=1)


def _dn_t3(xi):
    dN = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    return np.broadcast_to(dN, (len(xi), 3, 2))


# --- quadrilaterals on [-1, 1]^2 -----------------------------------------------------------
_CORNERS = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])


def _n_q4(xi):
    """N_a = (1 + xi_a xi)(1 + eta_a eta) / 4"""
    x, y = xi[:, :1], xi[:, 1:]
    xa, ya = _CORNERS.T
    return (1 + xa * x) * (1 + ya * y) / 4


def _dn_q4(xi):
    x, y = xi[:, :1], xi[:, 1:]
    xa, ya = _CORNERS.T
    return np.stack([xa * (1 + ya * y), ya * (1 + xa * x)], axis=2) / 4


def _n_q8(xi):
    """Serendipity element, span{1, x, y, x^2, xy, y^2, x^2 y, x y^2}.

    corners:              N_a = (1 + xi_a xi)(1 + eta_a eta)(xi_a xi + eta_a eta - 1) / 4
    midsides, xi_a = 0:   N_a = (1 - xi^2)(1 + eta_a eta) / 2
    midsides, eta_a = 0:  N_a = (1 + xi_a xi)(1 - eta^2) / 2
    """
    x, y = xi[:, :1], xi[:, 1:]
    xa, ya = _CORNERS.T
    corners = (1 + xa * x) * (1 + ya * y) * (xa * x + ya * y - 1) / 4
    midsides = np.hstack([(1 - x**2) * (1 - y), (1 + x) * (1 - y**2),
                          (1 - x**2) * (1 + y), (1 - x) * (1 - y**2)]) / 2
    return np.hstack([corners, midsides])


def _dn_q8(xi):
    x, y = xi[:, :1], xi[:, 1:]
    xa, ya = _CORNERS.T
    corners_x = xa * (1 + ya * y) * (2 * xa * x + ya * y) / 4
    corners_y = ya * (1 + xa * x) * (2 * ya * y + xa * x) / 4
    midsides_x = np.hstack([-2 * x * (1 - y), 1 - y**2, -2 * x * (1 + y), -(1 - y**2)]) / 2
    midsides_y = np.hstack([-(1 - x**2), -2 * y * (1 + x), 1 - x**2, -2 * y * (1 - x)]) / 2
    return np.stack([np.hstack([corners_x, midsides_x]),
                     np.hstack([corners_y, midsides_y])], axis=2)


# --- edges on [-1, 1]; L3 node order: end, end, middle --------------------------------------
def _n_l2(xi):
    return np.hstack([1 - xi, 1 + xi]) / 2


def _dn_l2(xi):
    return np.broadcast_to(np.array([[-0.5], [0.5]]), (len(xi), 2, 1))


def _n_l3(xi):
    return np.hstack([xi * (xi - 1) / 2, xi * (xi + 1) / 2, 1 - xi**2])


def _dn_l3(xi):
    return np.hstack([xi - 0.5, xi + 0.5, -2 * xi])[:, :, None]


T3 = Element("T3", 3, _n_t3, _dn_t3, gauss_triangle, 1, 4, "triangle")
Q4 = Element("Q4", 4, _n_q4, _dn_q4, gauss_quad, 2, 4, "quad")
Q8 = Element("Q8", 8, _n_q8, _dn_q8, gauss_quad, 3, 5, "quad8")
L2 = Element("L2", 2, _n_l2, _dn_l2, gauss_line, 2, 4, "line")
L3 = Element("L3", 3, _n_l3, _dn_l3, gauss_line, 3, 5, "line3")
