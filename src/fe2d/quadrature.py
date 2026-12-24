"""Quadrature rules on the reference elements. Each returns (points, weights)."""
import numpy as np


def gauss_line(n):
    """n-point Gauss-Legendre on [-1, 1], exact for degree 2n - 1."""
    xi, w = np.polynomial.legendre.leggauss(n)
    return xi[:, None], w


def gauss_quad(n):
    """Tensor-product rule on [-1, 1]^2, exact for degree 2n - 1 in each direction."""
    xi, w = np.polynomial.legendre.leggauss(n)
    points = np.array([(x, y) for y in xi for x in xi])
    weights = np.array([wx * wy for wy in w for wx in w])
    return points, weights


def gauss_triangle(n):
    """Rule on the unit triangle with n^2 points, exact for total degree 2n - 2.

    n = 1 is the centroid rule (exact for degree 1). For n > 1 the square [0, 1]^2 is
    collapsed onto the triangle: xi = u, eta = v (1 - u), d(xi)d(eta) = (1 - u) du dv.
    The factor (1 - u) costs one polynomial degree.
    """
    if n == 1:
        return np.array([[1 / 3, 1 / 3]]), np.array([0.5])
    s, w = np.polynomial.legendre.leggauss(n)
    s, w = (s + 1) / 2, w / 2  # map to [0, 1]
    points = np.array([(u, v * (1 - u)) for u in s for v in s])
    weights = np.array([wu * wv * (1 - u) for u, wu in zip(s, w) for wv in w])
    return points, weights
