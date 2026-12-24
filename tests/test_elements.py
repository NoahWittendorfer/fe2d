"""Shape functions and quadrature rules."""
import math

import numpy as np
import pytest

from fe2d.elements import L2, L3, Q4, Q8, T3
from fe2d.quadrature import gauss_line, gauss_quad, gauss_triangle

NODES = {
    "T3": np.array([[0, 0], [1, 0], [0, 1.0]]),
    "Q4": np.array([[-1, -1], [1, -1], [1, 1], [-1, 1.0]]),
    "Q8": np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [0, -1], [1, 0], [0, 1], [-1, 0.0]]),
    "L2": np.array([[-1.0], [1.0]]),
    "L3": np.array([[-1.0], [1.0], [0.0]]),
}
ALL = [T3, Q4, Q8, L2, L3]


@pytest.mark.parametrize("el", ALL, ids=lambda e: e.name)
def test_shape_functions(el):
    nodes = NODES[el.name]
    assert np.allclose(el.shape(nodes), np.eye(el.n_nodes), atol=1e-15)     # N_a(x_b) = delta_ab
    xi, _ = el.rule(3)
    assert np.allclose(el.shape(xi).sum(axis=1), 1, atol=1e-15)             # partition of unity
    assert np.allclose(el.grad(xi).sum(axis=1), 0, atol=1e-15)


@pytest.mark.parametrize("el", ALL, ids=lambda e: e.name)
def test_shape_gradient_complex_step(el):
    """dN/dxi = Im N(xi + i h) / h, free of subtractive cancellation."""
    xi, _ = el.rule(3)
    h = 1e-30
    for alpha in range(xi.shape[1]):
        step = np.zeros(xi.shape[1], complex)
        step[alpha] = 1j * h
        assert np.allclose(el.shape(xi + step).imag / h, el.grad(xi)[..., alpha], atol=1e-14)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_quadrature_exactness(n):
    x, w = gauss_line(n)
    for p in range(2 * n):
        assert np.isclose(w @ x[:, 0]**p, (1 + (-1)**p) / (p + 1), atol=1e-14)
    x, w = gauss_quad(n)
    for p in range(2 * n):
        for r in range(2 * n):
            exact = (1 + (-1)**p) / (p + 1) * (1 + (-1)**r) / (r + 1)
            assert np.isclose(w @ (x[:, 0]**p * x[:, 1]**r), exact, atol=1e-14)
    x, w = gauss_triangle(n)
    degree = 1 if n == 1 else 2 * n - 2
    for p in range(degree + 1):
        for r in range(degree + 1 - p):
            exact = math.factorial(p) * math.factorial(r) / math.factorial(p + r + 2)
            assert np.isclose(w @ (x[:, 0]**p * x[:, 1]**r), exact, atol=1e-14)
