"""Convergence orders for the manufactured solution (see benchmarks/mms.py).

Criterion, fixed before the first run: observed order on the finest mesh pair within 0.1 of
theory.
"""
import numpy as np
import pytest

import mms
from fe2d.elements import Q4, Q8, T3
from fe2d.post import orders


def final_orders(rows):
    return orders(rows[:, 1], rows[:, 2])[-1], orders(rows[:, 1], rows[:, 3])[-1]


def test_exact_solution_derivatives():
    """grad u and the body force against complex-step derivatives of u and grad u."""
    X = np.random.default_rng(0).random((20, 2))
    step = 1e-30

    def derivative(f, J):
        return f(X + 1j * step * np.eye(2)[J]).imag / step

    grad = np.stack([derivative(mms.u_exact, J) for J in range(2)], axis=-1)
    assert np.allclose(grad, mms.grad_exact(X), atol=1e-13)
    div_sigma = sum(derivative(lambda Y: mms.MATERIAL.response(mms.grad_exact(Y))[0][..., J], J)
                    for J in range(2))
    assert np.allclose(-div_sigma, mms.body_force(X), atol=1e-12)


@pytest.mark.parametrize("family", ["squares", "subdivided"])
@pytest.mark.parametrize("el, p", [(T3, 1), (Q4, 1), (Q8, 2)], ids=["T3", "Q4", "Q8"])
def test_optimal_orders(el, p, family):
    L2, H1 = final_orders(mms.convergence(el, family, 64))
    assert abs(L2 - (p + 1)) < 0.1
    assert abs(H1 - p) < 0.1


def test_q4_keeps_optimal_orders_on_trapezoids():
    L2, H1 = final_orders(mms.convergence(Q4, "trapezoids", 64))
    assert abs(L2 - 2) < 0.1 and abs(H1 - 1) < 0.1


def test_q8_loses_order_on_trapezoids():
    """The orders fall towards 2 and 1 (Arnold, Boffi & Falk report 2.1 and 1.1 for n = 64 with
    a polynomial solution). The first pairs are pre-asymptotic, so the decrease is only required
    from n = 16 on."""
    rows = mms.convergence(Q8, "trapezoids", 128)
    L2, H1 = orders(rows[:, 1], rows[:, 2]), orders(rows[:, 1], rows[:, 3])
    assert np.all(np.diff(L2[1:]) < 0) and np.all(np.diff(H1[1:]) < 0)
    assert L2[-1] < 2.5 and H1[-1] < 1.5


@pytest.mark.parametrize("el, p", [(T3, 1), (Q4, 1), (Q8, 2)], ids=["T3", "Q4", "Q8"])
def test_neumann_boundary(el, p):
    """Tractions on two edges. Only the H1 order is required: the L2 order needs a regular
    dual problem, which corners between Dirichlet and Neumann edges do not guarantee."""
    _, H1 = final_orders(mms.convergence(el, "subdivided", 64, dirichlet=("left", "bottom")))
    assert abs(H1 - p) < 0.1
