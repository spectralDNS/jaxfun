"""`get_integrated`: the integrated basis of an orthogonal space, for sparsity."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from jaxfun.galerkin import FunctionSpace, TestFunction, TrialFunction, inner
from jaxfun.galerkin.Chebyshev import Chebyshev
from jaxfun.galerkin.composite import GalerkinRecombined, Integrated, Stencil
from jaxfun.galerkin.Jacobi import Jacobi
from jaxfun.galerkin.Legendre import Legendre
from jaxfun.la import DiaMatrix
from jaxfun.operators import Div, Dot, Grad
from jaxfun.utils.common import lambdify, ulp


def _dense(A) -> np.ndarray:
    return np.asarray(A.todense())


def _offsets(A) -> tuple[int, int]:
    """Return the lowest and highest offset of the nonzero diagonals of A."""
    X = _dense(A)
    nz = np.argwhere(np.abs(X) > ulp(100) * np.abs(X).max())
    return int((nz[:, 1] - nz[:, 0]).min()), int((nz[:, 1] - nz[:, 0]).max())


def _band(A) -> int:
    return max(map(abs, _offsets(A)))


def test_integrated_legendre_stencil():
    S = _dense(Legendre(6).get_integrated().S)
    ref = np.eye(6)
    for k in range(2, 6):
        ref[k, k - 2 : k + 1] = [-1 / (2 * k - 1), 0, 1 / (2 * k - 1)]
    assert np.allclose(S, ref)


@pytest.mark.parametrize("family", [Legendre, Chebyshev])
def test_integrated_one_mode_is_q0(family):
    V = family(1).get_integrated()
    assert np.allclose(_dense(V.S), np.eye(1))
    assert np.allclose(_dense(V.derivative_stencils[1]), 0)


def test_integrated_order_is_positive():
    with pytest.raises(ValueError, match="order >= 1"):
        Legendre(6).get_integrated(0)


_families = [(Legendre, {}), (Chebyshev, {}), (Jacobi, {"alpha": 0.5, "beta": 1})]


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("family,kw", _families)
def test_integrated_derivatives_are_the_orthogonal_functions(family, kw, order):
    N = 9
    Q = family(N, **kw)
    V = Q.get_integrated(order)
    assert isinstance(V, Integrated) and V.dim == N and V.order == order
    S = _dense(V.S)
    # Lower triangular with a nonzero diagonal: a basis of the orthogonal space
    assert not np.triu(S, 1).any() and np.all(np.diag(S) != 0)
    X = jnp.linspace(-0.9, 0.9, 5)
    q = np.asarray(Q.evaluate_basis_derivative(X, 0))
    psi = np.asarray(V.evaluate_basis_derivative(X, 0))
    assert np.allclose(psi[:, :order], q[:, :order], atol=ulp(100))
    dpsi = np.asarray(V.evaluate_basis_derivative(X, order))
    assert np.allclose(dpsi[:, order:], q[:, : N - order], atol=ulp(100))


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("family,kw", _families)
def test_integrated_stencils(family, kw, order):
    N = 10
    Q = family(N, **kw)
    V = Q.get_integrated(order)
    S = _dense(V.S)
    # The rule alone gives every row but the lowest 2q + 1
    R = _dense(Stencil(V.stencil.rule).matrix(S.shape))
    assert np.allclose(R[2 * order + 1 :], S[2 * order + 1 :], atol=ulp(100))
    # Derivative stencil p holds the coefficients of the p'th derivatives
    assert len(V.derivative_stencils) == order + 1
    for p, G in enumerate(V.derivative_stencils):
        ref = np.array([Q.derivative_coeffs(jnp.asarray(c), p) for c in S])
        assert np.allclose(_dense(G), ref, atol=ulp(100))


def _quadrature_matrix(V, i: int, j: int, q: int, U=None) -> np.ndarray:
    """Return (x^q phi^(j), psi^(i))_w by Gauss quadrature, exact for these degrees,
    for test functions psi of V and trial functions phi of U, by default V."""
    U = V if U is None else U
    X, w = V.quad_points_and_weights()
    Pi = np.asarray(V.evaluate_basis_derivative(X, i))
    Pj = np.asarray(U.evaluate_basis_derivative(X, j))
    return (Pi * np.asarray(w * X**q)[:, None]).T @ Pj


@pytest.mark.parametrize("q", [0, 1])
@pytest.mark.parametrize("orders", [(1, 1), (2, 2), (1, 2)])
@pytest.mark.parametrize("family", [Legendre, Chebyshev])
def test_integrated_galerkin_matrices_are_banded(family, orders, q):
    V, U = (family(8).get_integrated(o) for o in orders)
    for i in range(V.order + 1):
        for j in range(U.order + 1):
            A = V._matrices(i, (U, j), q)
            assert isinstance(A, DiaMatrix)
            ref = _quadrature_matrix(V, i, j, q, U)
            assert np.allclose(_dense(A), ref, atol=ulp(100) * abs(ref).max())
            # psi_k^(i) spans Q_{k-2 order+i}, ..., Q_{k-i}, x^q adds q each way
            lo, hi = 2 * V.order - i - j + q, 2 * U.order - i - j + q
            assert _offsets(A) == (-lo, hi)


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("family", [Legendre, Chebyshev])
def test_orthogonal_test_of_the_integrated_trial(family, order):
    # The default test space of every kind but Galerkin. The order'th derivative
    # gives the matrix ||Q_k||^2 on diagonal order, the others an upper band.
    U = FunctionSpace(10, family).get_integrated(order)
    Q = U.get_testspace("GR")
    assert Q is U.orthogonal
    u, v = TrialFunction(U), TestFunction(Q)
    x = U.system.base_scalars()[0]
    for j in range(order + 1):
        A = inner(v * u.diff(x, j), sparse=True)
        assert isinstance(A, DiaMatrix)
        ref = _quadrature_matrix(Q, 0, j, 0, U)
        assert np.allclose(_dense(A), ref, atol=ulp(100) * abs(ref).max())
        assert _offsets(A) == (j, 2 * order - j)
    assert np.allclose(A.data[0][order:], Q.norm_squared()[: U.N - order])


@pytest.mark.parametrize("order", [1, 2, 3])
def test_integrated_legendre_satisfies_essential_conditions(order):
    # From k = 2 order on, the functions vanish at both ends with their
    # derivatives below the order.
    V = Legendre(10).get_integrated(order)
    X = jnp.array([-1.0, 1.0])
    for p in range(order):
        ends = np.asarray(V.evaluate_basis_derivative(X, p))
        assert np.allclose(ends[:, 2 * order :], 0, atol=ulp(100))
    # but not before
    ends = np.asarray(V.evaluate_basis_derivative(X, 0))
    assert np.abs(ends[:, 2 * order - 1]).max() > 0.01


def test_integrated_galerkin_testspace_keeps_the_order():
    V = Legendre(8).get_integrated(2)
    W = V.get_testspace("G", name="W")
    assert isinstance(W, Integrated) and W.order == 2 and W.name == "W"
    assert np.array_equal(
        _dense(W.derivative_stencils[2]), _dense(V.derivative_stencils[2])
    )


@pytest.mark.parametrize("family", [Legendre, Chebyshev])
def test_integrated_testspaces_are_those_of_the_orthogonal_space(family):
    X = family(8)
    V = X.get_integrated()
    assert V.get_testspace("G") is V
    for kind in ("PG", "GR", "tau"):
        assert V.get_testspace(kind) is V.orthogonal
    S = _dense(X.get_testspace("GR", order=1).S)
    G = V.get_testspace("GR", order=1)
    assert isinstance(G, GalerkinRecombined)
    assert np.array_equal(_dense(G.S), S)
    for j in (0, 1):
        A = G._matrices(0, (V, j))
        assert isinstance(A, DiaMatrix)
        ref = _quadrature_matrix(G, 0, j, 0, U=V)
        assert np.allclose(_dense(A), ref, atol=ulp(100) * abs(ref).max())
        assert _band(A) == 4 - j


def test_integrated_testspaces_need_alpha_equal_beta():
    V = Jacobi(6, alpha=0.5, beta=1).get_integrated()
    for kind in ("PG", "GR", "tau"):
        assert V.get_testspace(kind) is V


def test_integrated_weak_robin_1d() -> None:
    # -u'' = f with u'(0) = k and u'(2) + alpha u(2) = h, both weakly
    alpha = 2
    V = FunctionSpace(8, Legendre, domain=(0, 2)).get_integrated()
    x = V.system.base_scalars()[0]
    ue = x**3 - 2 * x**2 + 1
    u, v = TrialFunction(V), TestFunction(V)
    n = V.system.unit_normal
    A, b = inner(Dot(Grad(u), Grad(v)) + v * Div(Grad(ue)), sparse=True, kind="system")
    Ar = inner(alpha * u * v, boundary="right", sparse=True, kind="bilinear")
    flux = Dot(Grad(ue), n)
    k = inner(v * flux, boundary="left", kind="linear")
    h = inner(v * (flux + alpha * ue), boundary="right", kind="linear")
    assert isinstance(b, Array)
    assert isinstance(k, Array) and isinstance(h, Array)
    assert _band(A) == 0
    uh = (A + Ar).solve(b + k + h)
    X = V.mesh()
    assert jnp.abs(V.backward(uh) - lambdify(x, ue)(X)).max() < ulp(100)
