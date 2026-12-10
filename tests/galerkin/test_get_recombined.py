"""`get_recombined`: other bases of an orthogonal space, recombined for sparsity."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import jaxfun.typing as jt
from jaxfun.galerkin import FunctionSpace, TestFunction, TrialFunction, inner
from jaxfun.galerkin.Chebyshev import Chebyshev
from jaxfun.galerkin.composite import GalerkinRecombined, Integrated
from jaxfun.galerkin.Jacobi import Jacobi
from jaxfun.galerkin.Legendre import Legendre
from jaxfun.la import DiaMatrix
from jaxfun.operators import Div, Dot, Grad
from jaxfun.utils.common import lambdify, ulp


def _dense(A) -> np.ndarray:
    return np.asarray(A.todense())


def _band(A) -> int:
    X = _dense(A)
    nz = np.argwhere(np.abs(X) > ulp(100) * np.abs(X).max())
    return int(np.abs(nz[:, 1] - nz[:, 0]).max())


def test_coerce():
    kind = jt.RecombinedKind
    assert kind.coerce("integrated") is kind.INTEGRATED
    assert kind.coerce("GR") is kind.GALERKIN_RECOMBINED


def test_integrated_legendre_stencil():
    S = _dense(Legendre(6).get_recombined("integrated").S)
    ref = np.eye(6)
    for k in range(2, 6):
        ref[k, k - 2 : k + 1] = [-1 / (2 * k - 1), 0, 1 / (2 * k - 1)]
    assert np.allclose(S, ref)


@pytest.mark.parametrize("family", [Legendre, Chebyshev])
def test_integrated_one_mode_is_q0(family):
    V = family(1).get_recombined("integrated")
    assert np.allclose(_dense(V.S), np.eye(1))
    assert np.allclose(_dense(V.derivative_stencil), 0)


@pytest.mark.parametrize(
    "family,kw", [(Legendre, {}), (Chebyshev, {}), (Jacobi, {"alpha": 0.5, "beta": 1})]
)
def test_integrated_derivatives_are_the_orthogonal_functions(family, kw):
    N = 7
    Q = family(N, **kw)
    V = Q.get_recombined("integrated")
    assert isinstance(V, Integrated) and V.dim == N
    S = _dense(V.S)
    # Lower triangular with a nonzero diagonal: a basis of the orthogonal space
    assert not np.triu(S, 1).any() and np.all(np.diag(S) != 0)
    X = jnp.linspace(-0.9, 0.9, 5)
    dpsi = np.asarray(V.evaluate_basis_derivative(X, 1))
    q = np.asarray(Q.evaluate_basis_derivative(X, 0))
    assert np.allclose(dpsi[:, 0], 0) and np.allclose(dpsi[:, 1:], q[:, :-1])


def _quadrature_matrix(V, i: int, j: int, q: int, U=None) -> np.ndarray:
    """Return (x^q phi^(j), psi^(i))_w by Gauss quadrature, exact for these degrees,
    for test functions psi of V and trial functions phi of U, by default V."""
    U = V if U is None else U
    X, w = V.quad_points_and_weights()
    Pi = np.asarray(V.evaluate_basis_derivative(X, i))
    Pj = np.asarray(U.evaluate_basis_derivative(X, j))
    return (Pi * np.asarray(w * X**q)[:, None]).T @ Pj


@pytest.mark.parametrize("q", [0, 1])
@pytest.mark.parametrize("family", [Legendre, Chebyshev])
def test_integrated_galerkin_matrices_are_banded(family, q):
    V = family(8).get_recombined("integrated")
    for i in (0, 1):
        for j in (0, 1):
            A = V._matrices(i, (V, j), q)
            assert isinstance(A, DiaMatrix)
            ref = _quadrature_matrix(V, i, j, q)
            assert np.allclose(_dense(A), ref, atol=ulp(100) * abs(ref).max())
            assert _band(A) == 2 - i - j + q


@pytest.mark.parametrize("family", [Legendre, Chebyshev])
def test_gr_basis_is_a_trial_space(family):
    X = family(8)
    G = X.get_recombined("GR")
    assert isinstance(G, GalerkinRecombined)
    assert np.array_equal(_dense(G.S), _dense(X.get_testspace("GR").S))
    for kind in ("G", "PG", "GR", "tau"):
        assert G.get_testspace(kind) is G
    W = G.get_testspace("G", name="W", fun_str="w")
    assert W.name == "W" and W.fun_str == "w" and W.dim == G.dim
    for j in (0, 1):
        A = G._matrices(0, (G, j))
        assert A is not None
        ref = _quadrature_matrix(G, 0, j, 0)
        assert np.allclose(_dense(A), ref, atol=ulp(100) * abs(ref).max())


@pytest.mark.parametrize("family", [Legendre, Chebyshev])
def test_integrated_testspaces_are_the_gr_basis(family):
    X = family(8)
    V = X.get_recombined("integrated")
    assert V.get_testspace("G") is V
    S = _dense(X.get_recombined("GR").S)
    for kind in ("PG", "GR", "tau"):
        G = V.get_testspace(kind)
        assert isinstance(G, GalerkinRecombined)
        assert np.array_equal(_dense(G.S), S)
    for j in (0, 1):
        A = G._matrices(0, (V, j))
        assert isinstance(A, DiaMatrix)
        ref = _quadrature_matrix(G, 0, j, 0, U=V)
        assert np.allclose(_dense(A), ref, atol=ulp(100) * abs(ref).max())
        assert _band(A) == 4 - j


def test_integrated_testspaces_need_alpha_equal_beta():
    V = Jacobi(6, alpha=0.5, beta=1).get_recombined("integrated")
    for kind in ("PG", "GR", "tau"):
        assert V.get_testspace(kind) is V


def test_gr_basis_needs_alpha_equal_beta():
    with pytest.raises(NotImplementedError, match="alpha = beta"):
        Jacobi(6, alpha=0.5, beta=1).get_recombined("GR")


def test_integrated_weak_robin_1d() -> None:
    # -u'' = f with u'(0) = k and u'(2) + alpha u(2) = h, both weakly
    alpha = 2
    V = FunctionSpace(8, Legendre, domain=(0, 2)).get_recombined("integrated")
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
