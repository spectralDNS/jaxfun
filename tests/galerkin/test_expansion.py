from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from jax import Array

from jaxfun import Domain
from jaxfun.galerkin import (
    Chebyshev,
    Fourier,
    FunctionSpace,
    Jacobi,
    JAXFunction,
    Legendre,
    OrthogonalExpansion,
    Ultraspherical,
)
from jaxfun.galerkin.orthogonal import OrthogonalSpace
from jaxfun.utils.common import ulp

polynomial_spaces = (
    lambda N, d: Chebyshev.Chebyshev(N, domain=d),
    lambda N, d: Legendre.Legendre(N, domain=d),
    lambda N, d: Jacobi.Jacobi(N, domain=d, alpha=1, beta=2),
    lambda N, d: Ultraspherical.Ultraspherical(N, domain=d),
)
polynomial_ids = ("Chebyshev", "Legendre", "Jacobi", "Ultraspherical")


@pytest.fixture(params=polynomial_spaces, ids=polynomial_ids)
def pspace(request: pytest.FixtureRequest):
    return request.param


@pytest.fixture(params=(None, Domain(0, 1)), ids=("domain-default", "domain-mapped"))
def domain(request: pytest.FixtureRequest) -> Domain | None:
    return request.param


def random_expansion(S: OrthogonalSpace, seed: int) -> OrthogonalExpansion:
    rng = np.random.default_rng(seed)
    return OrthogonalExpansion(jnp.array(rng.standard_normal(S.N)), S)


def points(S: OrthogonalSpace) -> jax.Array:
    a, b = float(S.domain.lower), float(S.domain.upper)
    return jnp.linspace(a, b, 7)


def test_product(pspace, domain: Domain | None):
    a = random_expansion(pspace(5, domain), 0)
    b = random_expansion(pspace(3, domain), 1)
    X = points(a.space)
    p = a * b
    assert p.N == 7
    assert jnp.allclose(p(X), a(X) * b(X), atol=ulp(1000))
    assert jnp.allclose((a**2)(X), a(X) ** 2, atol=ulp(1000))
    assert (a**2).N == 9


def test_mul_x(pspace, domain: Domain | None):
    a = random_expansion(pspace(4, domain), 2)
    x = a.space.system.x
    X = points(a.space)
    for p in (x * a, a * x):
        assert p.N == 5
        assert jnp.allclose(p(X), X * a(X), atol=ulp(100))
    q = (x**2 / 2 - 3 * x + 1) * a
    assert q.N == 6
    assert jnp.allclose(q(X), (X**2 / 2 - 3 * X + 1) * a(X), atol=ulp(1000))


def test_mul_non_polynomial():
    a = random_expansion(Legendre.Legendre(3), 0)
    x = a.space.system.x
    for expr in (sp.sin(x), 1 / x, sp.Symbol("y") * x):
        with pytest.raises(TypeError):
            expr * a


def test_add_sub_scale(pspace):
    a = random_expansion(pspace(5, None), 3)
    b = random_expansion(pspace(3, None), 4)
    X = points(a.space)
    assert (a + b).N == 5
    assert jnp.allclose((a + b)(X), a(X) + b(X), atol=ulp(100))
    assert jnp.allclose((b - a)(X), b(X) - a(X), atol=ulp(100))
    assert jnp.allclose((2 - a)(X), 2 - a(X), atol=ulp(100))
    assert jnp.allclose((a + 1.5)(X), a(X) + 1.5, atol=ulp(100))
    assert jnp.allclose((3 * a / 2)(X), 1.5 * a(X), atol=ulp(100))
    assert jnp.allclose((a**0)(X), 1.0, atol=ulp(100))


def test_add_a_constant_of_a_wider_dtype():
    L = Legendre.Legendre(2)
    u = OrthogonalExpansion(jnp.array([1, 2]), L)
    X = points(L)
    for c in (0.5, 0.5j, sp.I / 2):
        assert jnp.allclose((u + c)(X), u(X) + complex(c), atol=ulp(100))
        assert jnp.allclose((c - u)(X), complex(c) - u(X), atol=ulp(100))


def test_deriv(domain: Domain | None):
    # u = x**2 in the Chebyshev basis
    T = Chebyshev.Chebyshev(3, domain=domain)
    x = OrthogonalExpansion.from_expr(T.system.x, T)
    u = x * x
    X = points(T)
    assert jnp.allclose(u.deriv()(X), 2 * X, atol=ulp(100))
    assert jnp.allclose(u.deriv(2)(X), 2.0, atol=ulp(1000))
    assert (u.N, u.deriv().N, u.deriv(2).N, u.deriv(6).N) == (5, 4, 3, 1)


def test_deriv_drops_zero_coefficients(pspace):
    u = random_expansion(pspace(5, None), 8)
    full = u.space.derivative_coeffs(u.coef, 2)
    assert u.deriv(2).N == 3
    assert jnp.array_equal(u.deriv(2).coef, full[:3]) and not full[3:].any()
    F = Fourier.Fourier(6)
    assert random_expansion(F, 9).deriv().N == 6


def test_deriv_of_the_nyquist_mode():
    """The series derivative keeps the Nyquist mode that interpolation drops."""
    X = jnp.linspace(0.1, 6.0, 7)
    u = OrthogonalExpansion(jnp.array([0, 0, 1, 0j]), Fourier.Fourier(4))
    assert jnp.allclose(u(X), jnp.exp(-2j * X), atol=ulp(10))
    for k in (1, 2, 3):
        d = u.deriv(k)
        assert d.N == 4
        assert jnp.allclose(d(X), (-2j) ** k * jnp.exp(-2j * X), atol=ulp(100))
    # cos(2x), whose odd derivatives need 2 as an interior wavenumber
    w = OrthogonalExpansion(jnp.array([0, 0, 1 + 0j]), Fourier.RFourier(4))
    assert jnp.allclose(w(X), jnp.cos(2 * X), atol=ulp(10))
    sine, cosine = 2 * jnp.sin(2 * X), 4 * jnp.cos(2 * X)
    for d, N, exact in (
        (w.deriv(), 4, -sine),
        (w.deriv(2), 3, -cosine),
        (w.deriv(3), 4, 4 * sine),
        (w.deriv().deriv(), 5, -cosine),
    ):
        assert d.N == N
        assert jnp.allclose(d(X), exact, atol=ulp(100))


def test_deriv_of_a_constant(pspace):
    u = random_expansion(pspace(2, None), 3)
    for w in (u.deriv().deriv(), u.deriv(2).deriv(), u.deriv(3)):
        assert w.N == 1 and not w.coef.any()


def test_integ(pspace, domain: Domain | None):
    u = random_expansion(pspace(5, domain), 10)
    a, b = float(u.space.domain.lower), float(u.space.domain.upper)
    w = u.integ()
    assert w.N == 6
    assert jnp.allclose(w.deriv().coef, u.coef, atol=ulp(100))
    assert jnp.allclose(w(jnp.array([a])), 0.0, atol=ulp(100))
    w2 = u.integ(2, k=[1.0, 2.0], lbnd=b)
    assert w2.N == 7
    assert jnp.allclose(w2.deriv(2).coef, u.coef, atol=ulp(1000))
    assert jnp.allclose(w2(jnp.array([b])), 2.0, atol=ulp(100))
    assert jnp.allclose(w2.deriv()(jnp.array([b])), 1.0, atol=ulp(100))


def test_integ_numpy_and_definite_integral():
    c = np.array([1.0, 2.0, 3.0])
    u = OrthogonalExpansion(jnp.array(c), Chebyshev.Chebyshev(3))
    w = u.integ(2, k=[1.0, -1.0], lbnd=0.5)
    ref = np.polynomial.chebyshev.chebint(c, m=2, k=[1.0, -1.0], lbnd=0.5)
    assert np.allclose(w.coef, ref, atol=ulp(100))
    x = Legendre.Legendre(2, domain=Domain(0, 2)).system.x
    p = OrthogonalExpansion.from_expr(x**2, Legendre.Legendre, domain=Domain(0, 2))
    assert jnp.allclose(p.integ()(jnp.array([2.0])), 8 / 3, atol=ulp(100))
    with pytest.raises(NotImplementedError):
        random_expansion(Fourier.Fourier(4), 0).integ()


def test_fourier_product():
    F = Fourier.Fourier(6)
    a = random_expansion(F, 5)
    b = random_expansion(Fourier.Fourier(4), 6)
    X = points(F)
    p = a * b
    assert p.N == 10
    assert jnp.allclose(p(X), a(X) * b(X), atol=ulp(1000))
    with pytest.raises(NotImplementedError):
        a.mul_x()


def test_different_bases_raise():
    a = random_expansion(Chebyshev.Chebyshev(3), 0)
    b = random_expansion(Legendre.Legendre(3), 0)
    with pytest.raises(TypeError):
        a + b


def test_jaxfunction_round_trip():
    D = FunctionSpace(5, Legendre.Legendre, bcs={"left": {"D": 1}, "right": {"D": 2}})
    u = JAXFunction(jnp.arange(1.0, D.dim + 1), D)
    p = OrthogonalExpansion.from_jaxfunction(u)
    assert p.N == 5
    assert jnp.allclose(p(points(p.space)), u(points(p.space)), atol=ulp(100))
    assert jnp.allclose(
        cast(Array, p.to_jaxfunction(D).array), cast(Array, u.array), atol=ulp(100)
    )
    with pytest.raises(ValueError):
        (p * p).to_jaxfunction(D)


def test_pytree():
    a = random_expansion(Chebyshev.Chebyshev(4), 7)
    X = points(a.space)
    f = jax.jit(lambda p: (p * p)(X))
    assert jnp.allclose(f(a), a(X) ** 2, atol=ulp(1000))
    g = jax.grad(lambda c: (OrthogonalExpansion(c, a.space) ** 2)(X).sum())(a.coef)
    assert g.shape == (4,)
    # x * a and integ build recurrence matrices while tracing
    x = a.space.system.x
    assert jnp.allclose(jax.jit(lambda p: (x * p)(X))(a), X * a(X), atol=ulp(100))
    assert jnp.allclose(jax.jit(lambda p: p.integ().coef)(a), a.integ().coef)


def test_jaxfunction_to_expansion():
    D = FunctionSpace(5, Chebyshev.Chebyshev, bcs={"left": {"D": 1}, "right": {"D": 2}})
    u = JAXFunction(jnp.arange(1.0, D.dim + 1), D)
    p = u.to_expansion()
    assert isinstance(p, OrthogonalExpansion)
    assert isinstance(p.space, Chebyshev.Chebyshev) and p.N == 5
    X = points(p.space)
    assert jnp.allclose(p(X), u(X), atol=ulp(100))
    assert jnp.allclose((p * p)(X), u(X) ** 2, atol=ulp(1000))
    # A JAXFunction operand is converted, also in a product
    for w in (p + u, p * u, u * p):
        assert isinstance(w, OrthogonalExpansion)
    assert jnp.allclose((p * u)(X), u(X) ** 2, atol=ulp(1000))


def test_sizes():
    a = random_expansion(Legendre.Legendre(4), 0)
    p = a * a
    assert (p.N, p.dim, p.num_dofs, p.shape, p.degree) == (7, 7, 7, (7,), 6)


def test_str():
    u = OrthogonalExpansion(jnp.array([1.0, 2.0]), Legendre.Legendre(2))
    assert str(u) == repr(u) == "OrthogonalExpansion([1. 2.], Legendre)"


def test_trim():
    C = Chebyshev.Chebyshev(6)
    u = OrthogonalExpansion(jnp.array([1.0, 0.5, 1e-3, 0.0, ulp(1) / 2, 0.0]), C)
    assert u.trim().N == 3
    assert u.trim(tol=1e-2).N == 2
    assert u.trim(tol=2.0).N == 1
    # Fourier drops the highest wavenumbers, from the middle of the array
    F = Fourier.Fourier(8)
    c = jnp.zeros(8, dtype=complex).at[2].set(1).at[-2].set(1)  # 2 cos(2x)
    w = OrthogonalExpansion(c, F).trim()
    assert w.N == 6
    X = points(F)
    assert jnp.allclose(w(X), 2 * jnp.cos(2 * X), atol=ulp(100))


@pytest.mark.parametrize(
    "family, kwargs",
    [
        (Chebyshev.Chebyshev, {}),
        (Legendre.Legendre, {"domain": Domain(0, 1)}),
        (Jacobi.Jacobi, {"alpha": 1, "beta": 2}),
    ],
)
def test_from_expr_class_polynomial(family, kwargs):
    x = Chebyshev.Chebyshev(2).system.x
    u = OrthogonalExpansion.from_expr(x**3 - 2 * x, family, **kwargs)
    assert isinstance(u.space, family) and u.N == 4
    assert u.space.parameters == family(2, **kwargs).parameters
    X = points(u.space)
    assert jnp.allclose(u(X), X**3 - 2 * X, atol=ulp(100))


@pytest.mark.parametrize(
    "family, atol", [(Chebyshev.Chebyshev, ulp(20)), (Legendre.Legendre, ulp(1000))]
)
def test_from_expr_class_resolves(family, atol):
    x = Chebyshev.Chebyshev(2).system.x
    u = OrthogonalExpansion.from_expr(sp.exp(x) * sp.sin(3 * x), family)
    assert u.N < 32
    X = points(u.space)
    assert jnp.allclose(u(X), jnp.exp(X) * jnp.sin(3 * X), atol=atol, rtol=0)


def test_from_expr_class_fourier():
    F = Fourier.Fourier(2)
    y = F.system.x
    u = OrthogonalExpansion.from_expr(sp.sin(2 * y), Fourier.Fourier, system=F.system)
    assert u.N == 6


def real_spectrum(n: int, seed: int) -> Array:
    """Half spectrum of a real field: k = 0 and the Nyquist mode are real."""
    rng = np.random.default_rng(seed)
    c = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    c[[0, -1]] = c[[0, -1]].real
    return jnp.asarray(c)


def test_rfourier_arithmetic():
    # n_extra=1 stores a padding row, as on two devices; the expansion drops it
    R = Fourier.RFourier(8, n_extra=1)
    a = OrthogonalExpansion(jnp.pad(real_spectrum(5, 0), (0, 1)), R)
    b = OrthogonalExpansion(real_spectrum(4, 1), R.resized(4))
    assert (a.N, b.N) == (5, 4)
    X = points(R)
    assert jnp.allclose((a * b)(X), a(X) * b(X), atol=ulp(1000))
    assert (a * b).N == 8
    assert jnp.allclose((a - b)(X), a(X) - b(X), atol=ulp(100))
    # The Nyquist mode of a becomes an interior mode and back
    assert jnp.allclose(a.resize(9)(X), a(X), atol=ulp(100))
    assert jnp.allclose(a.resize(9).resize(5).coef, a.coef, atol=ulp(10))
    with pytest.raises(NotImplementedError):
        a.mul_x()
    # A real field stays real
    assert jnp.allclose((a / 2 + 1.5)(X), a(X) / 2 + 1.5, atol=ulp(100))
    for complex_result in (
        lambda: 1j * a,
        lambda: a / 1j,
        lambda: a + 0.5j,
        lambda: sp.I - a,
    ):
        with pytest.raises(TypeError, match="real fields"):
            complex_result()


def test_rfourier_from_expr_to_jaxfunction():
    R = Fourier.RFourier(2)
    y = R.system.x
    u = OrthogonalExpansion.from_expr(sp.cos(3 * y), Fourier.RFourier, system=R.system)
    # cos(3y) stays an interior mode, with an empty Nyquist mode above it
    assert u.N == 5
    V = FunctionSpace(12, Fourier.RFourier, system=R.system, n_extra=1)
    w = u.to_jaxfunction(V)
    assert len(cast(Array, w.array)) == V.N
    X = points(R)
    uX = V.evaluate(X, cast(Array, w.array))
    assert jnp.allclose(uX, jnp.cos(3 * X), atol=ulp(100))
    assert OrthogonalExpansion.from_jaxfunction(w).dim == V.n_real


def test_from_expr_class_unresolved():
    x = Chebyshev.Chebyshev(2).system.x
    with pytest.raises(ValueError, match="not resolved"):
        OrthogonalExpansion.from_expr(sp.Abs(x), Chebyshev.Chebyshev, N_max=32)


def test_from_expr_class_rejects_an_aliased_candidate():
    # cos(16x) is exactly 1 at the 16 Fourier points, so its projection there is
    # a constant with an empty tail; off the mesh it is wrong by up to 2.
    x = Fourier.Fourier(2).system.x
    with pytest.raises(ValueError, match="not resolved"):
        OrthogonalExpansion.from_expr(sp.cos(16 * x), Fourier.Fourier, N_max=16)
