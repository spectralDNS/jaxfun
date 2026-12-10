"""Integrals without a test function: ``inner(1, f)``, over a domain or boundary."""

import jax.numpy as jnp
import pytest
import sympy as sp

from jaxfun.coordinates import get_CoordSys
from jaxfun.galerkin import (
    CartesianProduct,
    FunctionSpace,
    JAXFunction,
    TensorProduct,
    TensorProductSpace,
    TrialFunction,
)
from jaxfun.galerkin.Chebyshev import Chebyshev
from jaxfun.galerkin.Fourier import Fourier
from jaxfun.galerkin.inner import inner
from jaxfun.galerkin.Legendre import Legendre
from jaxfun.operators import Div, Dot, Grad
from jaxfun.utils.common import ulp

TOL = ulp(1000)


def rectangle(family) -> TensorProductSpace:
    """Raw space on [0, 2] x [0, 3]."""
    return TensorProduct(
        FunctionSpace(4, family, domain=(0, 2)), FunctionSpace(4, family, domain=(0, 3))
    )


@pytest.mark.parametrize("family", (Legendre, Chebyshev))
def test_domain_and_boundary_integrals(family) -> None:
    # Unweighted for Chebyshev too
    T = rectangle(family)
    C = T.system
    x, y = C.base_scalars()
    uh = JAXFunction(x**3 * y**2 + y, T)
    assert inner(1, uh) == pytest.approx(45, rel=TOL)
    assert inner(uh) == pytest.approx(45, rel=TOL)
    # int_0^2 d/dy(x^3 y^2 + y) at y = 3 dx = int_0^2 (6 x^3 + 1) dx
    flux = inner(1, Dot(Grad(uh), C.unit_normal), boundary=(1, "right"))
    assert flux == pytest.approx(26, rel=TOL)
    # Nonlinear in uh, over the domain
    exact = sp.integrate((x**3 * y**2 + y) ** 2, (x, 0, 2), (y, 0, 3))
    assert inner(1, uh**2) == pytest.approx(float(exact), rel=TOL)


def test_sum_of_linear_terms_on_a_boundary() -> None:
    # Each occurrence of uh gets its own coefficient symbol, but the sum is linear
    T = rectangle(Legendre)
    x, y = T.system.base_scalars()
    uh = JAXFunction(x**2 * y, T)
    both = inner(1, 2 * uh + uh.diff(x), boundary=(1, "right"))
    assert both == pytest.approx(28, rel=TOL)  # int_0^2 3(2x^2 + 2x) dx


def test_none_quad_points_from_the_jaxfunction() -> None:
    # A None axis takes the JAXFunction's points, not the constant test space's
    T = rectangle(Legendre)
    x, y = T.system.base_scalars()
    uh = JAXFunction(x**2 * y**2, T)
    for n in ((None, 4), (4, None)):
        assert inner(1, uh, num_quad_points=n) == pytest.approx(24, rel=TOL)


def test_1d() -> None:
    D = FunctionSpace(5, Chebyshev, domain=(0, 4))
    x = D.system.base_scalars()[0]
    uh = JAXFunction(x**2, D)
    assert inner(1, uh) == pytest.approx(64 / 3, rel=TOL)
    assert inner(1, uh, boundary="right") == pytest.approx(16, rel=TOL)
    flux = inner(1, Dot(Grad(uh), D.system.unit_normal), boundary="all")
    assert flux == pytest.approx(8, rel=TOL)


def test_flux_out_of_a_quadrilateral() -> None:
    xi, eta = sp.symbols("xi eta", real=True)
    nodes = ((0, 0), (4, 0), (3, 2), (0, 3))
    phi = (
        (1 - xi) * (1 - eta) / 4,
        (1 + xi) * (1 - eta) / 4,
        (1 + xi) * (1 + eta) / 4,
        (1 - xi) * (1 + eta) / 4,
    )
    r = tuple(sum(phi[i] * nodes[i][k] for i in range(4)) for k in range(2))
    C = get_CoordSys("IQ", sp.Lambda((xi, eta), r), symbolic_metric=True)
    D = FunctionSpace(4, Chebyshev)
    T = TensorProduct(D, D, system=C)
    X, Y = C.rv
    uh = JAXFunction(X**2 + Y**2, T)
    # By the divergence theorem: the Laplacian 4 times the area 17/2
    flux = inner(1, Dot(Grad(uh), C.unit_normal), boundary="all")
    assert flux == pytest.approx(34, rel=TOL)


def test_periodic_axis() -> None:
    t, r = sp.symbols("theta r", real=True, positive=True)
    P = get_CoordSys("IP", sp.Lambda((t, r), (r * sp.cos(t), r * sp.sin(t))))
    T = TensorProduct(
        FunctionSpace(4, Fourier), FunctionSpace(4, Legendre, domain=(1, 2)), system=P
    )
    theta, rho = P.base_scalars()
    uh = JAXFunction(rho**2 * (1 + sp.cos(theta)), T)
    assert inner(1, uh) == pytest.approx(7.5 * jnp.pi, rel=TOL)
    # On the circle r = 2: int 4 (1 + cos) 2 dtheta
    assert inner(1, uh, boundary=(1, "right")) == pytest.approx(16 * jnp.pi, rel=TOL)


def test_odd_fourier_function() -> None:
    # A non-even function has imaginary coefficients, conjugated wrongly before
    F = FunctionSpace(8, Fourier)
    x = F.system.base_scalars()[0]
    uh = JAXFunction(sp.sin(x), F)
    assert inner(1, sp.sin(x) * uh) == pytest.approx(jnp.pi, rel=TOL)
    assert inner(1, sp.cos(x) * uh) == pytest.approx(0, abs=ulp(1000))


def test_vector_flux() -> None:
    T = rectangle(Legendre)
    C = T.system
    x, y = C.base_scalars()
    W = CartesianProduct(T, T, rank=1)
    w = JAXFunction(x * C.i + y**2 * C.j, W)
    # int w.n ds = int div(w) dx = 6 + 2 * 9
    assert inner(1, Dot(w, C.unit_normal), boundary="all") == pytest.approx(24, rel=TOL)
    assert inner(1, Div(w)) == pytest.approx(24, rel=TOL)


def test_bad_integrands() -> None:
    T = rectangle(Legendre)
    x = T.system.base_scalars()[0]
    uh = JAXFunction(jnp.ones(T.num_dofs), T)
    with pytest.raises(ValueError, match="needs a JAXFunction"):
        inner(1, x**2)
    with pytest.raises(ValueError, match="No TestFunction"):
        inner(1, TrialFunction(T))
    other = TensorProduct(FunctionSpace(4, Legendre), FunctionSpace(4, Legendre))
    with pytest.raises(ValueError, match="share one domain"):
        inner(1, uh * JAXFunction(jnp.ones(other.num_dofs), other))
    with pytest.raises(NotImplementedError, match="JAXFunction"):
        inner(1, uh**2, boundary=0)
    with pytest.raises(ValueError, match="assembled linear"):
        inner(1, uh, kind="bilinear")
