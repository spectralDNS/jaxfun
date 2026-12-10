"""Boundary integrals: ``inner(..., boundary=...)`` and ``CoordSys.unit_normal``."""

import jax.numpy as jnp
import pytest
import sympy as sp
from jax import Array

from jaxfun.coordinates import CoordSys, R, get_CoordSys
from jaxfun.galerkin import CartesianProduct, FunctionSpace, TensorProduct, inner
from jaxfun.galerkin.arguments import JAXFunction, TestFunction, TrialFunction
from jaxfun.galerkin.Fourier import Fourier
from jaxfun.galerkin.Legendre import Legendre
from jaxfun.la import BlockArray, Matrix, TPMatrices, TPMatrix
from jaxfun.operators import Div, Dot, Grad
from jaxfun.utils.common import lambdify, ulp


def load(*args, **kwargs) -> Array:
    """Return the boundary load vector of a scalar linear form."""
    b = inner(*args, kind="linear", **kwargs)
    assert isinstance(b, Array)
    return b


@pytest.fixture(scope="module")
def quadrilateral() -> CoordSys:
    """The bilinear map of [-1, 1]^2 onto the quadrilateral (0,0) (4,0) (3,2) (0,3)."""
    xi, eta = sp.symbols("xi eta", real=True)
    nodes = ((0, 0), (4, 0), (3, 2), (0, 3))
    phi = (
        (1 - xi) * (1 - eta) / 4,
        (1 + xi) * (1 - eta) / 4,
        (1 + xi) * (1 + eta) / 4,
        (1 - xi) * (1 + eta) / 4,
    )
    r = tuple(sum(phi[i] * nodes[i][k] for i in range(4)) for k in range(2))
    inside = (
        sp.Q.positive(xi + 1)
        & sp.Q.positive(1 - xi)
        & sp.Q.positive(eta + 1)
        & sp.Q.positive(1 - eta)
    )
    return get_CoordSys(
        "Q", sp.Lambda((xi, eta), r), assumptions=inside, symbolic_metric=True
    )


@pytest.fixture(scope="module")
def rectangle():
    """Raw Legendre on [0, 2] x [0, 3]."""
    return TensorProduct(
        FunctionSpace(4, Legendre, domain=(0, 2)),
        FunctionSpace(4, Legendre, domain=(0, 3)),
    )


def test_1d_end_values() -> None:
    D = FunctionSpace(5, Legendre, domain=(0, 4))
    v, u = TestFunction(D), TrialFunction(D)
    x = D.system.base_scalars()[0]
    P1 = D.eval_basis_functions(1.0)  # P_j(1) = 1
    Pm1 = D.eval_basis_functions(-1.0)
    assert jnp.allclose(load(v * x**2, boundary="right"), 16 * P1)
    assert jnp.allclose(load(v * x**2, boundary="left"), 0)
    # d/dx = df d/dX with df = 1/2: P_j'(-1) = (-1)^(j+1) j (j+1) / 2
    dv = load(sp.diff(v, x), boundary="left")
    assert jnp.allclose(dv, 0.5 * jnp.array([0.0, 1, -3, 6, -10]))
    A = inner(u * v, boundary="all", kind="bilinear").todense()
    assert jnp.allclose(A, jnp.outer(P1, P1) + jnp.outer(Pm1, Pm1))


def test_1d_jaxfunction_vanishing_on_boundary() -> None:
    # A coefficient that vanishes on the boundary still gives a load vector.
    D = FunctionSpace(4, Legendre, domain=(0, 2))
    v, uh = TestFunction(D), JAXFunction(jnp.ones(D.dim), D)
    x = D.system.base_scalars()[0]
    assert jnp.allclose(load(v * x * uh, boundary="left"), 0)
    assert jnp.allclose(load(v * x * (2 - x) * uh, boundary="all"), 0)


@pytest.mark.parametrize("boundary", [(0, "left"), "all"])
def test_2d_jaxfunction_matches_bilinear(rectangle, boundary) -> None:
    # (x + 1) * uh expands to a term x * uh that vanishes on x = 0.
    v, u = TestFunction(rectangle), TrialFunction(rectangle)
    x = rectangle.system.base_scalars()[0]
    c = jnp.arange(1.0, 17.0).reshape(4, 4)
    uh = JAXFunction(c, rectangle)
    A = inner(v * (x + 1) * u, boundary=boundary, kind="bilinear").todense()
    b = load(v * (x + 1) * uh, boundary=boundary)
    assert jnp.allclose(b.ravel(), A @ c.ravel(), rtol=1e-5)


@pytest.mark.parametrize(
    "boundary, length",
    [
        ("all", 10.0),
        (1, 4.0),
        ((0, "left"), 3.0),
        ([(0, "left"), (1, "right")], 5.0),
        ([0, (0, "left")], 6.0),  # repeated ends count once
    ],
)
def test_rectangle_boundary_lengths(rectangle, boundary, length: float) -> None:
    v = TestFunction(rectangle)
    assert load(v, boundary=boundary)[0, 0] == pytest.approx(length)


def test_unit_normal_on_every_end(rectangle) -> None:
    C = rectangle.system
    v = TestFunction(rectangle)
    b = load(v * Dot(C.unit_normal, C.unit_normal), boundary="all")
    assert b[0, 0] == pytest.approx(10.0)


def test_curvilinear_perimeter_and_divergence_theorem(quadrilateral) -> None:
    C = quadrilateral
    T = TensorProduct(FunctionSpace(6, Legendre), FunctionSpace(6, Legendre), system=C)
    v = TestFunction(T)
    perimeter = 7 + sp.sqrt(5) + sp.sqrt(10)
    assert load(v, boundary="all")[0, 0] == pytest.approx(float(perimeter))
    # ue = x^2 + y^2 has Laplacian 4, so its flux out of the domain is 4 times
    # the area 17/2. The flux integrand holds 1/J, so it needs more than the
    # default quadrature.
    x, y = C.rv
    ue = x**2 + y**2
    flux = load(v, Dot(Grad(ue), C.unit_normal), boundary="all", num_quad_points=30)
    assert flux[0, 0] == pytest.approx(34, rel=ulp(1000))


def test_periodic_axis_has_no_boundary() -> None:
    r, t = sp.symbols("r theta", real=True, positive=True)
    P = get_CoordSys("P", sp.Lambda((r, t), (r * sp.cos(t), r * sp.sin(t))))
    T = TensorProduct(
        FunctionSpace(4, Legendre, domain=(1, 2)), FunctionSpace(4, Fourier), system=P
    )
    v = TestFunction(T)
    # "all" is the two circles r = 1 and r = 2
    assert load(v, boundary="all")[0, 0] == pytest.approx(6 * jnp.pi)
    with pytest.raises(ValueError, match="periodic"):
        inner(v, boundary=1)


def test_zero_normal_flux_on_a_face(rectangle) -> None:
    # n_x = 0 on y = 3 erases the test function, evaluated or not
    v, u = TestFunction(rectangle), TrialFunction(rectangle)
    C = rectangle.system
    nx = Dot(C.i, C.unit_normal)
    for n in (nx, nx.doit()):
        assert jnp.allclose(load(v * n, boundary=(1, "right")), 0)
        A = inner(u * v * n, boundary=(1, "right"), kind="bilinear")
        assert jnp.allclose(A.todense(), 0)
    # On "all" only x = 0 and x = 2 contribute: 3 * (P_i(1) - P_i(-1)) for j = 0
    b = load(v * nx, boundary="all")
    assert jnp.allclose(b[:, 0], jnp.array([0.0, 6, 0, 6]), atol=1e-6)
    assert jnp.allclose(b[:, 1:], 0, atol=1e-6)


@pytest.mark.parametrize("boundary", ["left", "right", "all", 0, (0, "left")])
def test_1d_periodic_has_no_boundary(boundary) -> None:
    v = TestFunction(FunctionSpace(8, Fourier))
    with pytest.raises(ValueError, match="periodic"):
        inner(v, boundary=boundary)


def test_weak_robin_1d() -> None:
    # -u'' = f, u(-1) = 1 in the basis, u'(1) + alpha u(1) = g weakly
    alpha = 2
    D = FunctionSpace(8, Legendre, {"left": {"D": 1}})
    x = D.system.base_scalars()[0]
    ue = 1 + (x + 1) ** 3 - (x + 1) ** 2
    u, v = TrialFunction(D), TestFunction(D)
    n = D.system.unit_normal
    A, b = inner(Dot(Grad(u), Grad(v)) + v * Div(Grad(ue)), kind="system")
    Ar, br = inner(alpha * u * v, boundary="right", kind="system")
    g = load(v * (Dot(Grad(ue), n) + alpha * ue), boundary="right")
    assert isinstance(A, Matrix) and isinstance(Ar, Matrix)
    assert isinstance(b, Array) and isinstance(br, Array)
    uh = (A + Ar).solve(b + br + g)
    X = D.mesh()
    assert jnp.abs(D.backward(uh) - lambdify(x, ue)(X)).max() < ulp(100)


@pytest.mark.integration
def test_weak_robin_2d_with_lifting() -> None:
    # Dirichlet data in x through a lifting, Robin on y = -1 and y = 1 weakly
    alpha = 3
    C = R(2)
    x, y = C.base_scalars()
    ue = (1 + x) * y**3 + x**2 * y
    bcs = {"left": {"D": ue.subs(x, -1)}, "right": {"D": ue.subs(x, 1)}}
    T = TensorProduct(FunctionSpace(6, Legendre, bcs), FunctionSpace(6, Legendre))
    u, v = TrialFunction(T), TestFunction(T)
    A, b = inner(Dot(Grad(u), Grad(v)) + v * Div(Grad(ue)), kind="system")
    Ar, br = inner(alpha * u * v, boundary=1, kind="system")
    g = load(v, Dot(Grad(ue), C.unit_normal) + alpha * ue, boundary=1)
    assert isinstance(A, TPMatrices) and isinstance(Ar, TPMatrix | TPMatrices)
    assert isinstance(b, Array) and isinstance(br, Array)
    uh = (A + Ar).solve(b + br + g)
    X, Y = T.mesh()
    error = jnp.abs(T.evaluate_mesh(uh) - lambdify((x, y), ue)(X, Y)).max()
    assert error < ulp(1000)


def test_vector_test_space(rectangle) -> None:
    C = rectangle.system
    w = TestFunction(CartesianProduct(rectangle, rectangle, rank=1))
    res = inner(Dot(w, C.unit_normal), boundary="all")
    assert isinstance(res, BlockArray)
    wx, wy = res.data
    # x-component: (P_j(1) - P_j(-1)) times the length 3 of the x-ends, k = 0
    tol = ulp(100)
    assert jnp.allclose(wx[:, 0], jnp.array([0.0, 6, 0, 6]))
    assert jnp.allclose(wx[:, 1:], 0, atol=tol)
    assert jnp.allclose(wy[0], jnp.array([0.0, 4, 0, 4]))
    assert jnp.allclose(wy[1:], 0, atol=tol)


def test_jaxfunction_is_evaluated_at_the_end(rectangle) -> None:
    uf = JAXFunction(jnp.ones(rectangle.num_dofs), rectangle)
    v = TestFunction(rectangle)
    # uf(2, y) = 4 sum_k P_k(Y), so b_jk = (3/2) * 4 * 2/(2k+1)
    b = load(v * uf, boundary=(0, "right"))
    expected = jnp.array([12 / (2 * k + 1) for k in range(4)])
    assert jnp.allclose(b, jnp.broadcast_to(expected, (4, 4)))
    with pytest.raises(NotImplementedError, match="JAXFunction"):
        inner(v * uf**2, boundary=(0, "right"))


def test_bad_boundaries(rectangle) -> None:
    C = rectangle.system
    v = TestFunction(rectangle)
    with pytest.raises(ValueError, match="only defined on a boundary"):
        inner(v * Dot(Grad(C.x**2), C.unit_normal))
    with pytest.raises(ValueError, match="1D space"):
        inner(v, boundary="left")
    with pytest.raises(ValueError, match="no axis 2"):
        inner(v, boundary=2)
    with pytest.raises(ValueError, match="side"):
        inner(v, boundary=(0, "top"))  # ty:ignore[invalid-argument-type]
