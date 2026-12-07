import pytest
import sympy as sp
import sympy.vector as sp_vector

from jaxfun.coordinates import (
    BaseDyadic,
    BaseScalar,
    BaseVector,
    CartCoordSys,
    CartesianScalar,
    R,
    get_CoordSys,
    x,
    y,
    z,
)


def test_cartesian_construction_defaults():
    N = CartCoordSys("N", (x, y, z))
    assert N.is_cartesian
    assert len(N.base_vectors()) == 3
    assert {v._name for v in N.base_vectors()} == {"N.i", "N.j", "N.k"}
    assert all(isinstance(s, BaseScalar) for s in N.base_scalars())
    R3 = R(3)
    assert R3.is_cartesian
    assert len(R3.base_vectors()) == 3
    assert {v._name for v in R3.base_vectors()} == {"R3.i", "R3.j", "R3.k"}
    assert all(isinstance(s, BaseScalar) for s in R3.base_scalars())


def test_curvilinear_construction():
    r, theta, zeta = sp.symbols("r theta zeta", real=True, positive=True)
    C = get_CoordSys(
        "C", sp.Lambda((r, theta, zeta), (r * sp.cos(theta), r * sp.sin(theta), zeta))
    )
    assert not C.is_cartesian
    assert C._parent is not None
    assert C._parent.is_cartesian
    # base vector names derive from variable names
    names = {v._name for v in C.base_vectors()}
    assert any("b_r" in n for n in names)
    assert isinstance(C.r, BaseScalar) and isinstance(C.b_r, BaseVector)


def test_cartesian_coordinates_belong_to_their_system():
    r, theta = sp.symbols("r theta", real=True, positive=True)
    P = get_CoordSys("P", sp.Lambda((r, theta), (r * sp.cos(theta), r * sp.sin(theta))))
    E = get_CoordSys(
        "E",
        sp.Lambda((r, theta), (sp.cosh(r) * sp.cos(theta), sp.sinh(r) * sp.sin(theta))),
    )
    R2 = R(2)
    assert isinstance(P.x, CartesianScalar) and str(P.x) == "x"
    assert len({P.x, E.x, R2.x}) == 3
    # P.x**2 in SymPy's cache must not leak P's map into other systems
    assert (P.x**2).doit() == P.r**2 * sp.cos(P.theta) ** 2
    assert (E.x**2).doit() == sp.cosh(E.r) ** 2 * sp.cos(E.theta) ** 2
    assert (R2.x**2).doit() == R2.x**2


def test_sympy_rewrites_keep_the_system():
    xi, eta = sp.symbols("xi eta", real=True)
    C = get_CoordSys(
        "C", sp.Lambda((xi, eta), ((1 + xi) * (7 - eta), (1 + eta) * (5 - xi)))
    )
    xi, eta = C.base_scalars()
    # signsimp would turn 7 - eta in the map into -(eta - 7) and rebuild C
    out = sp.signsimp(xi * eta)
    assert all(s.system == C for s in out.atoms(BaseScalar))
    assert out.diff(xi) == eta


def test_derivative_with_respect_to_cartesian_coordinates():
    r, theta = sp.symbols("r theta", real=True, positive=True)
    P = get_CoordSys("P", sp.Lambda((r, theta), (r * sp.cos(theta), r * sp.sin(theta))))
    x, y, r = P.x, P.y, P.r
    f = x**2 * y
    assert x.diff(r) == 0  # unevaluated, x does not depend on r
    assert f.diff(x) == 2 * x * y
    assert sp.Derivative(f, x).doit() == (2 * x * y).doit()
    assert sp.Derivative(f, (x, 2)).doit() == (2 * y).doit()
    assert sp.Derivative(f, r).doit() == f.doit().diff(r)


def test_invalid_base_scalar_index():
    r = sp.symbols("r", real=True)
    C = get_CoordSys("C", sp.Lambda((r,), (r,)))
    with pytest.raises(ValueError):
        BaseScalar(5, C)


def test_invalid_base_vector_index():
    r = sp.symbols("r", real=True)
    C = get_CoordSys("C", sp.Lambda((r,), (r,)))
    with pytest.raises(ValueError):
        BaseVector(5, C)


def test_basedyadic_zero_shortcut():
    N = CartCoordSys("N", (x, y, z))
    with pytest.raises(TypeError):
        BaseDyadic(N.i, sp_vector.VectorZero())  # ty:ignore[invalid-argument-type]
