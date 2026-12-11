from typing import cast

import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from numpy.polynomial import chebyshev as npcheb, legendre as nplegendre

from jaxfun.coordinates import R
from jaxfun.galerkin import (
    Chebyshev,
    ChebyshevU,
    FunctionSpace,
    JAXFunction,
    Legendre,
    TestFunction,
    TrialFunction,
    inner,
)
from jaxfun.galerkin.composite import (
    BCGeneric,
    BoundaryConditions,
    Composite,
    DirectSum,
    Stencil,
    get_bc_basis,
    get_stencil_matrix,
)
from jaxfun.la import DiaMatrix
from jaxfun.operators import Div, Grad
from jaxfun.utils.common import Domain, lambdify, n, ulp


def test_boundary_conditions_basic():
    bc = BoundaryConditions({"left": {"D": 1, "N": 0}, "right": {"D": 0}})
    assert bc.orderednames() == ["LD", "LN", "RD"]
    assert bc.num_bcs() == 3
    assert bc.num_derivatives() == 1  # One N contributes one derivative order
    assert not bc.is_homogeneous()
    h = bc.get_homogeneous()
    assert h.is_homogeneous()


def test_get_stencil_matrix_special_cases():
    # Special case LDRD for Chebyshev and Legendre
    bcs_dd = BoundaryConditions({"left": {"D": 0}, "right": {"D": 0}})
    C = Chebyshev.Chebyshev(8)
    L = Legendre.Legendre(8)
    stC = get_stencil_matrix(bcs_dd, C)
    stL = get_stencil_matrix(bcs_dd, L)
    assert stC[0] == 1 and stC[2] == -1
    assert stL[0] == 1 and stL[2] == -1
    # Special case LDLNRDRN
    bcs_dn = BoundaryConditions({"left": {"D": 0, "N": 0}, "right": {"D": 0, "N": 0}})
    stC2 = get_stencil_matrix(bcs_dn, C)
    stL2 = get_stencil_matrix(bcs_dn, L)
    # Should have keys 0,2,4
    assert set(stC2.keys()) == {0, 2, 4}
    assert set(stL2.keys()) == {0, 2, 4}


@pytest.mark.parametrize(
    "space", (Legendre.Legendre, Chebyshev.Chebyshev, ChebyshevU.ChebyshevU)
)
def test_composite_and_mass_matrix(space):
    bcs = {"left": {"D": 0}, "right": {"D": 0}}
    C = Composite(10, space, bcs)
    # Mass matrix should be SPD and same shape as dim
    M = C.mass_matrix().todense()
    assert M.shape == (C.dim, C.dim)


def test_directsum_dim_counts_the_lifting_and_num_dofs_the_unknowns():
    D = FunctionSpace(8, Chebyshev.Chebyshev, bcs={"left": {"D": 1}, "right": {"D": 2}})
    assert isinstance(D, DirectSum)
    assert D.dim == 8
    assert D.num_dofs == 6


@pytest.mark.parametrize(
    "space", (Legendre.Legendre, Chebyshev.Chebyshev, ChebyshevU.ChebyshevU)
)
def test_bcgeneric_space(space):
    bcs = {"left": {"D": 0, "N": 1}, "right": {"D": 2}}
    B = BCGeneric(space, bcs)
    assert B.dim == 3
    # quad_points_and_weights should use M when N==0
    xw = B.quad_points_and_weights()
    assert xw[0].shape[0] == B.orthogonal.num_quad_points


@pytest.mark.parametrize("kind", ("PG", "GR"))
def test_lifting_of_derivative_conditions(kind):
    # Neumann conditions alone skip the lowest mode, so there are two lifting
    # functions over three modes.
    V = FunctionSpace(
        6, Chebyshev.Chebyshev, bcs={"left": {"N": -1}, "right": {"N": 3}}
    )
    assert isinstance(V, DirectSum)
    B = V[1]
    assert B.S.shape == (B.dim, B.N) == (2, 3)
    W = V.get_testspace(kind)
    Sw, Sb = np.asarray(W.S.todense()), np.asarray(B.S.todense())
    h = np.asarray(W.orthogonal.norm_squared())
    exact = (Sw[:, :3] * h[:3]) @ Sb.T
    z = W.matrices(0, (B, 0))
    assert z is not None
    assert np.allclose(np.asarray(z.todense()), exact)
    z = W.matrices(0, (B, 1), q=1)
    assert z is not None
    assert z.shape == exact.shape


@pytest.mark.parametrize(
    "space", (Legendre.Legendre, Chebyshev.Chebyshev, ChebyshevU.ChebyshevU)
)
def test_direct_sum_evaluate_backward(space):
    bcs = {"left": {"D": 1}, "right": {"D": 2}}
    FS = FunctionSpace(6, space, bcs=bcs)
    assert isinstance(FS, DirectSum)
    C, _ = FS[0], FS[1]
    c = jnp.ones(C.dim)
    val = FS.evaluate(0.1, c)
    # Evaluate should add base solution and boundary lift
    assert jnp.isfinite(val)
    u = jnp.ones(C.dim)
    uh = FS.backward(u)
    assert uh.shape[0] == C.num_quad_points
    u = JAXFunction(jnp.zeros(4), FS)
    assert u(1) == 2.0
    assert u(-1) == 1.0


def test_direct_sum_names():
    bcs = {"left": {"D": 0}, "right": {"D": 1}}
    V = FunctionSpace(6, Chebyshev.Chebyshev, bcs=bcs, name="V")
    assert isinstance(V, DirectSum)
    assert (V.name, V[0].name, V[1].name) == ("V", "V_0", "V_b")
    assert V.composition == "V_0⊕V_b"
    C = Composite(6, Chebyshev.Chebyshev, {"left": {"D": 0}, "right": {"D": 0}})
    B = BCGeneric(Chebyshev.Chebyshev, bcs)
    assert (C + B).name == "C⊕B"
    assert DirectSum(C, B, name="W").name == "W"


@pytest.mark.parametrize(
    "space", (Legendre.Legendre, Chebyshev.Chebyshev, ChebyshevU.ChebyshevU)
)
def test_get_bc_basis(space):
    bcs = {"left": {"D": 0}, "right": {"N": 0}}
    L = space(6)
    B = get_bc_basis(BoundaryConditions(bcs), L)
    assert B.shape[0] == 2  # number of bcs


@pytest.mark.parametrize(
    "space", (Legendre.Legendre, Chebyshev.Chebyshev, ChebyshevU.ChebyshevU)
)
def test_get_homogeneous(space):
    bcs = {"left": {"D": 1}, "right": {"N": 1}}
    C = Composite(8, space, bcs)
    H = C.get_homogeneous()
    assert H.bcs.is_homogeneous()


@pytest.mark.parametrize(
    "space,alpha,side,row",
    [
        # T_1 satisfies u(-1) + u'(-1) = 0 by itself, T_2 does u(-1) + u'(-1)/4.
        (Chebyshev.Chebyshev, 1, "left", 0),
        (Chebyshev.Chebyshev, 0.25, "left", 1),
        (Chebyshev.Chebyshev, -1, "right", 0),
        (Legendre.Legendre, 1, "left", 0),
        (Legendre.Legendre, 1 / 3, "left", 1),
        (Legendre.Legendre, 2, "left", None),
    ],
)
def test_single_robin_condition(space, alpha, side, row):
    """Where one orthogonal function meets the condition alone, the two-term
    rule is singular in the row before it, which skips one function instead."""
    N = 12
    B = cast(Composite, FunctionSpace(N, space, bcs={side: {"R": (alpha, 0)}}))
    val, der = (
        (npcheb.chebval, npcheb.chebder)
        if space is Chebyshev.Chebyshev
        else (nplegendre.legval, nplegendre.legder)
    )
    S = np.asarray(B.S.todense())
    x = -1 if side == "left" else 1
    assert B.dim == N - 1 and np.linalg.matrix_rank(S) == N - 1
    bc = [val(x, r) + alpha * val(x, der(r)) for r in S]
    # The derivative term reaches about alpha N^2.
    assert np.abs(bc).max() < 10 * np.finfo(S.dtype).eps * N**2 * max(1, abs(alpha))
    assert sorted(B.stencil.overrides) == ([] if row is None else [row])


@pytest.mark.parametrize("key", ["R", "W"])
def test_robin_and_weighted_conditions_in_physical_units(key):
    """Alpha and value are given in the physical coordinate of the domain:
    u'' + u = f on [0, 1] with u + a u' = g, or u' + a u'' = g, on both sides."""
    x = R(1).x
    ue = x**5 - 2 * x**2 + 1
    domain = Domain(0, 1)
    order = {"R": 0, "W": 1}[key]

    def bc(a, z):
        trace = ue.diff(x, order) + a * ue.diff(x, order + 1)
        return {key: (a, trace.subs(x, z))}

    bcs = {"left": bc(-1, domain.lower), "right": bc(sp.Rational(1, 2), domain.upper)}
    D = FunctionSpace(12, Chebyshev.Chebyshev, bcs=bcs, domain=domain)
    v, u = TestFunction(D), TrialFunction(D)
    A, b = inner(v * (Div(Grad(u)) + u) - v * (Div(Grad(ue)) + ue), kind="system")
    xj = D.mesh()
    uj = D.evaluate(xj, A.solve(b))
    assert jnp.abs(uj - lambdify(x, ue)(xj)).max() < jnp.sqrt(ulp(1))


def _dense(V) -> np.ndarray:
    return np.asarray(V.S.todense())


@pytest.mark.parametrize("space", [Chebyshev.Chebyshev, Legendre.Legendre])
def test_scaling_is_applied_once(space):
    N = 10
    bcs = {"left": {"D": 0}, "right": {"D": 0}}
    U = cast(Composite, FunctionSpace(N, space, bcs=bcs))
    B = cast(Composite, FunctionSpace(N, space, bcs=bcs, scaling=n + 1))
    k = np.arange(U.dim)[:, None]
    assert np.allclose(_dense(B), _dense(U) / (k + 1))
    # A copy keeps the scaling, applied once.
    assert B.get_homogeneous() is B
    C = Composite(N, space, {"left": {"D": 1}, "right": {"D": 2}}, scaling=n + 1)
    H = C.get_homogeneous()
    assert H.scaling == n + 1 and np.allclose(_dense(H), _dense(B))
    # A test space does not inherit it: unscaled unless asked, then scaled once.
    assert U.get_testspace("G") is U
    V = B.get_testspace("G")
    assert V is not B and V.scaling == 1 and np.allclose(_dense(V), _dense(U))
    assert np.allclose(_dense(B.get_testspace("G", name="v")), _dense(U))
    W = B.get_testspace("G", scaling=n + 2)
    assert np.allclose(_dense(W), _dense(U) / (k + 2))
    # The precomputed matrices, Legendre's from scaled derivative stencils, too.
    x = B.system.x
    u, v = TrialFunction(B), TestFunction(W)
    for form in (u.diff(x, 2) * v, u.diff(x, 1) * v, u * v):
        A = np.asarray(inner(form, sparse=True, kind="bilinear").todense())
        ref = inner(form, use_precomputed_matrices=False, kind="bilinear")
        ref = np.asarray(ref.todense())
        assert np.abs(A - ref).max() < 1e3 * np.finfo(A.dtype).eps * np.abs(ref).max()


def test_stencil_matrix_with_overrides_matches_dense():
    """An overridden row goes onto the diagonals its own entries fall on.

    The rule is left out of that row, where it may not even be finite, and the
    stored offsets are those of the matrix the two together make, so building
    it through diagonal storage gives exactly what a dense array would.
    """
    rows, cols = 6, 9
    override = np.zeros(cols)
    override[[3, 4, 7]] = [2.0, -1.5, 0.25]
    st = Stencil({0: sp.Integer(1), 2: -(n + 1) / (n - 2)}, {2: override})
    S = st.matrix((rows, cols))
    ref = np.zeros((rows, cols))
    for k in (0, 1, 3, 4, 5):  # row 2 is the override; the rule is singular there
        ref[k, k] = 1.0
        if k + 2 < cols:
            ref[k, k + 2] = -(k + 1) / (k - 2)
    ref[2] = override
    assert np.allclose(np.asarray(S.todense()), ref)
    assert S.offsets == DiaMatrix.from_dense(jnp.asarray(ref), tol=0).offsets
