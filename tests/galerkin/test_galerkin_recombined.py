"""`get_testspace("GR")`: Petrov-Galerkin test functions cropped to the trial space.

The cropped space spans the trial space, so it is the Galerkin method, while its
operator matrices keep the Petrov-Galerkin band.
"""

from __future__ import annotations

import tracemalloc
from fractions import Fraction
from typing import cast

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.polynomial import chebyshev as npcheb, legendre as nplegendre

import jaxfun.typing as jt
from jaxfun.galerkin import (
    FunctionSpace,
    TensorProduct,
    TestFunction,
    TrialFunction,
    inner,
)
from jaxfun.galerkin.Chebyshev import Chebyshev, Heinrichs
from jaxfun.galerkin.composite import Composite, GalerkinRecombined, PGComposite
from jaxfun.galerkin.Fourier import Fourier
from jaxfun.galerkin.Legendre import Legendre
from jaxfun.la.tpmatrix import TPMatrices, TPMatricesWavenumberSolver

DIRICHLET = {"left": {"D": 0}, "right": {"D": 0}}
BIHARMONIC = {"left": {"D": 0, "N": 0}, "right": {"D": 0, "N": 0}}
THREE = {"left": {"D": 0, "N": 0}, "right": {"D": 0}}
CASES = [
    (DIRICHLET, {0: [-2, 0, 2, 4], 1: [-1, 1, 3], 2: [0, 2]}),
    (BIHARMONIC, {0: [-4, -2, 0, 2, 4, 6, 8], 2: [-2, 0, 2, 4, 6], 4: [0, 2, 4]}),
]


def _tol() -> float:
    return 1e3 * float(jnp.finfo(jnp.result_type(float)).eps)


def _exact(test_rows, trial_rows, j: int, family, q: int = 0) -> np.ndarray:
    """Return (x^q trial^{(j)}, test)_w exactly for the given (float) stencil rows.

    Quadrature would not do as a reference: it loses about N^(2j-1) to
    cancellation, already ~1e-12 at N = 24 for j = 4.
    """
    if family is Chebyshev:
        der, mulx = npcheb.chebder, npcheb.chebmulx
    else:
        der, mulx = nplegendre.legder, nplegendre.legmulx
    N = test_rows.shape[1]
    if family is Chebyshev:  # (T_n, T_n)_w / pi
        norms = [Fraction(1)] + [Fraction(1, 2)] * (N - 1)
        factor = np.pi
    else:
        norms = [Fraction(2, 2 * k + 1) for k in range(N)]
        factor = 1.0
    test = [[Fraction(float(v)) for v in r] for r in test_rows]
    trial = []
    for r in trial_rows:
        c = np.array([Fraction(float(v)) for v in r], dtype=object)
        for _ in range(j):
            c = der(c)
        for _ in range(q):
            c = mulx(c)
        c = list(c[:N])  # modes from N up are orthogonal to every test function
        trial.append(c + [Fraction(0)] * (N - len(c)))
    out = np.zeros((len(test), len(trial)))
    for k, v in enumerate(test):
        for l, u in enumerate(trial):
            terms = (a * b * w for a, b, w in zip(v, u, norms, strict=True) if a and b)
            out[k, l] = factor * float(sum(terms, Fraction(0)))
    return out


def _offsets(A) -> list[int]:
    X = np.asarray(A.todense())
    # Row by row: the PG rows are scaled ~k^-q against the replaced trial rows.
    m = np.abs(X).max(axis=1, keepdims=True)
    X = X / np.where(m > 0, m, 1)
    nz = np.argwhere(np.abs(X) > 1e-6)
    return sorted(set((nz[:, 1] - nz[:, 0]).tolist()))


def test_coerce():
    kind = jt.TestSpaceKind
    assert kind.coerce("GR") is kind.GALERKIN_RECOMBINED
    assert kind.coerce("Galerkin-recombined") is kind.GR


@pytest.mark.parametrize("q", [0, 1, 2])
@pytest.mark.parametrize("family", [Chebyshev, Legendre])
@pytest.mark.parametrize("bcs,bands", CASES)
def test_spans_trial_space_with_pg_band(family, bcs, bands, q):
    N = 24
    B = FunctionSpace(N, family, bcs=bcs)
    G = B.get_testspace("GR")
    assert isinstance(G, GalerkinRecombined)
    assert G.dim == B.dim and G.N == B.N
    St, Sg = np.asarray(B.S.todense()), np.asarray(G.S.todense())
    assert np.abs(Sg - (Sg @ np.linalg.pinv(St)) @ St).max() < _tol()
    rows = Sg / np.abs(Sg).max(axis=1, keepdims=True)  # PG rows are scaled ~k^-q
    assert np.linalg.matrix_rank(rows.astype(float)) == B.dim
    x = B.system.x
    u, v = TrialFunction(B), TestFunction(G)
    # The rows that stay PG must be PG's own (exact, recurrence-built) rows; the
    # replaced ones are checked against exact rational arithmetic.
    pg = B.get_testspace("PG")
    # The replaced rows are those whose full PG functions reach beyond mode N.
    full = np.asarray(pg.stencil.matrix((B.dim, N + pg.order)).todense())
    replaced = np.any(full[:, N:] != 0, axis=1)
    assert 0 < replaced.sum() < B.dim and replaced[-1]
    for j, offsets in bands.items():
        form = x**q * (u.diff(x, j) if j else u)
        A = np.asarray(inner(form * v, sparse=True, kind="bilinear").todense())
        ref = np.array(
            inner(form * TestFunction(pg), sparse=True, kind="bilinear").todense()
        )
        ref[replaced] = _exact(Sg[replaced], St, j, family, q)
        err = np.abs(A - ref).max(axis=1)
        assert np.all(err <= _tol() * np.abs(ref).max(axis=1)), (j, err.max())
        # x^q widens the band by q on either side.
        band = list(range(offsets[0] - q, offsets[-1] + q + 1, 2))
        assert _offsets(inner(form * v, sparse=True, kind="bilinear")) == band


@pytest.mark.parametrize("family", [Chebyshev, Legendre])
@pytest.mark.parametrize("bcs,order", [(DIRICHLET, 2), (THREE, 3), (BIHARMONIC, 4)])
def test_low_resolution(family, bcs, order):
    # For N < 2 * order the conditions that define the PG functions leave no
    # rows, but there is still one test function per trial function.
    N = 2 * order - 1
    B = FunctionSpace(N, family, bcs=bcs)
    assert B.get_testspace("PG").S.shape == (N - order, N)
    St = np.asarray(B.S.todense())
    Sg = np.asarray(B.get_testspace("GR").S.todense())
    assert Sg.shape == St.shape
    err = np.abs(Sg - (Sg @ np.linalg.pinv(St)) @ St).max()
    assert err < _tol() * np.abs(Sg).max()


@pytest.mark.parametrize("family", [Chebyshev, Legendre])
@pytest.mark.parametrize(
    "bcs,order",
    [
        (DIRICHLET, 2),
        (BIHARMONIC, 4),
        # The PG functions vanish with their first order - 1 derivatives at both
        # ends, so they lie in trial spaces with other conditions on those too.
        ({"left": {"N": 0}, "right": {"N": 0}}, 2),
        ({"left": {"D": 0}, "right": {"N": 0}}, 2),
        ({"left": {"R": (1, 0)}, "right": {"R": (1, 0)}}, 2),
        ({"left": {"D": 0, "N2": 0}, "right": {"D": 0, "N2": 0}}, 4),
        (THREE, 3),
        ({"left": {"D": 0}, "right": {"D": 0, "N2": 0}}, 3),
    ],
)
def test_solution_is_the_galerkin_solution(family, bcs, order):
    N = 30
    B = FunctionSpace(N, family, bcs=bcs)
    G = B.get_testspace("GR")
    St, Sg = np.asarray(B.S.todense()), np.asarray(G.S.todense())
    assert np.abs(Sg - (Sg @ np.linalg.pinv(St)) @ St).max() < _tol()
    x = B.system.x
    u = TrialFunction(B)
    ue = (1 - x**2) ** 2 * (x**3 + x + 1)

    def L(w):
        return {
            2: w.diff(x, 2) - 5 * w,
            3: w.diff(x, 3) + 5 * w,
            4: w.diff(x, 4) - 3 * w.diff(x, 2) + 5 * w,
        }[order]

    f = L(ue)
    sols, conds = [], []
    for V in (B, G):
        v = TestFunction(V)
        A = np.asarray(inner(L(u) * v, kind="bilinear").todense())
        sols.append(np.linalg.solve(A, np.asarray(inner(f * v))))
        conds.append(np.linalg.cond(A.astype(float)))
    # Both are the Galerkin solution; they differ only by each solve's round-off.
    tol = _tol() * max(conds)
    assert np.abs(sols[0] - sols[1]).max() < tol * np.abs(sols[0]).max()


@pytest.mark.parametrize("family", [Chebyshev, Legendre])
def test_single_neumann_condition_is_refused(family):
    """Order-1 PG functions vanish only themselves, so they miss u'(-1) = 0."""
    B = FunctionSpace(12, family, bcs={"left": {"N": 0}})
    with pytest.raises(ValueError, match="not Galerkin"):
        B.get_testspace("GR")


def test_lower_triangular_trial_stencil_is_refused():
    with pytest.raises(ValueError, match="upper triangular"):
        Heinrichs(12).get_testspace("GR")


def test_stencil_is_pg_rule_with_trial_rows():
    B = cast(Composite, FunctionSpace(12, Chebyshev, bcs=BIHARMONIC))
    G = B.get_testspace("GR")
    pg = B.get_testspace("PG")
    # PG's rule, with the last rows, which leave the trial space, overridden.
    assert G.stencil.rule == pg.stencil.rule
    assert sorted(G.stencil.overrides) == list(range(B.dim - 4, B.dim))
    assert G.dim == B.dim
    # A copy built from the stencil alone is the same basis.
    H = G.get_homogeneous()
    assert np.array_equal(np.asarray(H.S.todense()), np.asarray(G.S.todense()))
    for V in (B, G):
        for i in (0, 3, V.dim - 1):
            assert np.isclose(
                V.eval_basis_function(0.3, i), V.eval_basis_functions(0.3)[i]
            )


def test_stage_operator_takes_the_banded_wavenumber_solver():
    B = FunctionSpace(20, Chebyshev, bcs=BIHARMONIC)
    F0, F1 = FunctionSpace(6, Fourier), FunctionSpace(6, Fourier)
    VB = TensorProduct(F0, F1, B)
    PB = TensorProduct(F0, F1, B.get_testspace("GR"))
    x, y, z = VB.system.base_scalars()
    u, v = TrialFunction(VB), TestFunction(PB)
    lap = u.diff(x, 2) + u.diff(y, 2) + u.diff(z, 2)
    A = inner((lap - 0.01 * lap.diff(x, 2) - 0.01 * lap.diff(z, 2)) * v, sparse=True)
    assert isinstance(A, TPMatrices)
    assert isinstance(A.lu_factor(), TPMatricesWavenumberSolver)
    dense = np.asarray(A.todense())
    ref = np.linalg.solve(dense, np.ones(dense.shape[0])).reshape(VB.num_dofs)
    got = np.asarray(A.solve(jnp.ones(VB.num_dofs)))
    assert np.abs(got - ref).max() < 10 * _tol() * np.abs(ref).max()


@pytest.mark.parametrize("family", [Chebyshev, Legendre])
def test_inhomogeneous_dirichlet_matches_galerkin(family):
    """The boundary lifting, a trial space narrower than the test space, too."""
    N = 20
    D = FunctionSpace(N, family, bcs={"left": {"D": 1}, "right": {"D": -2}})
    x = D.system.x
    u = TrialFunction(D)
    ue = (x**5 - x**2 + 3 * x) * (1 + x / 4) / 2 - x / 2 - 1
    f = ue.diff(x, 2) - 4 * ue
    sols = []
    for V in (D, D.get_testspace("GR")):
        v = TestFunction(V)
        A, b = inner((u.diff(x, 2) - 4 * u) * v - f * v, kind="system")
        sols.append(np.linalg.solve(np.asarray(A.todense()), np.asarray(b)))
    cond = np.linalg.cond(np.asarray(A.todense()).astype(float))
    assert np.abs(sols[0] - sols[1]).max() < _tol() * cond * np.abs(sols[0]).max()


@pytest.mark.parametrize("family", [Chebyshev, Legendre])
def test_orthogonal_trial_space_is_its_own_testspace(family):
    """Order 0, the default without boundary conditions, is the space itself."""
    X = family(8)
    for kind in ("G", "PG", "GR", "tau"):
        assert X.get_testspace(kind) is X


@pytest.mark.parametrize("q", [0, 1])
@pytest.mark.parametrize("family", [Chebyshev, Legendre])
def test_orthogonal_trial_space(family, q):
    """GR of order 1 for an orthogonal trial space: PG functions, one per mode.

    Truncated to N modes, the last two are trial functions already, so PG and
    GR coincide and span the trial space.
    """
    N = 12
    X = family(N)
    G = X.get_testspace("GR", order=1)
    assert isinstance(G, GalerkinRecombined) and G.dim == N
    Sg = np.asarray(G.S.todense())
    assert np.array_equal(Sg, np.asarray(X.get_testspace("PG", order=1).S.todense()))
    assert not np.tril(Sg, -1).any() and np.all(np.diag(Sg) != 0)
    assert np.count_nonzero(Sg[-2:]) == 2
    x = X.system.x
    v = TestFunction(G)
    dirichlet = cast(Composite, FunctionSpace(N, family, bcs=DIRICHLET))
    for trial, bands in (
        (X, {0: [0, 2], 1: [1]}),
        (dirichlet, {0: [-2, 0, 2], 1: [-1, 1]}),
    ):
        u = TrialFunction(trial)
        for j, offsets in bands.items():
            form = x**q * (u.diff(x, j) if j else u)
            A = inner(form * v, sparse=True, kind="bilinear")
            ref = _exact(Sg, np.asarray(trial.S.todense()), j, family, q)
            scale = np.abs(ref).max(axis=1)
            scale[scale == 0] = np.abs(ref).max()
            err = np.abs(np.asarray(A.todense()) - ref).max(axis=1)
            assert np.all(err <= _tol() * scale), (type(trial).__name__, j)
            band = list(range(offsets[0] - q, offsets[-1] + q + 1, 2))
            assert _offsets(A) == band


@pytest.mark.parametrize("family", [Chebyshev, Legendre])
def test_order_two_swaps_four_modes_of_an_orthogonal_space(family):
    """GR(k) on b = 0 conditions swaps the last 2k - b = 4 functions for Q_k."""
    N = 12
    X = family(N)
    G = cast(GalerkinRecombined, X.get_testspace("GR", order=2))
    assert list(G._replaced) == list(range(N - 4, N))
    Sg = np.asarray(G.S.todense())
    assert np.count_nonzero(Sg[N - 4 :]) == 4 and np.all(np.diag(Sg) != 0)
    # Banded for second derivatives of the trial functions
    u, v = TrialFunction(X), TestFunction(G)
    A = inner(u.diff(X.system.x, 2) * v, sparse=True, kind="bilinear")
    ref = _exact(Sg, np.eye(N), 2, family)
    assert np.abs(np.asarray(A.todense()) - ref).max() <= _tol() * np.abs(ref).max()
    assert max(_offsets(A)) <= 2


@pytest.mark.parametrize("family", [Chebyshev, Legendre])
def test_order_one_on_dirichlet_swaps_nothing(family):
    """GR(1) on b = 2 conditions has no PG function past the trial degree."""
    B = cast(Composite, FunctionSpace(12, family, bcs=DIRICHLET))
    G = cast(GalerkinRecombined, B.get_testspace("GR", order=1))
    pg = B.get_testspace("PG", order=1)
    assert len(G._replaced) == 0 and G.dim == B.dim
    assert np.array_equal(np.asarray(G.S.todense()), np.asarray(pg.S.todense()))
    u, v = TrialFunction(B), TestFunction(G)
    A = inner(u.diff(B.system.x) * v, sparse=True, kind="bilinear")
    assert _offsets(A) == [-1, 1]


def test_order_one_on_clamped_space_is_refused():
    """Order-1 PG functions do not satisfy the conditions on u'."""
    B = FunctionSpace(12, Chebyshev, bcs=BIHARMONIC)
    with pytest.raises(ValueError, match="not Galerkin"):
        B.get_testspace("GR", order=1)


@pytest.mark.parametrize("kind", ["PG", "GR", "tau"])
def test_no_test_space_of_an_orthogonal_test_space(kind):
    V = Chebyshev(8).get_testspace(kind, order=1)
    with pytest.raises(TypeError, match="is a test space"):
        V.get_testspace("G", name="W")


@pytest.mark.parametrize("family", [Chebyshev, Legendre])
@pytest.mark.parametrize("bcs", [{"left": {"D": 0}}, DIRICHLET, THREE, BIHARMONIC])
def test_pg_truncates_its_last_order_rows(family, bcs):
    """Order >= 1 truncates the last `order` test functions, as documented."""
    trial = cast(Composite, FunctionSpace(12, family, bcs=bcs))
    pg = cast(PGComposite, trial.get_testspace("PG"))
    order = pg.order
    assert list(pg._truncated) == list(range(pg.dim - order, pg.dim))


def test_recombining_costs_memory_linear_in_N():
    """No step builds a dense stencil, so the memory grows with N, not N**2.

    Quadratic memory is what put the large N of a singularly perturbed problem
    out of reach: at N = 5000 a single dense (N, N) stencil is 200 MB, and the
    recombination touched several of them.
    """
    small, large = 250, 1000
    FunctionSpace(64, Chebyshev, bcs=DIRICHLET).get_testspace("GR")  # warm up JAX
    peaks = []
    for N in (small, large):
        B = FunctionSpace(N, Chebyshev, bcs=DIRICHLET)
        tracemalloc.start()
        B.get_testspace("GR")
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    # A dense step would grow by (large / small)**2 = 16, this one by under 2.
    assert peaks[1] < 6 * peaks[0]
    # And one dense (large, large) array of doubles alone is twice this.
    assert peaks[1] < large**2 * 8 / 2
