"""Tests for DiaMatrix and diags in sparsemat.py."""

from __future__ import annotations

from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse

from jaxfun.la import BaseMatrix, ZeroMatrix
from jaxfun.la.diamatrix import (
    DenseIndexingWarning,
    DiagonalMatrix,
    DiaMatrix,
    LUFactors,
    diags,
)
from jaxfun.la.matrix import Matrix
from jaxfun.la.pinned import PinnedDiaMatrix, PinnedSystem
from jaxfun.utils.common import ulp


def _tridiag(n: int) -> tuple[Matrix, DiaMatrix]:
    """Return a symmetric tridiagonal nxn matrix as (Matrix, DiaMatrix)."""
    dense = (
        np.diag(2 * np.ones(n))
        + np.diag(-np.ones(n - 1), 1)
        + np.diag(-np.ones(n - 1), -1)
    )
    a = Matrix(jnp.array(dense))
    A = DiaMatrix.from_dense(a.data, offsets=(-1, 0, 1))
    return a, A


def _pentadiag(n: int) -> tuple[Matrix, DiaMatrix]:
    """Return a symmetric pentadiagonal nxn matrix as (Matrix, DiaMatrix)."""
    dense = (
        np.diag(2 * np.ones(n))
        + np.diag(-np.ones(n - 1), 1)
        + np.diag(-np.ones(n - 1), -1)
        + np.diag(-0.5 * np.ones(n - 2), 2)
        + np.diag(-0.5 * np.ones(n - 2), -2)
    )
    a = Matrix(jnp.array(dense))
    A = DiaMatrix.from_dense(a.data, offsets=(-2, -1, 0, 1, 2))
    return a, A


def _tridiagO(n: int) -> tuple[Matrix, DiaMatrix]:
    """Return a symmetric tridiagonal nxn matrix as (Matrix, DiaMatrix)."""
    dense = (
        np.diag(2 * np.ones(n))
        + np.diag(-np.ones(n - 2), 2)
        + np.diag(-np.ones(n - 2), -2)
    )
    a = Matrix(jnp.array(dense))
    A = DiaMatrix.from_dense(a.data, offsets=(-2, 0, 2))
    return a, A


def _pentadiagO(n: int) -> tuple[Matrix, DiaMatrix]:
    """Return a symmetric pentadiagonal nxn matrix as (Matrix, DiaMatrix)."""
    dense = (
        np.diag(2 * np.ones(n))
        + np.diag(-np.ones(n - 2), 2)
        + np.diag(-np.ones(n - 2), -2)
        + np.diag(-0.5 * np.ones(n - 4), 4)
        + np.diag(-0.5 * np.ones(n - 4), -4)
    )
    a = Matrix(jnp.array(dense))
    A = DiaMatrix.from_dense(a.data, offsets=(-4, -2, 0, 2, 4))
    return a, A


def _circdiag(n: int) -> tuple[Matrix, DiaMatrix]:
    """Return a symmetric tridiagonal nxn matrix as (Matrix, DiaMatrix)."""
    dense = (
        np.diag(2 * np.ones(n))
        + np.diag(-np.ones(n - 1), 1)
        + np.diag(-np.ones(n - 1), -1)
        + np.diag(-np.ones(1), n - 1)  # wrap-around super-diagonal
        + np.diag(np.ones(1), -(n - 1))  # wrap-around sub-diagonal
    )
    a = Matrix(jnp.array(dense))
    A = DiaMatrix.from_dense(a.data, offsets=(-n + 1, -1, 0, 1, n - 1))
    return a, A


trimatrices = (_tridiag, _tridiagO)
allmatrices = (_tridiag, _pentadiag, _tridiagO, _pentadiagO, _circdiag)


class TestConstruction:
    @pytest.mark.parametrize("mat", trimatrices)
    def test_from_dense_shape(self, mat):
        a, A = mat(6)
        assert A.shape == (6, 6)
        assert A.data.shape == (3, 6)  # 3 diagonals, padded to n_cols=6

    @pytest.mark.parametrize("mat", allmatrices)
    def test_from_dense_default_offsets(self, mat):
        """from_dense with no offsets should detect all non-zero diagonals."""
        a, A = mat(8)
        A2 = DiaMatrix.from_dense(a.data)
        assert jnp.allclose(A2.todense(), a.todense())

    def test_from_dense_nonsquare(self):
        a = jnp.zeros((3, 5))
        a = a.at[0, 0].set(1.0)
        a = a.at[1, 2].set(2.0)
        A = DiaMatrix.from_dense(a, offsets=(0, 2))
        assert A.shape == (3, 5)
        assert A.data.shape == (2, 5)

    def test_diags_square_inferred(self):
        """diags with no shape should infer a square matrix."""
        A = diags([jnp.ones(4), -2 * jnp.ones(5), jnp.ones(4)], offsets=(-1, 0, 1))
        assert A.shape == (5, 5)

    def test_diags_nonsquare_explicit(self):
        A = diags(
            [jnp.ones(3), -2 * jnp.ones(4), jnp.ones(4)],
            offsets=(-1, 0, 1),
            shape=(4, 6),
        )
        assert A.shape == (4, 6)
        assert A.data.shape == (3, 6)

    def test_diags_single_diagonal(self):
        A = diags([jnp.array([3.0, 3.0, 3.0])], offsets=(0,))
        assert A.shape == (3, 3)
        assert isinstance(A, DiagonalMatrix)
        assert isinstance(A, DiaMatrix)
        assert jnp.allclose(A.diagonal(), jnp.array([3.0, 3.0, 3.0]))

    def test_from_dense_single_diagonal(self):
        A = DiaMatrix.from_dense(jnp.diag(jnp.array([1.0, 2.0, 3.0])))

        assert isinstance(A, DiagonalMatrix)
        assert isinstance(A, DiaMatrix)
        assert jnp.allclose(A.diagonal(), jnp.array([1.0, 2.0, 3.0]))

    def test_diagonalmatrix_applies_coefficient_shaped_state(self):
        A = DiagonalMatrix(jnp.array([1.0, 2.0, 3.0, 4.0]))
        u = jnp.ones((2, 2))

        assert jnp.allclose(A @ u, jnp.array([[1.0, 2.0], [3.0, 4.0]]))
        assert jnp.allclose(A.solve(A @ u), u)
        assert not hasattr(A, "_lu_cache")

    def test_diagonalmatrix_arithmetic_preserves_diagonal_subclass(self):
        A = DiagonalMatrix(jnp.array([1.0, 2.0, 3.0]))
        B = DiagonalMatrix(jnp.array([4.0, 5.0, 6.0]))

        C = 2.0 * A - B

        assert isinstance(C, DiagonalMatrix)
        assert jnp.allclose(C.diagonal(), jnp.array([-2.0, -1.0, 0.0]))

    def test_diagonalmatrix_scaled_inside_jit(self):
        A = DiagonalMatrix(jnp.array([1.0, 2.0, 4.0]))
        x = jnp.array([2.0, 3.0, 5.0])

        @jax.jit
        def apply_scaled(alpha, rhs):
            return (alpha * A) @ rhs

        assert jnp.allclose(apply_scaled(0.5, x), jnp.array([1.0, 3.0, 10.0]))

    def test_diagonalmatrix_astype_preserves_diagonal_subclass(self):
        A = DiagonalMatrix(jnp.array([1.0, 2.0, 3.0]))
        B = A.astype(jnp.complex64)

        assert isinstance(B, DiagonalMatrix)
        assert B.dtype == jnp.complex64
        assert jnp.allclose(B.diagonal(), A.diagonal())

    def test_diamatrix_diagonal_or_none_only_for_main_diagonal(self):
        A = diags([jnp.array([1.0, 2.0, 3.0])], offsets=(0,))
        assert isinstance(A, DiagonalMatrix)
        assert A.is_diagonal
        diagonal = A.diagonal_or_none()
        assert diagonal is not None
        assert jnp.allclose(diagonal, jnp.array([1.0, 2.0, 3.0]))

        shifted = diags([jnp.array([1.0, 2.0])], offsets=(1,), shape=(3, 3))
        assert not shifted.is_diagonal
        assert shifted.diagonal_or_none() is None

        _, tridiag = _tridiag(4)
        assert not tridiag.is_diagonal
        assert tridiag.diagonal_or_none() is None

    def test_matrix_diagonal_or_none_checks_offdiagonal_entries(self):
        diagonal = Matrix(jnp.diag(jnp.array([1.0, 2.0, 3.0])))
        assert diagonal.is_diagonal
        diagonal_values = diagonal.diagonal_or_none()
        assert diagonal_values is not None
        assert jnp.allclose(diagonal_values, jnp.array([1.0, 2.0, 3.0]))

        dense = Matrix(jnp.array([[1.0, 0.5], [0.0, 2.0]]))
        assert not dense.is_diagonal
        assert dense.diagonal_or_none() is None

    def test_diags_scalar_broadcast(self):
        """A length-1 diagonal should be broadcast to the full diagonal length."""
        n = 5
        A = diags(
            [jnp.array([-1.0]), jnp.array([2.0]), jnp.array([-1.0])],
            offsets=(-1, 0, 1),
            shape=(n, n),
        )
        assert A.shape == (n, n)
        assert jnp.allclose(A.diagonal(0), 2.0 * jnp.ones(n))
        assert jnp.allclose(A.diagonal(1), -1.0 * jnp.ones(n - 1))
        assert jnp.allclose(A.diagonal(-1), -1.0 * jnp.ones(n - 1))
        # dense round-trip via todense
        import numpy as np

        dense = np.array(A.todense())
        expected = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
        assert jnp.allclose(jnp.array(dense), jnp.array(expected))

    def test_diags_vs_scipy(self):
        """diags should match scipy.sparse.diags for square matrices."""
        d_sub = np.ones(4)
        d_main = -2 * np.ones(5)
        d_sup = np.ones(4)
        A = diags(
            [jnp.array(d_sub), jnp.array(d_main), jnp.array(d_sup)], offsets=(-1, 0, 1)
        )
        A_scipy = scipy.sparse.diags(
            [d_sub, d_main, d_sup], offsets=(-1, 0, 1)
        ).toarray()
        assert jnp.allclose(A.todense(), jnp.array(A_scipy))

    def test_init_stores_int32_offsets(self):
        _, A = _tridiag(3)
        assert len(A.offsets) == 3


class TestToDense:
    @pytest.mark.parametrize("mat", allmatrices)
    def test_round_trip_square(self, mat):
        a, A = mat(6)
        assert jnp.allclose(A.todense(), a.todense())

    def test_round_trip_nonsquare(self):
        # Build a known sparse 4×7 matrix by hand via diags.
        A = diags(
            [
                jnp.array([1.0, 2.0, 3.0]),
                jnp.array([4.0, 5.0, 6.0, 7.0]),
                jnp.array([8.0, 9.0, 10.0, 11.0]),
            ],
            offsets=(-1, 0, 1),
            shape=(4, 7),
        )
        assert jnp.allclose(A.todense(), A.todense())  # idempotent
        A2 = DiaMatrix.from_dense(A.todense(), offsets=(-1, 0, 1))
        assert jnp.allclose(A2.todense(), A.todense())

    def test_zero_matrix(self):
        A = DiaMatrix.from_dense(jnp.zeros((3, 4)), offsets=(0,))
        assert jnp.allclose(A.todense(), jnp.zeros((3, 4)))


class TestMatvec:
    def test_matvec_identity(self):
        A = DiaMatrix.from_dense(jnp.eye(4), offsets=(0,))
        x = jnp.arange(4, dtype=float)
        assert jnp.allclose(A.matvec(x), x)

    def test_matvec_tridiag(self):
        a, A = _tridiag(4)
        x = jnp.array([1.0, 2.0, 3.0, 4.0])
        assert jnp.allclose(A.matvec(x), a @ x)

    def test_matvec_nonsquare(self):
        A = diags(
            [jnp.ones(3), -2 * jnp.ones(4), jnp.ones(4)],
            offsets=(-1, 0, 1),
            shape=(4, 6),
        )
        x = jnp.ones(6)
        expected = A.todense() @ x
        assert jnp.allclose(A.matvec(x), expected)

    def test_matmat_nonsquare(self):
        A = diags(
            [jnp.ones(3), -2 * jnp.ones(4), jnp.ones(4)],
            offsets=(-1, 0, 1),
            shape=(4, 6),
        )
        AT = A.T
        expected = A.todense() @ AT.todense()
        H = A @ AT
        assert jnp.allclose(H.todense(), expected)

    @pytest.mark.parametrize("mat", allmatrices)
    def test_matmat_shape(self, mat):
        _, A = mat(8)
        X = jnp.ones((8, 3))
        Y = A @ X
        assert Y.shape == (8, 3)

    @pytest.mark.parametrize("mat", allmatrices)
    def test_matmat_vs_dense(self, mat):
        a, A = mat(6)
        X = jax.random.normal(jax.random.PRNGKey(1), shape=(6, 3))
        assert jnp.allclose(A @ X, a @ X, atol=1e-6)

    @pytest.mark.parametrize("mat", allmatrices)
    def test_matmul_vector(self, mat):
        a, A = mat(6)
        x = jnp.arange(6, dtype=float)
        assert jnp.allclose(A @ x, a @ x)

    @pytest.mark.parametrize("mat", allmatrices)
    def test_matmul_matrix(self, mat):
        a, A = mat(6)
        X = jnp.eye(6)
        assert jnp.allclose(A @ X, a.todense(), atol=1e-6)

    @pytest.mark.parametrize("mat", allmatrices)
    def test_matmul_Matrix(self, mat):
        """DiaMatrix @ DiaMatrix and Matrix @ Matrix should agree."""
        a, A = mat(6)
        result = A @ A
        expected = (a @ a).todense()
        assert jnp.allclose(result.todense(), expected, atol=1e-6)

    @pytest.mark.parametrize("mat", allmatrices)
    def test_rmatmul_vector(self, mat):
        a, A = mat(6)
        x = jnp.arange(6, dtype=float)
        assert jnp.allclose(x @ A, x @ a)

    @pytest.mark.parametrize("mat", allmatrices)
    def test_rmatmul_matrix(self, mat):
        a, A = mat(6)
        X = jnp.eye(6)
        assert jnp.allclose(X @ A, a.todense(), atol=1e-6)

    @pytest.mark.parametrize("mat", allmatrices)
    def test_rmatmul_2d_array_x_matrix(self, mat):
        """Array (2-D) @ Matrix → Matrix.__rmatmul__(Array) 2-D path."""
        a, A = mat(6)
        X = jax.random.normal(jax.random.PRNGKey(42), shape=(4, 6))
        expected = X @ a.data
        assert jnp.allclose(X @ a, expected, atol=1e-6)

    @pytest.mark.parametrize("mat", allmatrices)
    def test_matmul_dia_x_matrix(self, mat):
        """DiaMatrix @ Matrix → DiaMatrix.__matmul__(Matrix) path."""
        a, A = mat(6)
        B = Matrix(jax.random.normal(jax.random.PRNGKey(43), shape=(6, 4)))
        result = A @ B
        expected = A.todense() @ B.data
        assert isinstance(result, Matrix)
        assert jnp.allclose(result.data, expected, atol=1e-6)

    @pytest.mark.parametrize("mat", allmatrices)
    def test_matmul_matrix_x_dia(self, mat):
        """Matrix @ DiaMatrix → Matrix.__matmul__(DiaMatrix) path."""
        a, A = mat(6)
        B = Matrix(jax.random.normal(jax.random.PRNGKey(44), shape=(4, 6)))
        result = B @ A
        expected = B.data @ A.todense()
        assert isinstance(result, Matrix)
        assert jnp.allclose(result.data, expected, atol=1e-6)


class TestTranspose:
    @pytest.mark.parametrize("mat", allmatrices)
    def test_T_shape_square(self, mat):
        _, A = mat(6)
        assert A.T.shape == (6, 6)

    @pytest.mark.parametrize("mat", allmatrices)
    def test_T_dense_square(self, mat):
        a, A = mat(6)
        assert jnp.allclose(A.T.todense(), a.T.todense())

    def test_T_shape_nonsquare(self):
        A = diags(
            [jnp.ones(3), -2 * jnp.ones(4), jnp.ones(4)],
            offsets=(-1, 0, 1),
            shape=(4, 6),
        )
        AT = A.T
        assert AT.shape == (6, 4)

    def test_T_dense_nonsquare(self):
        A = diags(
            [jnp.ones(3), -2 * jnp.ones(4), jnp.ones(4)],
            offsets=(-1, 0, 1),
            shape=(4, 6),
        )
        assert jnp.allclose(A.T.todense(), A.todense().T)

    def test_T_offsets_negated(self):
        _, A = _tridiag(4)
        # A is symmetric so offsets of T should be negated [-1,0,1] -> [1,0,-1]
        assert set(A.T.offsets) == {1, 0, -1}

    @pytest.mark.parametrize("mat", allmatrices)
    def test_double_T_identity(self, mat):
        _, A = mat(6)
        assert jnp.allclose(A.T.T.todense(), A.todense())


class TestDiagonal:
    def test_main_diagonal(self):
        _, A = _tridiag(4)
        assert jnp.allclose(A.diagonal(0), jnp.array([2.0, 2.0, 2.0, 2.0]))

    def test_super_diagonal(self):
        _, A = _tridiag(4)
        assert jnp.allclose(A.diagonal(1), jnp.array([-1.0, -1.0, -1.0]))

    def test_sub_diagonal(self):
        _, A = _tridiag(4)
        assert jnp.allclose(A.diagonal(-1), jnp.array([-1.0, -1.0, -1.0]))

    def test_unstored_diagonal_zeros(self):
        _, A = _tridiag(4)
        # diagonal 2 is not stored; should return zeros of correct length
        d = A.diagonal(2)
        assert d.shape == (2,)
        assert jnp.allclose(d, jnp.zeros(2))

    def test_out_of_range_diagonal(self):
        _, A = _tridiag(3)
        d = A.diagonal(5)
        assert d.shape == (0,)

    def test_diagonal_nonsquare(self):
        A = diags(
            [jnp.ones(3), -2 * jnp.ones(4), jnp.ones(4)],
            offsets=(-1, 0, 1),
            shape=(4, 6),
        )
        np_dense = np.array(A.todense())
        assert jnp.allclose(A.diagonal(0), jnp.array(np.diag(np_dense, 0)))
        assert jnp.allclose(A.diagonal(1), jnp.array(np.diag(np_dense, 1)))
        assert jnp.allclose(A.diagonal(-1), jnp.array(np.diag(np_dense, -1)))


class TestScalarArithmetic:
    def test_scale(self):
        a, A = _tridiag(3)
        assert jnp.allclose((A.scale(3.0)).todense(), (a * 3.0).todense())

    def test_mul(self):
        a, A = _tridiag(3)
        assert jnp.allclose((A * 2.0).todense(), (a * 2.0).todense())

    def test_rmul(self):
        a, A = _tridiag(3)
        assert jnp.allclose((0.5 * A).todense(), (0.5 * a).todense())

    def test_neg(self):
        a, A = _tridiag(3)
        assert jnp.allclose((-A).todense(), (-a).todense())


def _indexing_matrix() -> tuple[jax.Array, DiaMatrix]:
    dense = jnp.arange(1, 21, dtype=float).reshape(4, 5)
    return dense, DiaMatrix.from_dense(dense)


def _assert_getitem_matches_dense(key) -> None:
    dense, A = _indexing_matrix()
    if _warns_for_dense_indexing(key):
        with pytest.warns(DenseIndexingWarning, match="materializes dense output"):
            actual = A[key]
    else:
        actual = A[key]
    expected = dense[key]
    assert actual.shape == expected.shape
    assert jnp.array_equal(actual, expected)


def _warns_for_dense_indexing(key) -> bool:
    if key is Ellipsis or key is None or key is True:
        return True

    if isinstance(key, jax.Array):
        return bool(key.dtype == jnp.bool_ and key.ndim == 0 and bool(key))

    return False


class TestGetItem:
    @pytest.mark.parametrize(
        "key",
        [
            pytest.param(1, id="row-int"),
            pytest.param(slice(1, None, 2), id="row-slice"),
            pytest.param(jnp.array([3, 1]), id="row-advanced"),
            pytest.param(Ellipsis, id="ellipsis"),
            pytest.param(None, id="newaxis"),
            pytest.param(True, id="bool-scalar-true"),
            pytest.param(False, id="bool-scalar-false"),
            pytest.param(jnp.array(True), id="jax-bool-scalar-true"),
            pytest.param(jnp.array(False), id="jax-bool-scalar-false"),
            pytest.param((Ellipsis, 2), id="ellipsis-column"),
            pytest.param((1, Ellipsis), id="row-ellipsis"),
            pytest.param((None, slice(None), 2), id="newaxis-column"),
        ],
    )
    def test_basic_indexing_forms_match_dense_array(self, key):
        _assert_getitem_matches_dense(key)

    @pytest.mark.parametrize(
        "key",
        [
            pytest.param(
                (jnp.array([0, 2, 3]), jnp.array([1, 2, 4])),
                id="paired-advanced-indices",
            ),
            pytest.param(
                (jnp.array([[0], [2]]), jnp.array([1, 3])),
                id="broadcast-advanced-indices",
            ),
            pytest.param(
                (jnp.array([True, False, True, False]), slice(None)),
                id="row-bool-mask",
            ),
            pytest.param(
                (slice(None), jnp.array([False, True, False, True, False])),
                id="column-bool-mask",
            ),
            pytest.param(
                (
                    jnp.array([True, False, True, False]),
                    jnp.array([False, True, False, False, True]),
                ),
                id="paired-bool-masks",
            ),
            pytest.param(
                jnp.array(
                    [
                        [True, False, False, False, False],
                        [False, False, False, False, False],
                        [False, False, True, False, False],
                        [False, False, False, False, True],
                    ]
                ),
                id="matrix-bool-mask",
            ),
        ],
    )
    def test_advanced_indexing_forms_match_dense_array(self, key):
        _assert_getitem_matches_dense(key)


@pytest.mark.parametrize("shape", [(5, 5), (4, 6), (6, 4)])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_matvec_and_rmatvec_match_dense(shape, axis) -> None:
    """``A x`` and ``x A`` along any axis, with every diagonal the shape has.

    The diagonals are placed with static slices, so no gather is traced.
    """
    n, m = shape
    offsets = tuple(range(-(n - 1), m))
    data = np.random.default_rng(1).standard_normal((len(offsets), m))
    A = DiaMatrix(jnp.asarray(data), offsets, shape)
    a = scipy.sparse.dia_matrix((data, offsets), shape=shape).toarray()
    for op, mat, size in ((A.matvec, a, m), (A.rmatvec, a.T, n)):
        x_shape = [3, 2, 2]
        x_shape[axis] = size
        key = jax.random.PRNGKey(axis)
        x = jax.random.normal(key, x_shape) + 1j * jax.random.normal(key, x_shape)
        expected = np.moveaxis(np.tensordot(mat, np.asarray(x), (1, axis)), 0, axis)
        assert jnp.allclose(op(x, axis), expected, atol=ulp(100))
        assert "gather" not in str(jax.make_jaxpr(op, static_argnums=1)(x, axis))


class TestMatvecAxis:
    """Test matvec / apply with the axis parameter on N-D arrays."""

    @pytest.mark.parametrize("mat", allmatrices)
    def test_axis0_2d_equals_matmat(self, mat):
        """matvec(X, axis=0) should equal the classic A @ X product."""
        a, A = mat(6)
        X = jax.random.normal(jax.random.PRNGKey(7), shape=(6, 5))
        expected = a @ X
        assert jnp.allclose(A.matvec(X, axis=0), expected, atol=ulp(100))
        assert jnp.allclose(a.matvec(X, axis=0), expected, atol=ulp(100))

    @pytest.mark.parametrize("mat", allmatrices)
    def test_axis1_2d(self, mat):
        """matvec(X, axis=1) contracts along columns: each row of X gets multiplied."""
        a, A = mat(6)
        X = jax.random.normal(jax.random.PRNGKey(8), shape=(5, 6))  # (batch, m)
        expected = (a @ X.T).T  # (n, batch) → (batch, n)
        assert jnp.allclose(A.matvec(X, axis=1), expected, atol=ulp(100))
        assert jnp.allclose(a.matvec(X, axis=1), expected, atol=ulp(100))

    def test_axis_1d_ignores_axis(self):
        """For 1-D input the axis argument is irrelevant."""
        a, A = _tridiag(4)
        x = jnp.arange(4, dtype=float)
        result = A.matvec(x, axis=0)
        assert jnp.allclose(result, a @ x)

    def test_axis0_3d(self):
        """matvec(T, axis=0): T shape (m, b1, b2) → (n, b1, b2)."""
        a, A = _tridiag(4)
        T = jax.random.normal(jax.random.PRNGKey(9), shape=(4, 3, 2))
        # Expected: contract axis 0 with A
        # result[i, j, k] = sum_l A[i, l] * T[l, j, k]
        expected = jnp.einsum("il,ljk->ijk", a.data, T)
        assert jnp.allclose(A.matvec(T, axis=0), expected, atol=ulp(100))
        assert jnp.allclose(a.matvec(T, axis=0), expected, atol=ulp(100))

    def test_axis1_3d(self):
        """matvec(T, axis=1): T shape (b0, m, b2) → (b0, n, b2)."""
        a, A = _tridiag(4)
        T = jax.random.normal(jax.random.PRNGKey(10), shape=(3, 4, 2))
        expected = jnp.einsum("il,jlk->jik", a.data, T)
        assert jnp.allclose(A.matvec(T, axis=1), expected, atol=ulp(100))
        assert jnp.allclose(a.matvec(T, axis=1), expected, atol=ulp(100))

    def test_axis2_3d(self):
        """matvec(T, axis=2): T shape (b0, b1, m) → (b0, b1, n)."""
        a, A = _tridiag(4)
        T = jax.random.normal(jax.random.PRNGKey(11), shape=(3, 2, 4))
        expected = jnp.einsum("il,jkl->jki", a.data, T)
        assert jnp.allclose(A.matvec(T, axis=2), expected, atol=ulp(100))
        assert jnp.allclose(a.matvec(T, axis=2), expected, atol=ulp(100))

    def test_negative_axis(self):
        """Negative axis should work like numpy convention."""
        a, A = _tridiag(4)
        T = jax.random.normal(jax.random.PRNGKey(12), shape=(3, 2, 4))
        assert jnp.allclose(A.matvec(T, axis=-1), A.matvec(T, axis=2), atol=1e-6)

    def test_output_shape_axis0(self):
        a, A = _tridiag(4)  # 4×4 square → n == m == 4
        T = jnp.ones((4, 5, 6))
        assert A.matvec(T, axis=0).shape == (4, 5, 6)

    def test_output_shape_nonsquare(self):
        """Non-square matrix changes the axis size from m to n."""
        A = diags(
            [jnp.ones(3), -2 * jnp.ones(4), jnp.ones(4)],
            offsets=(-1, 0, 1),
            shape=(4, 6),
        )
        T = jnp.ones((6, 5))  # axis 0 has size m=6
        Y = A.matvec(T, axis=0)
        assert Y.shape == (4, 5)  # axis 0 now has size n=4


class TestAddSub:
    def test_add(self):
        a, A = _tridiag(4)
        result = A + A
        expected = (a + a).todense()
        assert jnp.allclose(result.todense(), expected)

    def test_sub_zero(self):
        _, A = _tridiag(4)
        result = A - A
        assert jnp.allclose(result.todense(), jnp.zeros((4, 4)))

    def test_add_shape_mismatch(self):
        _, A = _tridiag(3)
        _, B = _tridiag(4)
        with pytest.raises(ValueError):
            _ = A + B


class TestProperties:
    def test_nnz_square(self):
        _, A = _tridiag(5)
        # main=5, sub=4, sup=4
        assert A.nnz == 13

    def test_nnz_nonsquare(self):
        A = diags(
            [jnp.ones(3), -2 * jnp.ones(4), jnp.ones(4)],
            offsets=(-1, 0, 1),
            shape=(4, 6),
        )
        # main=4, sub(-1)=3, sup(+1)=4
        assert A.nnz == 11

    def test_ndim(self):
        _, A = _tridiag(3)
        assert A.ndim == 2

    def test_repr(self):
        _, A = _tridiag(3)
        r = repr(A)
        assert "DiaMatrix" in r
        assert "shape=(3, 3)" in r


class TestSolve:
    @pytest.mark.parametrize("mat", allmatrices)
    def test_solve_small(self, mat):
        a, A = mat(7)
        x_true = jnp.arange(1, 8, dtype=float)
        b = a @ x_true
        x_hat = A.solve(b)
        assert jnp.allclose(x_hat, x_true, atol=ulp(100))
        # Matrix.solve should give the same answer
        assert jnp.allclose(a.solve(b), x_true, atol=ulp(100))

    @pytest.mark.parametrize("mat", allmatrices)
    def test_solve_residual(self, mat):
        a, A = mat(8)
        b = jax.random.normal(jax.random.PRNGKey(42), shape=(8,))
        x = A.solve(b)
        assert float(jnp.linalg.norm(A.matvec(x) - b)) < ulp(100)

    @pytest.mark.parametrize("mat", allmatrices)
    def test_solve_axis1(self, mat):
        """A.solve(B, axis=1): each row of B is a separate RHS."""
        a, A = mat(6)
        X_true = jax.random.normal(jax.random.PRNGKey(55), shape=(4, 6))
        B = (a @ X_true.T).T  # (4, 6)
        X_hat = A.solve(B, axis=1)
        assert X_hat.shape == (4, 6)
        assert jnp.allclose(X_hat, X_true, atol=ulp(100))
        assert jnp.allclose(a.solve(B, axis=1), X_true, atol=ulp(100))

    @pytest.mark.parametrize("mat", allmatrices)
    def test_solve_axis_matches_matvec(self, mat):
        """A.solve(A.matvec(X, axis=k), axis=k) == X for k in 0,1,2."""
        a, A = mat(7)
        for ax in (0, 1, 2):
            shape = [3, 7, 4]
            shape[ax] = 7
            X = jax.random.normal(jax.random.PRNGKey(66), shape=tuple(shape))
            B = A.matvec(X, axis=ax)
            X_hat = A.solve(B, axis=ax)
            assert X_hat.shape == tuple(shape)
            assert jnp.allclose(X_hat, X, atol=ulp(100)), f"failed for axis={ax}"


class TestLU:
    @pytest.mark.parametrize("mat", allmatrices)
    def test_lu_factor_returns_lu_factors(self, mat):
        _, A = mat(4)
        lu = A.lu_factor()
        assert isinstance(lu, LUFactors)
        assert isinstance(lu.L, DiaMatrix)
        assert isinstance(lu.U, DiaMatrix)

    @pytest.mark.parametrize("mat", allmatrices)
    def test_lu_L_shape(self, mat):
        _, A = mat(5)
        lu = A.lu_factor()
        assert lu.L.shape == (5, 5)

    @pytest.mark.parametrize("mat", allmatrices)
    def test_lu_U_shape(self, mat):
        _, A = mat(5)
        lu = A.lu_factor()
        assert lu.U.shape == (5, 5)

    @pytest.mark.parametrize("mat", allmatrices)
    def test_lu_L_unit_diagonal(self, mat):
        """L must have a unit main diagonal."""
        _, A = mat(5)
        lu = A.lu_factor()
        assert jnp.allclose(lu.L.diagonal(0), jnp.ones(5))

    def test_lu_L_offsets(self):
        """For a tridiagonal matrix (lower bandwidth 1), L has offsets (-1, 0)."""
        _, A = _pentadiag(5)
        lu = A.lu_factor()
        assert set(lu.L.offsets) == {-2, -1, 0}

    def test_lu_U_offsets(self):
        """Structurally-zero diagonals are pruned from U after factorisation.

        _pentadiagO has only even offsets (-4,-2,0,2,4).  No fill-in occurs on
        odd diagonals, so U should contain only offsets {0, 2, 4}.
        """
        _, A = _pentadiagO(5)
        lu = A.lu_factor()
        assert set(lu.U.offsets) == {0, 2, 4}

    @pytest.mark.parametrize("mat", allmatrices)
    def test_lu_product_equals_original(self, mat):
        """L @ U should reproduce the permuted matrix P @ A."""
        a, A = mat(5)
        lu = A.lu_factor()
        LU = cast(DiaMatrix, lu.L @ lu.U)
        PA = a.todense() if lu.perm is None else a.todense()[lu.perm, :]
        assert jnp.allclose(LU.todense(), PA, atol=ulp(100))

    @pytest.mark.parametrize("mat", allmatrices)
    def test_lu_solve_exact(self, mat):
        a, A = mat(5)
        x_true = jnp.arange(1.0, 6.0)
        b = a @ x_true
        lu = A.lu_factor()
        x_hat = lu.solve(b)
        assert jnp.allclose(x_hat, x_true, atol=ulp(100))
        # Matrix.lu_solve should give the same result
        assert jnp.allclose(a.lu_solve(b), x_true, atol=ulp(100))

    @pytest.mark.parametrize("mat", allmatrices)
    def test_lu_solve_random_rhs(self, mat):
        a, A = mat(8)
        b = jax.random.normal(jax.random.PRNGKey(99), shape=(8,))
        lu = A.lu_factor()
        x = lu.solve(b)
        assert float(jnp.linalg.norm(A.matvec(x) - b)) < ulp(100)

    @pytest.mark.parametrize("mat", allmatrices)
    def test_lu_solve_multiple_rhs(self, mat):
        """solve() should work for 2-D right-hand sides (n, k)."""
        a, A = mat(6)
        X_true = jax.random.normal(jax.random.PRNGKey(7), shape=(6, 4))
        B = a @ X_true
        lu = A.lu_factor()
        X_hat = lu.solve(B)
        assert X_hat.shape == (6, 4)
        assert jnp.allclose(X_hat, X_true, atol=ulp(100))
        # Matrix.solve should reproduce the same result
        assert jnp.allclose(a.solve(B), X_true, atol=ulp(100))

    def test_lu_nonsquare_raises(self):
        A = diags(
            [jnp.ones(3), -2 * jnp.ones(4), jnp.ones(4)],
            offsets=(-1, 0, 1),
            shape=(4, 6),
        )
        with pytest.raises(ValueError, match="square"):
            A.lu_factor()

    def test_lu_repr(self):
        _, A = _tridiag(3)
        lu = A.lu_factor()
        assert "LUFactors" in repr(lu)

    def test_lu_diagonal_only(self):
        """Pure diagonal matrix: L == I, U == A."""
        d = jnp.array([1.0, 2.0, 3.0, 4.0])
        A = diags([d], offsets=(0,))
        lu = A.lu_factor()
        assert jnp.allclose(lu.U.diagonal(0), d)
        assert jnp.allclose(lu.L.diagonal(0), jnp.ones(4))
        b = jnp.array([2.0, 4.0, 6.0, 8.0])
        x = lu.solve(b)
        assert jnp.allclose(x, b / d, atol=1e-6)

    def test_lu_zero_diagonal(self):
        """Matrix whose main diagonal starts with zero — requires pivoting."""
        # Construct a simple banded matrix with A[0,0] = 0:
        #   A = [[0, 1, 0],
        #        [1, 2, 1],
        #        [0, 1, 2]]
        a = jnp.array([[0.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 2.0]])
        A = DiaMatrix.from_dense(a, offsets=(-1, 0, 1))
        lu = A.lu_factor(pivot=True)
        assert lu.pivots is not None
        # Solve A x = b
        x_true = jnp.array([1.0, 2.0, 3.0])
        b = a @ x_true
        x = lu.solve(b)
        assert jnp.allclose(x, x_true, atol=ulp(100))

    @pytest.mark.parametrize("complex_valued", [False, True])
    @pytest.mark.parametrize(("p", "q"), [(1, 1), (2, 3), (3, 1)])
    def test_lu_pivot_rows_swapped_down_repeatedly(self, p, q, complex_valued):
        """A row swapped down at several steps carries its multipliers ever
        further from the diagonal, past what a band holds; the solve has to
        replay the swaps step by step, as LAPACK's gbtrs does."""
        rng = np.random.default_rng(3)
        n = 12
        a = np.zeros((n, n), dtype=complex if complex_valued else float)
        for o in range(-p, q + 1):
            d = rng.standard_normal(n - abs(o))
            a += np.diag(d + 1j * d[::-1] if complex_valued else d, o)
        a[np.arange(0, n, 3), np.arange(0, n, 3)] = 0  # forces swaps
        lu = DiaMatrix.from_dense(jnp.asarray(a), tol=0).lu_factor(pivot=True)
        assert lu.pivots is not None
        b = rng.standard_normal(n)
        x = np.asarray(lu.solve(jnp.asarray(b).astype(lu.U.dtype)))
        residual = np.abs(a @ x - b).max()
        assert residual < ulp(1000) * np.abs(a).max() * np.abs(x).max()

    def test_lu_perm_attribute(self):
        """perm is None when no pivoting occurred; a JAX int array when it did."""
        _, A = _tridiag(4)
        lu_no_swap = A.lu_factor()
        assert lu_no_swap.perm is None

        # zero diagonal forces a swap — must use pivot=True
        a = jnp.array([[0.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 2.0]])
        lu_swap = DiaMatrix.from_dense(a, offsets=(-1, 0, 1)).lu_factor(pivot=True)
        assert lu_swap.perm is not None
        assert lu_swap.perm.shape == (3,)

    @pytest.mark.parametrize("mat", allmatrices)
    def test_lu_solve_axis1(self, mat):
        """solve(B, axis=1) solves each row of B as a separate RHS."""
        a, A = mat(6)
        lu = A.lu_factor()
        X_true = jax.random.normal(jax.random.PRNGKey(11), shape=(4, 6))  # (batch, n)
        B = a @ X_true.T  # (n, batch)
        B_T = B.T  # (batch, n)
        X_hat = lu.solve(B_T, axis=1)
        assert X_hat.shape == (4, 6)
        assert jnp.allclose(X_hat, X_true, atol=ulp(100))
        assert jnp.allclose(a.lu_solve(B_T, axis=1), X_true, atol=ulp(100))

    @pytest.mark.parametrize("mat", allmatrices)
    def test_lu_solve_3d_axis(self, mat):
        """solve on a 3-D array along a non-zero axis."""
        a, A = mat(5)
        lu = A.lu_factor()
        X_true = jax.random.normal(jax.random.PRNGKey(22), shape=(3, 5, 4))  # (a, n, b)
        # Build RHS: apply A along axis 1
        B = A.matvec(X_true, axis=1)
        X_hat = lu.solve(B, axis=1)
        assert X_hat.shape == (3, 5, 4)
        assert jnp.allclose(X_hat, X_true, atol=ulp(100))
        # Matrix counterpart
        assert jnp.allclose(a.lu_solve(B, axis=1), X_true, atol=ulp(100))
        assert jnp.allclose(a.solve(B, axis=1), X_true, atol=ulp(100))

    @pytest.mark.parametrize("mat", allmatrices)
    def test_lu_solve_axis_matches_matvec(self, mat):
        """lu.solve(A.matvec(X, axis=k), axis=k) == X for any axis."""
        a, A = mat(5)
        lu = A.lu_factor()
        for ax in (0, 1, 2):
            shape = [3, 5, 4]
            shape[ax] = 5
            X = jax.random.normal(jax.random.PRNGKey(33), shape=tuple(shape))
            B = A.matvec(X, axis=ax)
            X_hat = lu.solve(B, axis=ax)
            assert X_hat.shape == tuple(shape)
            assert jnp.allclose(X_hat, X, atol=ulp(100)), (
                f"DiaMatrix failed for axis={ax}"
            )
            # Matrix counterpart: a.matvec then a.solve / a.lu_solve
            B_dense = a.matvec(X, axis=ax)
            assert jnp.allclose(a.solve(B_dense, axis=ax), X, atol=ulp(100)), (
                f"Matrix.solve failed for axis={ax}"
            )
            assert jnp.allclose(a.lu_solve(B_dense, axis=ax), X, atol=ulp(100)), (
                f"Matrix.lu_solve failed for axis={ax}"
            )

    @pytest.mark.parametrize("pivot", [False, True])
    def test_lu_keeps_L_of_a_large_matrix(self, pivot):
        """L's multipliers are pruned against L, not against U's scale.

        Scaled so that eps * max|U| * n is far above the multipliers, about 0.5,
        which one tolerance for both factors dropped, leaving L = I.
        """
        n = 8
        s = 10 / (float(ulp(1.0)) * n)
        one = jnp.ones(n)
        A = diags([0.5 * s * one[1:], s * one, 0.25 * s * one[1:]], (-1, 0, 1))
        lu = A.lu_factor(pivot=pivot)
        assert -1 in lu.L.offsets
        x = jax.random.normal(jax.random.PRNGKey(5), shape=(n,))
        assert jnp.allclose(lu.solve(A.matvec(x)), x, atol=ulp(100))


class TestDiagonalLUShortcut:
    """`LUFactors.solve` divides directly when both factors are diagonal."""

    def test_matches_dense_solve(self):
        A = DiagonalMatrix(jnp.asarray([2.0, -3.0, 0.5, 4.0]))
        b = jnp.asarray([1.0, 2.0, 3.0, 4.0])
        expected = np.linalg.solve(np.asarray(A.todense()), np.asarray(b))
        assert jnp.allclose(A.lu_factor().solve(b), jnp.asarray(expected))

    @pytest.mark.parametrize("axis", (0, 1, -1))
    def test_matches_dense_solve_batched(self, axis: int):
        d = jnp.asarray([2.0, -3.0, 0.5, 4.0])
        A = DiagonalMatrix(d)
        b = jnp.asarray(np.random.rand(4, 4))
        got = A.lu_factor().solve(b, axis=axis)
        shape = [1, 1]
        shape[axis % 2] = 4
        assert jnp.allclose(got, b / d.reshape(tuple(shape)))

    def test_banded_still_substitutes(self):
        """The shortcut must not fire for a factorization with off-diagonals."""
        _, A = _tridiag(6)
        lu = A.lu_factor()
        assert not (lu.L.is_diagonal and lu.U.is_diagonal)
        b = jnp.asarray(np.random.rand(6))
        expected = np.linalg.solve(np.asarray(A.todense()), np.asarray(b))
        assert jnp.allclose(lu.solve(b), jnp.asarray(expected), atol=ulp(100))


class TestGetRow:
    def test_first_row(self):
        a, A = _tridiag(5)
        assert jnp.allclose(A.get_row(0), a.get_row(0))

    def test_last_row(self):
        a, A = _tridiag(5)
        assert jnp.allclose(A.get_row(4), a.get_row(4))

    def test_interior_row(self):
        a, A = _tridiag(5)
        assert jnp.allclose(A.get_row(2), a.get_row(2))

    def test_all_rows_match_todense(self):
        a, A = _tridiag(6)
        dense = A.todense()
        for i in range(6):
            assert jnp.allclose(A.get_row(i), dense[i]), f"row {i} mismatch"

    def test_pentadiag(self):
        a, A = _pentadiag(7)
        dense = A.todense()
        for i in range(7):
            assert jnp.allclose(A.get_row(i), dense[i]), f"row {i} mismatch"

    def test_nonsquare(self):
        A = diags(
            [jnp.ones(3), -2 * jnp.ones(4), jnp.ones(4)],
            offsets=(-1, 0, 1),
            shape=(4, 6),
        )
        dense = A.todense()
        for i in range(4):
            assert jnp.allclose(A.get_row(i), dense[i]), f"row {i} mismatch"

    def test_unstored_diagonal_is_zero(self):
        # Only main diagonal stored; every row should be a one-hot vector.
        A = diags([jnp.arange(1, 5, dtype=float)], offsets=(0,))
        for i in range(4):
            row = A.get_row(i)
            expected = jnp.zeros(4).at[i].set(float(i + 1))
            assert jnp.allclose(row, expected), f"row {i} mismatch"

    def test_jit_compatible(self):
        import jax

        _, A = _tridiag(5)
        row_jit = jax.jit(A.get_row)(2)
        assert jnp.allclose(row_jit, A.get_row(2))

    def test_vmap_reconstructs_matrix(self):
        import jax

        _, A = _tridiag(5)
        all_rows = jax.vmap(A.get_row)(jnp.arange(5))
        assert jnp.allclose(all_rows, A.todense())


class TestGetColumn:
    def test_first_column(self):
        a, A = _tridiag(5)
        assert jnp.allclose(A.get_column(0), a.get_column(0))

    def test_last_column(self):
        a, A = _tridiag(5)
        assert jnp.allclose(A.get_column(4), a.get_column(4))

    def test_interior_column(self):
        a, A = _tridiag(5)
        assert jnp.allclose(A.get_column(2), a.get_column(2))

    def test_all_columns_match_todense(self):
        a, A = _tridiag(6)
        dense = A.todense()
        for j in range(6):
            assert jnp.allclose(A.get_column(j), dense[:, j]), f"col {j} mismatch"

    def test_pentadiag(self):
        a, A = _pentadiag(7)
        dense = A.todense()
        for j in range(7):
            assert jnp.allclose(A.get_column(j), dense[:, j]), f"col {j} mismatch"

    def test_nonsquare(self):
        A = diags(
            [jnp.ones(3), -2 * jnp.ones(4), jnp.ones(4)],
            offsets=(-1, 0, 1),
            shape=(4, 6),
        )
        dense = A.todense()
        for j in range(6):
            assert jnp.allclose(A.get_column(j), dense[:, j]), f"col {j} mismatch"

    def test_unstored_diagonal_is_zero(self):
        # Only main diagonal stored; every column should be a one-hot vector.
        A = diags([jnp.arange(1, 5, dtype=float)], offsets=(0,))
        for j in range(4):
            col = A.get_column(j)
            expected = jnp.zeros(4).at[j].set(float(j + 1))
            assert jnp.allclose(col, expected), f"col {j} mismatch"

    def test_jit_compatible(self):
        import jax

        _, A = _tridiag(5)
        col_jit = jax.jit(A.get_column)(2)
        assert jnp.allclose(col_jit, A.get_column(2))

    def test_vmap_reconstructs_matrix(self):
        import jax

        _, A = _tridiag(5)
        # vmap over columns produces (m, n); transpose to (n, m) for comparison
        all_cols = jax.vmap(A.get_column)(jnp.arange(5))
        assert jnp.allclose(all_cols.T, A.todense())


class TestPin:
    """Tests for :meth:`DiaMatrix.pin`, :meth:`Matrix.pin`, and :class:`PinnedSystem`."""  # noqa: E501

    # ------------------------------------------------------------------
    # Construction and metadata
    # ------------------------------------------------------------------

    def test_pin_returns_pinned_system_dia(self):
        _, A = _tridiag(5)
        sys = A.pin({0: 0.0})
        assert isinstance(sys, PinnedSystem)
        assert isinstance(sys, BaseMatrix)

    def test_pin_returns_pinned_system_matrix(self):
        a, _ = _tridiag(5)
        sys = a.pin({0: 0.0})
        assert isinstance(sys, PinnedSystem)
        assert isinstance(sys, BaseMatrix)

    def test_constraints_stored_as_sorted_tuple(self):
        _, A = _tridiag(6)
        sys = A.pin({3: 1.0, 0: 0.0})
        # Must be a tuple of 2-tuples, sorted by index.
        assert sys.constraints == ((0, 0.0), (3, 1.0))

    def test_negative_index_normalised(self):
        """pin({-1: v}) should be equivalent to pin({n-1: v})."""
        _, A = _tridiag(5)
        sys_neg = A.pin({-1: 2.0})
        sys_pos = A.pin({4: 2.0})
        assert sys_neg.constraints == sys_pos.constraints

    @pytest.mark.parametrize("use_matrix", [False, True])
    def test_pin_accepts_complex_value(self, use_matrix):
        """pin() must accept a complex constraint value without truncating it."""
        a, A = _tridiag(5)
        mat = a if use_matrix else A
        sys = mat.pin({0: 1.0 + 2.0j, 4: 0.0})
        assert sys.constraints == ((0, 1.0 + 2.0j), (4, 0.0))

    def test_pin_mixed_real_and_complex_values(self):
        """A real constraint alongside a complex one must keep its own type."""
        _, A = _tridiag(5)
        sys = A.pin({0: 0.0, 1: 1.0 + 2.0j})
        idx0, val0 = sys.constraints[0]
        idx1, val1 = sys.constraints[1]
        assert idx0 == 0 and isinstance(val0, float) and val0 == 0.0
        assert idx1 == 1 and isinstance(val1, complex) and val1 == 1.0 + 2.0j

    @pytest.mark.parametrize("use_matrix", [False, True])
    def test_out_of_range_positive_raises(self, use_matrix):
        """Positive indices >= n must raise IndexError, not silently wrap."""
        a, A = _tridiag(5)
        mat = a if use_matrix else A
        with pytest.raises(IndexError, match="out of range"):
            mat.pin({5: 0.0})

    @pytest.mark.parametrize("use_matrix", [False, True])
    def test_out_of_range_negative_raises(self, use_matrix):
        """Indices < -n must raise IndexError."""
        a, A = _tridiag(5)
        mat = a if use_matrix else A
        with pytest.raises(IndexError, match="out of range"):
            mat.pin({-6: 0.0})

    def test_shape_preserved(self):
        _, A = _tridiag(7)
        sys = A.pin({0: 0.0})
        assert sys.shape == (7, 7)

    def test_repr(self):
        _, A = _tridiag(4)
        sys = A.pin({0: 0.0})
        r = repr(sys)
        if isinstance(sys, PinnedDiaMatrix):
            assert "PinnedDiaMatrix" in r
        else:
            assert "PinnedMatrix" in r
        assert "0: 0.0" in r

    # ------------------------------------------------------------------
    # Pytree structure
    # ------------------------------------------------------------------

    def test_is_pytree_registered(self):
        """PinnedSystem must be a valid JAX pytree."""
        _, A = _tridiag(5)
        sys = A.pin({0: 0.0})
        leaves, treedef = jax.tree_util.tree_flatten(sys)
        # Only the data array inside the matrix should be a leaf.
        assert len(leaves) == 1
        assert isinstance(leaves[0], jax.Array)

    def test_pytree_round_trip(self):
        """Unflatten should reproduce an identical PinnedSystem."""
        _, A = _tridiag(5)
        sys = A.pin({0: 0.0, 4: 1.0})
        leaves, treedef = jax.tree_util.tree_flatten(sys)
        sys2 = jax.tree_util.tree_unflatten(treedef, leaves)
        assert sys2.constraints == sys.constraints
        assert sys2.shape == sys.shape

    def test_constraints_are_static(self):
        """Constraint indices/values must live in the treedef, not leaves."""
        _, A = _tridiag(5)
        sys1 = A.pin({0: 0.0})
        sys2 = A.pin({0: 1.0})
        _, td1 = jax.tree_util.tree_flatten(sys1)
        _, td2 = jax.tree_util.tree_flatten(sys2)
        # Different constraint value → different treedef.
        assert td1 != td2

    # ------------------------------------------------------------------
    # Row substitution — modified matrix checks
    # ------------------------------------------------------------------

    def test_pinned_row_is_identity_dia(self):
        """After pin({i: v}), row i of the modified DiaMatrix must be e_i."""
        _, A = _tridiag(5)
        sys = A.pin({2: 3.0})
        assert isinstance(sys.matrix, DiaMatrix)
        row2 = sys.matrix.get_row(2)
        expected = jnp.zeros(5).at[2].set(1.0)
        assert jnp.allclose(row2, expected)

    def test_pinned_row_is_identity_matrix(self):
        """After pin({i: v}), row i of the modified Matrix must be e_i."""
        a, _ = _tridiag(5)
        sys = a.pin({2: 3.0})
        assert isinstance(sys.matrix, Matrix)
        row2 = sys.matrix.get_row(2)
        expected = jnp.zeros(5).at[2].set(1.0)
        assert jnp.allclose(row2, expected)

    def test_other_rows_unchanged_dia(self):
        """Rows not pinned must remain identical to the original."""
        _, A = _tridiag(5)
        sys = A.pin({0: 0.0})
        for i in (1, 2, 3, 4):
            assert jnp.allclose(sys.matrix.get_row(i), A.get_row(i))

    def test_pin_adds_main_diagonal_if_missing(self):
        """pin() must not crash when the main diagonal is not stored."""
        # Build a matrix with only off-diagonals (no main diagonal).
        data = jnp.ones((2, 5))
        A_no_main = DiaMatrix(data=data, offsets=(-1, 1), shape=(5, 5))
        sys = A_no_main.pin({0: 0.0})
        row0 = sys.matrix.get_row(0)
        expected = jnp.zeros(5).at[0].set(1.0)
        assert jnp.allclose(row0, expected)

    def test_pin_keeps_bandwidth(self):
        """Pinning replaces rows with identity rows, so it never widens the band.

        A diagonal matrix is the one case where that is a change of *type*: it
        stays diagonal, and `DiagonalMatrix` says so. Everything else keeps its
        own class and its own offsets.
        """
        _, tri = _tridiag(6)
        dia = DiagonalMatrix(jnp.arange(1.0, 7.0))
        for A, expected_type in ((tri, DiaMatrix), (dia, DiagonalMatrix)):
            pinned = A.pin({0: 1.0, 3: 2.0}).matrix
            assert type(pinned) is expected_type
            assert pinned.offsets == A.offsets
            # and the pinned rows really are identity rows
            reference = np.asarray(A.todense()).copy()
            for i in (0, 3):
                reference[i] = 0.0
                reference[i, i] = 1.0
            assert jnp.allclose(pinned.todense(), jnp.asarray(reference))

    def test_pin_diagonal_solves(self):
        """A pinned diagonal must solve like the dense system it stands for."""
        A = DiagonalMatrix(jnp.arange(1.0, 7.0))
        pinned = A.pin({0: 1.0, 3: 2.0})
        b = jnp.asarray(np.linspace(0.3, 1.7, 6))
        rhs = np.asarray(b).copy()
        rhs[0], rhs[3] = 1.0, 2.0
        expected = np.linalg.solve(np.asarray(pinned.matrix.todense()), rhs)
        assert jnp.allclose(pinned.solve(b), jnp.asarray(expected))

    def test_pin_diagonal_solves_complex(self):
        """A pinned diagonal must also accept a complex pin value."""
        A = DiagonalMatrix(jnp.arange(1.0, 7.0))
        pinned = A.pin({0: 1.0 + 1.0j, 3: 2.0})
        assert pinned.constraints == ((0, 1.0 + 1.0j), (3, 2.0))
        b = jnp.asarray(np.linspace(0.3, 1.7, 6), dtype=complex)
        rhs = np.asarray(b).astype(complex).copy()
        rhs[0], rhs[3] = 1.0 + 1.0j, 2.0
        expected = np.linalg.solve(np.asarray(pinned.matrix.todense()), rhs)
        assert jnp.allclose(pinned.solve(b), jnp.asarray(expected))

    def test_pin_data_stays_on_device(self):
        """pin() must not force a device→host transfer; result should be a JAX array."""
        _, A = _tridiag(5)
        sys = A.pin({0: 0.0})
        assert isinstance(sys.matrix.data, jax.Array)

    def test_pin_callable_inside_jit(self):
        """solve() inside jax.jit must work once the LU cache is warmed up."""
        _, A = _tridiag(5)
        sys = A.pin({0: 0.0})
        sys.lu_factor()  # warm up the LU cache outside JIT
        b = jnp.array([0.0, 1.0, 1.0, 1.0, 1.0])
        x_jit = jax.jit(lambda b: sys.solve(b))(b)
        x_ref = sys.solve(b)
        assert jnp.allclose(x_jit, x_ref, atol=ulp(100))

    # ------------------------------------------------------------------
    # fix_rhs
    # ------------------------------------------------------------------

    def test_fix_rhs_1d(self):
        _, A = _tridiag(5)
        sys = A.pin({0: 7.0, 4: -3.0})
        b = jnp.ones(5)
        b_mod = sys.fix_rhs(b)
        assert float(b_mod[0]) == pytest.approx(7.0)
        assert float(b_mod[4]) == pytest.approx(-3.0)
        # Interior values unchanged.
        assert jnp.allclose(b_mod[1:4], jnp.ones(3))

    def test_fix_rhs_2d_axis0(self):
        """fix_rhs on a (n, k) array with axis=0 pins rows."""
        _, A = _tridiag(5)
        sys = A.pin({0: 9.0})
        B = jnp.ones((5, 3))
        B_mod = sys.fix_rhs(B, axis=0)
        assert jnp.allclose(B_mod[0], 9.0 * jnp.ones(3))
        assert jnp.allclose(B_mod[1:], jnp.ones((4, 3)))

    def test_fix_rhs_2d_axis1(self):
        """fix_rhs on a (k, n) array with axis=1 pins columns."""
        _, A = _tridiag(5)
        sys = A.pin({0: 9.0})
        B = jnp.ones((3, 5))
        B_mod = sys.fix_rhs(B, axis=1)
        assert jnp.allclose(B_mod[:, 0], 9.0 * jnp.ones(3))
        assert jnp.allclose(B_mod[:, 1:], jnp.ones((3, 4)))

    # ------------------------------------------------------------------
    # solve — correctness
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("use_matrix", [False, True])
    def test_solve_1d_single_pin(self, use_matrix):
        """Solving a tridiagonal system with one DOF pinned to zero."""
        a, A = _tridiag(5)
        mat = a if use_matrix else A
        sys = mat.pin({0: 0.0})
        # Build RHS from the true solution with x[0] = 0 imposed.
        x_true = jnp.array([0.0, 1.0, 2.0, 1.0, 0.0])
        b = A.matvec(x_true)  # use original A for matvec, not pinned
        x_hat = sys.solve(b)
        assert jnp.allclose(x_hat, x_true, atol=ulp(100))

    @pytest.mark.parametrize("use_matrix", [False, True])
    def test_solve_1d_two_pins(self, use_matrix):
        """Tridiagonal with both endpoints pinned."""
        a, A = _tridiag(5)
        mat = a if use_matrix else A
        sys = mat.pin({0: 0.0, -1: 0.0})
        x_true = jnp.array([0.0, 1.0, 1.5, 1.0, 0.0])
        b = A.matvec(x_true)
        x_hat = sys.solve(b)
        assert jnp.allclose(x_hat, x_true, atol=ulp(100))

    @pytest.mark.parametrize("use_matrix", [False, True])
    def test_solve_with_complex_pin_value(self, use_matrix):
        """A complex pin value must land exactly in the solution at that DOF."""
        a, A = _tridiag(5)
        mat = a if use_matrix else A
        sys = mat.pin({0: 1.0 + 2.0j, 4: 0.0})
        b = jnp.ones(5, dtype=complex)
        x_hat = sys.solve(b)
        assert jnp.allclose(x_hat[0], 1.0 + 2.0j)
        assert jnp.allclose(x_hat[4], 0.0)
        # The interior rows must still satisfy the (row-substituted) system,
        # not just have the pinned entries overwritten.
        assert jnp.allclose(sys.matrix.matvec(x_hat), sys.fix_rhs(b), atol=ulp(1000))

    @pytest.mark.parametrize("use_matrix", [False, True])
    def test_solve_dia_matches_matrix(self, use_matrix):
        """DiaMatrix.pin and Matrix.pin must give the same answer."""
        a, A = _tridiag(6)
        b = jax.random.normal(jax.random.PRNGKey(42), shape=(6,))
        x_dia = A.pin({0: 0.0}).solve(b)
        x_mat = a.pin({0: 0.0}).solve(b)
        assert jnp.allclose(x_dia, x_mat, atol=ulp(100))

    # ------------------------------------------------------------------
    # solve — axis argument
    # ------------------------------------------------------------------

    def test_solve_2d_axis0(self):
        """solve(B, axis=0): each column of B is an independent RHS."""
        _, A = _tridiag(5)
        sys = A.pin({0: 0.0, 4: 0.0})
        k = 4
        # Build true solutions with pinned BCs satisfied.
        X_true = jax.random.normal(jax.random.PRNGKey(7), shape=(5, k))
        X_true = X_true.at[0].set(0.0).at[4].set(0.0)
        B = jnp.array([A.matvec(X_true[:, j]) for j in range(k)]).T  # (5, k)
        X_hat = sys.solve(B, axis=0)
        assert X_hat.shape == (5, k)
        assert jnp.allclose(X_hat, X_true, atol=ulp(100))

    def test_solve_2d_axis1(self):
        """solve(B, axis=1): each row of B is an independent RHS."""
        _, A = _tridiag(5)
        sys = A.pin({0: 0.0, 4: 0.0})
        k = 3
        X_true = jax.random.normal(jax.random.PRNGKey(8), shape=(k, 5))
        X_true = X_true.at[:, 0].set(0.0).at[:, 4].set(0.0)
        B = jnp.stack([A.matvec(X_true[j]) for j in range(k)])  # (k, 5)
        X_hat = sys.solve(B, axis=1)
        assert X_hat.shape == (k, 5)
        assert jnp.allclose(X_hat, X_true, atol=ulp(100))

    # ------------------------------------------------------------------
    # LU caching
    # ------------------------------------------------------------------

    def test_lu_factor_cached(self):
        """lu_factor() called twice should return the exact same object."""
        _, A = _tridiag(5)
        sys = A.pin({0: 0.0})
        lu1 = sys.lu_factor()
        lu2 = sys.lu_factor()
        assert lu1 is lu2

    def test_solve_reuses_lu(self):
        """Repeated solve() calls must not recompute the LU."""
        _, A = _tridiag(5)
        sys = A.pin({0: 0.0})
        b = jnp.array([0.0, 1.0, 1.0, 1.0, 0.0])
        x1 = sys.solve(b)
        lu_after_first = sys.lu_factor()
        x2 = sys.solve(b)
        lu_after_second = sys.lu_factor()
        assert lu_after_first is lu_after_second
        assert jnp.allclose(x1, x2)

    # ------------------------------------------------------------------
    # Delegation / read-only BaseMatrix surface
    # ------------------------------------------------------------------

    def test_ndim(self):
        _, A = _tridiag(5)
        assert A.pin({0: 0.0}).ndim == 2

    def test_dtype_matches_matrix(self):
        _, A = _tridiag(5)
        sys = A.pin({0: 0.0})
        assert sys.dtype == A.dtype

    def test_size_matches_matrix(self):
        _, A = _tridiag(5)
        sys = A.pin({0: 0.0})
        assert sys.size == sys.matrix.size

    def test_matvec_delegates(self):
        """sys.matvec(x) must equal the modified matrix's matvec."""
        _, A = _tridiag(5)
        sys = A.pin({0: 0.0})
        x = jnp.arange(5, dtype=float)
        assert jnp.allclose(sys.matvec(x), sys.matrix.matvec(x))

    def test_diagonal_delegates(self):
        _, A = _tridiag(5)
        sys = A.pin({0: 0.0})
        assert jnp.allclose(sys.diagonal(), sys.matrix.diagonal())

    def test_todense_delegates(self):
        _, A = _tridiag(5)
        sys = A.pin({0: 0.0})
        assert jnp.allclose(sys.todense(), sys.matrix.todense())

    def test_get_row_delegates(self):
        _, A = _tridiag(5)
        sys = A.pin({0: 0.0})
        for i in range(5):
            assert jnp.allclose(sys.get_row(i), sys.matrix.get_row(i))

    def test_get_column_delegates(self):
        _, A = _tridiag(5)
        sys = A.pin({0: 0.0})
        for j in range(5):
            assert jnp.allclose(sys.get_column(j), sys.matrix.get_column(j))

    def test_len(self):
        _, A = _tridiag(7)
        assert len(A.pin({0: 0.0})) == 7

    def test_getitem(self):
        _, A = _tridiag(5)
        sys = A.pin({0: 0.0})
        # Pinned row i=0: only diagonal entry should be 1.
        assert float(sys[0, 0]) == pytest.approx(1.0)
        assert float(sys[0, 1]) == pytest.approx(0.0)


class TestRCM:
    """Tests for DiaMatrix.rcm() — reverse Cuthill-McKee reordering."""

    def test_returns_correct_types(self):
        _, A = _pentadiag(8)
        A_perm, perm, inv_perm = A.rcm()
        assert isinstance(A_perm, DiaMatrix)
        assert perm.dtype == jnp.int32
        assert inv_perm.dtype == jnp.int32
        assert perm.shape == (8,)
        assert inv_perm.shape == (8,)

    def test_perm_is_valid_permutation(self):
        _, A = _pentadiag(8)
        _, perm, inv_perm = A.rcm()
        # perm must contain every index exactly once
        assert jnp.allclose(jnp.sort(perm), jnp.arange(8))
        # inv_perm is the inverse: inv_perm[perm[i]] == i
        assert jnp.allclose(inv_perm[perm], jnp.arange(8))

    def test_dense_roundtrip(self):
        """A_perm.todense() should equal A.todense()[perm][:, perm]."""
        _, A = _pentadiag(8)
        A_perm, perm, inv_perm = A.rcm()
        dense_A = np.array(A.todense())
        perm_np = np.array(perm)
        expected = jnp.array(dense_A[perm_np][:, perm_np])
        assert jnp.allclose(A_perm.todense(), expected, atol=ulp(100))

    def test_reduces_bandwidth_on_large_offset_matrix(self):
        """A matrix with artificially large bandwidth should shrink after RCM."""
        n = 16
        # Build a matrix with off-diagonal entries at offset ±(n//2)
        dense = np.diag(4 * np.ones(n))
        half = n // 2
        for i in range(n - half):
            dense[i, i + half] = -1.0
            dense[i + half, i] = -1.0
        A = DiaMatrix.from_dense(jnp.array(dense, dtype=float))
        A_perm, _, _ = A.rcm()
        bw_before = max(abs(k) for k in A.offsets)
        bw_after = max(abs(k) for k in A_perm.offsets)
        assert bw_after <= bw_before

    def test_permuted_solve_matches_original(self):
        _, A = _pentadiag(8)
        A_perm, perm, inv_perm = A.rcm()
        x_true = jnp.arange(1.0, 9.0)
        b = A.matvec(x_true)
        # Solve via RCM: A_perm x_perm = b[perm], then x = x_perm[inv_perm]
        x_hat = A_perm.solve(b[perm])[inv_perm]
        assert jnp.allclose(x_hat, x_true, atol=ulp(100))

    def test_tridiag_permuted_solve(self):
        _, A = _tridiag(10)
        A_perm, perm, inv_perm = A.rcm()
        x_true = jnp.ones(10) * 3.0
        b = A.matvec(x_true)
        x_hat = A_perm.solve(b[perm])[inv_perm]
        assert jnp.allclose(x_hat, x_true, atol=ulp(100))

    def test_cached_returns_same_objects(self):
        _, A = _tridiag(6)
        result1 = A.rcm()
        result2 = A.rcm()
        # All three tuple elements must be the exact same objects
        assert result1[0] is result2[0]
        assert result1[1] is result2[1]
        assert result1[2] is result2[2]

    def test_lu_solve_uses_rcm_for_wide_bandwidth(self):
        """lu_solve with wide bandwidth should take the RCM path, not dense."""
        n = 24
        # Build a block-diagonal-like matrix with a large offset that RCM
        # can compress: two n/2 tridiagonal blocks connected by off-diagonals
        # at offset ±(n//2).  Bandwidth = n//2 → p*(q+1) = (n//2)²  >> 100.
        dense = np.diag(4 * np.ones(n))
        half = n // 2
        for i in range(n - 1):
            dense[i, i + 1] = -1.0
            dense[i + 1, i] = -1.0
        # Remove direct neighbors and add inter-block coupling at ±half
        for i in range(n - half):
            dense[i, i + half] = -0.5
            dense[i + half, i] = -0.5
        A = DiaMatrix.from_dense(jnp.array(dense, dtype=float))
        bw = max(abs(k) for k in A.offsets)
        # Confirm bandwidth is non-trivial so the rcm path is meaningful
        assert bw > 1

        x_true = jnp.arange(1.0, n + 1.0, dtype=float)
        b = A.matvec(x_true)
        x_hat = A.lu_solve(b, method="rcm")
        assert jnp.allclose(x_hat, x_true, atol=ulp(1000))

    def test_lu_solve_rcm_path_cached(self):
        """Second lu_solve via the RCM path must populate _rcm_solve_cache.

        Build a tridiagonal that has been deliberately badly ordered (every
        other node swapped) to inflate bandwidth.  RCM can collapse it back to
        a narrow matrix, so the RCM path — not the dense fallback — is used.
        """
        n = 8
        _, A0 = _tridiag(n)
        # Interleave permutation: [0,4,1,5,2,6,3,7] inflates bandwidth to ~4.
        perm_bad = np.array([0, 4, 1, 5, 2, 6, 3, 7])
        dense_bad = np.array(A0.todense())[perm_bad][:, perm_bad]
        A = DiaMatrix.from_dense(jnp.array(dense_bad, dtype=float))
        # Confirm bandwidth exceeds threshold so the wide path is entered.
        p = max((-k for k in A.offsets if k < 0), default=0)
        q = max((k for k in A.offsets if k > 0), default=0)
        assert p * (q + 1) > 10

        x_true = jnp.arange(1.0, n + 1.0)
        b = A.matvec(x_true)
        # First call — should take RCM path and populate _rcm_solve_cache.
        x1 = A.lu_solve(b, method="rcm")
        assert hasattr(A, "_rcm_solve_cache"), (
            "_rcm_solve_cache not set after first call"
        )
        # Second call — should hit the cache and return the same result.
        x2 = A.lu_solve(b, method="rcm")
        assert jnp.allclose(x1, x2, atol=ulp(10))
        assert jnp.allclose(x1, x_true, atol=ulp(100))


# ---------------------------------------------------------------------------
# proportionality
# ---------------------------------------------------------------------------


def _pentadiagonal(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = np.zeros((n, n))
    for k in range(-2, 3):
        a += np.diag(rng.standard_normal(n - abs(k)), k)
    return a


def test_proportionality_of_a_scaled_diamatrix():
    A = DiaMatrix.from_dense(jnp.asarray(_pentadiagonal(8, 0)))
    assert A.scale(2.5).proportionality(A) == pytest.approx(2.5)
    assert A.proportionality(A.scale(2.5)) == pytest.approx(0.4)
    c = A.scale(1 + 2j).proportionality(A)
    assert isinstance(c, complex) and c == pytest.approx(1 + 2j)


def test_proportionality_is_none_unless_proportional():
    A = DiaMatrix.from_dense(jnp.asarray(_pentadiagonal(8, 0)))
    B = DiaMatrix.from_dense(jnp.asarray(_pentadiagonal(8, 1)))
    assert A.proportionality(B) is None
    assert A.proportionality(DiaMatrix.from_dense(jnp.ones((8, 9)))) is None
    assert A.proportionality(A.scale(0.0)) is None
    assert A.scale(0.0).proportionality(A) == 0.0
    # Zero matrices from `from_dense` store no diagonals at all.
    Z = DiaMatrix.from_dense(jnp.zeros((8, 8)))
    assert Z.proportionality(DiaMatrix.from_dense(jnp.zeros((8, 8)))) is None


def test_proportionality_compares_the_stored_band(monkeypatch):
    a = jnp.asarray(_pentadiagonal(8, 0))
    A = DiaMatrix.from_dense(a)
    # Other diagonals stored, among them zero ones, and garbage in the slots
    # that fall outside the matrix.
    wide = DiaMatrix.from_dense(3 * a, offsets=(-3, -2, -1, 0, 1, 2, 3))
    k = wide.offsets.index(2)
    padded = DiaMatrix(
        data=wide.data.at[k, :2].set(99.0), offsets=wide.offsets, shape=wide.shape
    )

    def _no_dense(self):
        raise AssertionError("formed densely")

    monkeypatch.setattr(DiaMatrix, "todense", _no_dense)
    assert padded.proportionality(A) == pytest.approx(3.0)


def test_proportionality_across_matrix_types():
    a = jnp.asarray(_pentadiagonal(8, 0))
    A, M = DiaMatrix.from_dense(a), Matrix(a)
    assert A.proportionality(M.scale(2.0)) == pytest.approx(0.5)
    assert M.proportionality(A) == pytest.approx(1.0)
    assert M.proportionality(Matrix(jnp.asarray(_pentadiagonal(8, 1)))) is None


# ---------------------------------------------------------------------------
# get_rows / get_columns
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "make", [Matrix, DiaMatrix.from_dense, lambda a: ZeroMatrix(a.shape[0])]
)
def test_get_rows_and_columns_match_dense(make):
    A = make(jnp.asarray(_pentadiagonal(6, 0)))
    dense = A.todense()
    idx = jnp.array([4, 0, 2])
    assert jnp.allclose(A.get_rows(idx), dense[idx])
    assert jnp.allclose(A.get_columns(idx), dense[:, idx])
    assert jnp.allclose(jax.jit(A.get_columns)(idx), dense[:, idx])


def test_diagonal_matches_dense_for_every_offset():
    """Stored, unstored and out-of-range offsets of a non-square matrix."""
    A = diags(
        [jnp.arange(1.0, 4.0), jnp.arange(4.0, 8.0), jnp.arange(8.0, 12.0)],
        offsets=(-1, 0, 2),
        shape=(4, 6),
    )
    dense = A.todense()
    for k in range(-5, 8):
        assert jnp.array_equal(A.diagonal(k), jnp.diagonal(dense, k))
