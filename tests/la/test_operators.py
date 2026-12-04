import jax.numpy as jnp
import pytest

from jaxfun.la import (
    BaseMatrix,
    DiagonalMatrix,
    DiaMatrix,
    IdentityMatrix,
    Matrix,
    SpecialMatrix,
    TensorMatrix,
    TPMatrices,
    TPMatrix,
    ZeroMatrix,
    diags,
)


def test_identity_matrix_preserves_state_shape() -> None:
    identity = IdentityMatrix((2, 3))
    x = jnp.arange(6.0).reshape((2, 3))

    assert isinstance(identity, BaseMatrix)
    assert isinstance(identity, SpecialMatrix)
    assert identity.shape == (6, 6)
    assert identity.is_diagonal
    assert identity.diagonal_or_none().shape == x.shape
    assert jnp.allclose(identity @ x, x)
    assert jnp.allclose(identity.solve(x), x)


def test_zero_matrix_preserves_state_shape_and_rejects_solve() -> None:
    zero = ZeroMatrix((2, 3))
    x = jnp.arange(6.0).reshape((2, 3))

    assert isinstance(zero, BaseMatrix)
    assert isinstance(zero, SpecialMatrix)
    assert zero.shape == (6, 6)
    assert zero.is_zero
    assert zero.is_diagonal
    assert zero.diagonal_or_none().shape == x.shape
    assert jnp.allclose(zero @ x, jnp.zeros_like(x))
    with pytest.raises(ValueError, match="zero operator"):
        zero.solve(x)


def test_identity_and_diamatrix_arithmetic_preserves_diamatrix_structure() -> None:
    identity = IdentityMatrix(3)
    laplace = diags(
        [jnp.ones(2), -2 * jnp.ones(3), jnp.ones(2)],
        offsets=(-1, 0, 1),
    )

    system = identity - 0.1 * laplace

    assert isinstance(system, DiaMatrix)
    assert not isinstance(system, DiagonalMatrix)
    expected = jnp.eye(3) - 0.1 * laplace.todense()
    assert jnp.allclose(system.todense(), expected)


def test_identity_and_diagonalmatrix_arithmetic_preserves_diagonal_structure() -> None:
    identity = IdentityMatrix(3)
    diagonal = DiagonalMatrix(jnp.array([1.0, 2.0, 4.0]))

    scaled_identity = 2.0 * identity
    plus = diagonal + identity
    minus = diagonal - identity
    reflected = identity - diagonal

    assert isinstance(scaled_identity, DiagonalMatrix)
    assert isinstance(plus, DiagonalMatrix)
    assert isinstance(minus, DiagonalMatrix)
    assert isinstance(reflected, DiagonalMatrix)
    assert jnp.allclose(scaled_identity.diagonal(), jnp.array([2.0, 2.0, 2.0]))
    assert jnp.allclose(plus.diagonal(), jnp.array([2.0, 3.0, 5.0]))
    assert jnp.allclose(minus.diagonal(), jnp.array([0.0, 1.0, 3.0]))
    assert jnp.allclose(reflected.diagonal(), jnp.array([0.0, -1.0, -3.0]))


def test_diamatrix_and_matrix_arithmetic_promotes_to_matrix() -> None:
    dense = Matrix(jnp.eye(3))
    sparse = diags([jnp.array([1.0, 2.0, 3.0])], offsets=(0,))

    system = sparse + dense

    assert isinstance(system, Matrix)
    assert jnp.allclose(system.todense(), sparse.todense() + dense.todense())


def test_tensor_product_arithmetic_preserves_tpmatrices_structure() -> None:
    d0 = diags([jnp.array([1.0, 2.0])], offsets=(0,))
    d1 = diags([jnp.array([3.0, 4.0, 5.0])], offsets=(0,))
    tp = TPMatrix([d0, d1], scale=2.0)

    system = 1.5 * tp - 0.5 * tp

    assert isinstance(system, TPMatrices)
    expected = tp.todense()
    assert jnp.allclose(system.todense(), expected)


def test_tensormatrix_arithmetic_preserves_tensormatrix_structure() -> None:
    data = jnp.arange(16.0).reshape((2, 2, 2, 2))
    tensor = TensorMatrix(data)

    system = 1.5 * tensor - 0.5 * tensor

    assert isinstance(tensor, BaseMatrix)
    assert tensor.diagonal_or_none() is None
    assert isinstance(system, TensorMatrix)
    assert jnp.allclose(system.data, data)


def test_tensormatrix_adds_separable_operators() -> None:
    tensor = TensorMatrix(jnp.arange(36.0).reshape((2, 3, 2, 3)))
    tp = TPMatrix(
        [Matrix(jnp.arange(6.0).reshape(2, 3)), Matrix(jnp.ones((2, 3)))], scale=2.0
    )
    expected = tensor.todense() + tp.todense()
    for system in (tensor + tp, tp + tensor, tensor + TPMatrices([tp])):
        assert isinstance(system, TensorMatrix)
        assert jnp.allclose(system.todense(), expected)
    assert jnp.allclose((tp - tensor).todense(), tp.todense() - tensor.todense())


def test_core_matrix_classes_inherit_basematrix() -> None:
    dense = Matrix(jnp.eye(3))
    sparse = diags([jnp.ones(3)], offsets=(0,))
    tp = TPMatrix([sparse, sparse], scale=1.0)
    tpmats = TPMatrices([tp])

    assert isinstance(dense, BaseMatrix)
    assert isinstance(sparse, BaseMatrix)
    assert isinstance(tp, BaseMatrix)
    assert isinstance(tpmats, BaseMatrix)


def test_unsupported_binary_operations_use_python_dispatch() -> None:
    tensor = TensorMatrix(jnp.arange(16.0).reshape((2, 2, 2, 2)))
    dense = Matrix(jnp.eye(4))
    pinned = dense.pin({0: 0.0})

    with pytest.raises(TypeError):
        _ = tensor + dense
    with pytest.raises(TypeError, match="unsupported operand type"):
        _ = dense - pinned
    with pytest.raises(TypeError, match="unsupported operand type"):
        _ = pinned - dense


def test_regular_matrices_defer_special_matrix_arithmetic() -> None:
    identity = IdentityMatrix(4)
    zero = ZeroMatrix(4)
    dense = Matrix(jnp.arange(16.0).reshape((4, 4)))
    sparse = diags([jnp.arange(1.0, 5.0)], offsets=(0,))
    tensor = TensorMatrix(jnp.arange(16.0).reshape((2, 2, 2, 2)))
    tp = TPMatrix([diags([jnp.ones(2)], offsets=(0,))] * 2, scale=2.0)

    assert isinstance(dense + identity, Matrix)
    assert jnp.allclose((dense + identity).todense(), dense.todense() + jnp.eye(4))
    assert jnp.allclose((sparse - identity).todense(), sparse.todense() - jnp.eye(4))
    assert (dense + zero) is dense
    assert (sparse - zero) is sparse
    assert (tensor + zero) is tensor
    assert (tp - zero) is tp


def test_matrix_arithmetic_with_identity_solves_diagonal_without_lu() -> None:
    identity = IdentityMatrix((2, 2))
    dense_diagonal = Matrix(jnp.diag(jnp.array([1.0, 2.0, 3.0, 4.0])))
    system = identity + 2.0 * dense_diagonal
    rhs = jnp.ones((2, 2))

    expected_diag = jnp.array([[3.0, 5.0], [7.0, 9.0]])
    diagonal = system.diagonal_or_none()
    assert isinstance(system, Matrix)
    assert diagonal is not None
    assert jnp.allclose(diagonal.reshape((2, 2)), expected_diag)
    assert jnp.allclose(system.solve(rhs), rhs / expected_diag)
    assert not hasattr(system, "_lu_cache")


def test_matrix_solve_uses_cached_diagonal_without_lu() -> None:
    matrix = Matrix(jnp.diag(jnp.array([1.0, 2.0, 4.0])))
    rhs = jnp.array([2.0, 4.0, 8.0])

    assert matrix.diagonal_or_none() is not None
    assert jnp.allclose(matrix.solve(rhs), jnp.array([2.0, 2.0, 2.0]))
    assert not hasattr(matrix, "_lu_cache")


def test_matrix_matmul_applies_global_operator_to_coefficient_shape() -> None:
    matrix = Matrix(jnp.arange(16.0).reshape((4, 4)))
    u = jnp.arange(4.0).reshape((2, 2))

    assert jnp.allclose(matrix @ u, (matrix.data @ u.reshape((-1,))).reshape(u.shape))


def test_diamatrix_solve_diagonal_without_lu() -> None:
    matrix = diags([jnp.array([1.0, 2.0, 4.0])], offsets=(0,))
    rhs = jnp.array([2.0, 4.0, 8.0])

    assert jnp.allclose(matrix.solve(rhs), jnp.array([2.0, 2.0, 2.0]))
    assert not hasattr(matrix, "_lu_cache")


def test_tpmatrix_solve_diagonal_without_factor_lu() -> None:
    d0 = diags([jnp.array([1.0, 2.0])], offsets=(0,))
    d1 = diags([jnp.array([3.0, 4.0])], offsets=(0,))
    system = TPMatrix([d0, d1], scale=2.0)
    rhs = jnp.ones((2, 2))
    diagonal = system.diagonal_or_none()

    assert diagonal is not None
    assert jnp.allclose(system.solve(rhs), rhs / diagonal)
    assert not hasattr(d0, "_lu_cache")
    assert not hasattr(d1, "_lu_cache")
