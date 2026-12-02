import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

from jaxfun.coordinates import get_CoordSys
from jaxfun.galerkin import (
    Chebyshev,
    DirectSum,
    FunctionSpace,
    Legendre,
    TensorProduct,
    TestFunction,
    TrialFunction,
)
from jaxfun.galerkin.inner import inner, project
from jaxfun.la import TPMatrix, tpmats_to_kron, tpmats_to_scipy_kron
from jaxfun.operators import Constant
from jaxfun.utils.common import ulp


def test_tensorproductspace_broadcast_and_evaluate_2d():
    C = Chebyshev.Chebyshev(4)
    L = Legendre.Legendre(5)
    T = TensorProduct(C, L)
    mesh = T.mesh()
    coeffs = jax.random.normal(jax.random.PRNGKey(0), shape=T.num_dofs)
    T.backward(coeffs)
    # broadcast_to_ndims path
    bx = T.broadcast_to_ndims(mesh[0], 0)
    by = T.broadcast_to_ndims(mesh[1], 1)
    assert bx.shape[0] == mesh[0].shape[0] and by.shape[1] == mesh[1].shape[0]
    # evaluate 2D path
    val = T.evaluate_mesh(coeffs)
    # evaluate inserts singleton axis for second dimension order (shape (N0,1,N1))
    assert val.shape[0] == coeffs.shape[0] and val.shape[-1] == coeffs.shape[1]


def test_tensorproductspace_cartesian_mesh_with_constant():
    a = Constant("a", 2)
    r, theta = sp.symbols("r theta", real=True, positive=True)
    C = get_CoordSys(
        "C", sp.Lambda((r, theta), (a * r * sp.cos(theta), a * r * sp.sin(theta)))
    )
    L0 = FunctionSpace(4, Legendre.Legendre, domain=(1, 2))
    T = TensorProduct(L0, Legendre.Legendre(4), system=C)
    xc, yc = T.cartesian_mesh()
    rj, tj = T.mesh()
    assert jnp.allclose(xc, 2 * rj * jnp.cos(tj))
    assert jnp.allclose(yc, 2 * rj * jnp.sin(tj))


def test_tensorproductspace_round_trip_directsum():
    bcs = {"left": {"D": 1}, "right": {"D": 2}}
    F = Legendre.Legendre(5)
    DS = FunctionSpace(5, Legendre.Legendre, bcs=bcs)
    assert isinstance(DS, DirectSum)
    T = TensorProduct(DS, F)
    # Make a simple physical array in homogeneous shape (first subspace dim,
    # second plain dim)
    hom0 = DS[0]
    U = jax.random.normal(jax.random.PRNGKey(1), shape=(hom0.dim, F.dim))
    # Back to physical space with the lifting, forward on the orthogonal space,
    # and the lifting taken out again.
    c = T.from_orthogonal(T.get_orthogonal().forward(T.backward(U)))
    assert c.shape == U.shape
    assert jnp.allclose(c, U)


def test_tpmatrices_call_and_kron_3d():
    C = Chebyshev.Chebyshev(3)
    L = Legendre.Legendre(3)
    T3 = TensorProduct(C, L, C)
    v = TestFunction(T3)
    u = TrialFunction(T3)
    A = inner(v * u)
    assert isinstance(A, TPMatrix)
    kron = tpmats_to_scipy_kron([A])
    kron2 = tpmats_to_kron(A)

    X = jax.random.normal(jax.random.PRNGKey(4), shape=T3.num_dofs)
    Y = kron @ np.array(X).flatten()
    Z = kron2 @ X.flatten()
    assert Y.shape == Z.shape
    assert jnp.linalg.norm(Z - jnp.array(Y)) < ulp(100)


def test_inner_linear_form_3d_outer_products():
    C = Chebyshev.Chebyshev(3)
    L = Legendre.Legendre(3)
    T3 = TensorProduct(C, L, C)
    v = TestFunction(T3)
    x, y, z = T3.system.base_scalars()
    b = inner((x + y + z) * v)
    assert isinstance(b, jax.Array)
    assert b.shape == T3.num_dofs


@pytest.mark.slow
def test_directsum_two_inhomogeneous_bnd_evaluate():
    from jaxfun.coordinates import R

    R2 = R(2)
    x, y = R2.base_scalars()
    ue = sp.exp(-(x**2 + y**2))
    N = 16
    bcsx = {"left": {"D": ue.subs(x, 0)}, "right": {"D": ue.subs(x, 1)}}
    bcsy = {"left": {"D": ue.subs(y, 0)}, "right": {"D": ue.subs(y, 1)}}
    Dx = FunctionSpace(N, Legendre.Legendre, bcs=bcsx, name="Dx", domain=(0, 1))
    Dy = FunctionSpace(N, Legendre.Legendre, bcs=bcsy, name="Dy", domain=(0, 1))
    T = TensorProduct(Dx, Dy, name="T")
    uf = T.from_orthogonal(project(ue, T.get_orthogonal()))
    u0 = T.evaluate(jnp.array([0.5, 0.5]), uf)
    assert abs(u0 - ue.subs({x: 0.5, y: 0.5})) < ulp(100)


if __name__ == "__main__":
    # test_tensorproductspace_broadcast_and_evaluate_2d()
    # test_tensorproductspace_round_trip_directsum()
    # test_tpmatrices_call_and_kron_3d()
    # test_inner_linear_form_3d_outer_products()
    # test_inner_sparse_multivar_path()
    test_directsum_two_inhomogeneous_bnd_evaluate()
