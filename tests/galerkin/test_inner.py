import importlib
from typing import assert_type, cast

import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from jax import Array
from scipy.integrate import dblquad

from jaxfun.coordinates import R, get_CoordSys
from jaxfun.galerkin import (
    CartesianProduct,
    Composite,
    FunctionSpace,
    InnerKind,
    JAXFunction,
    TensorProduct,
    TensorProductSpace,
    TestFunction,
    TrialFunction,
    VectorTensorProductSpace,
)
from jaxfun.galerkin.Chebyshev import Chebyshev
from jaxfun.galerkin.Fourier import Fourier
from jaxfun.galerkin.inner import inner, project
from jaxfun.galerkin.Legendre import Legendre
from jaxfun.la import BaseMatrix, BlockArray, DiaMatrix, TPMatrices, TPMatrix
from jaxfun.operators import Div, Dot, Grad
from jaxfun.typing import GalerkinAssembledForm
from jaxfun.utils import ulp


@pytest.mark.parametrize("space", (Legendre, Chebyshev))
def test_inner(space: type[Legendre] | type[Chebyshev]) -> None:
    N = 11
    V = space(N)
    x = V.system.x
    u = TrialFunction(V)
    v = TestFunction(V)
    M = inner(v * u, sparse=True, sparse_tol=1000)
    assert isinstance(M, DiaMatrix)
    M0 = V.mass_matrix()
    assert jnp.allclose(M.data, M0.data)
    M = inner(x * v * u, sparse=True)
    assert isinstance(M, DiaMatrix)
    a0 = answer1[space.__name__]
    assert jnp.allclose(M.todense().diagonal(1), a0)
    assert jnp.allclose(M.todense().diagonal(-1), a0)
    M = inner(x * v * u + sp.diff(u, x) * v, sparse=True)
    assert isinstance(M, DiaMatrix)

    N = 11
    C = Composite(N, space, {"left": {"D": 0}, "right": {"D": 0}})
    u = TrialFunction(C)
    v = TestFunction(C)
    M = inner(x * v * u + sp.diff(u, x) * v, sparse=False)
    assert hasattr(M, "diagonal")
    M_arr = cast(Array, M)
    a0 = answer2[space.__name__]
    for d in (-3, -1, 1, 3):
        assert jnp.allclose(M_arr.diagonal(d), a0[d], atol=1000 * ulp(1.0))


def test_inner_kind_checked_return_types() -> None:
    V = Legendre(8)
    x = V.system.x
    u = TrialFunction(V)
    v = TestFunction(V)

    raw = inner(v * u, sparse=True)
    A = inner(v * u, sparse=True, kind=InnerKind.BILINEAR)
    b = inner(x * v, kind=InnerKind.LINEAR)
    A_str, b_str = inner(v * (u - x), sparse=True, kind="system")
    A_enum, b_enum = inner(v * (u - x), sparse=True, kind=InnerKind.SYSTEM)

    assert_type(raw, GalerkinAssembledForm)
    assert_type(A, BaseMatrix)
    assert_type(b, Array | BlockArray)
    assert_type((A_str, b_str), tuple[BaseMatrix, Array | BlockArray])
    assert_type((A_enum, b_enum), tuple[BaseMatrix, Array | BlockArray])

    assert isinstance(A, BaseMatrix)
    assert isinstance(b, Array | BlockArray)
    assert isinstance(A_str, BaseMatrix)
    assert isinstance(b_str, Array | BlockArray)
    assert jnp.allclose(A_str.todense(), A_enum.todense())


def test_inner_kind_rejects_mismatches_and_unknown_strings() -> None:
    V = Legendre(8)
    x = V.system.x
    u = TrialFunction(V)
    v = TestFunction(V)

    with pytest.raises(
        ValueError, match="kind=<InnerKind.SYSTEM: 'system'>.*assembled bilinear"
    ):
        inner(v * u, kind=InnerKind.SYSTEM)

    with pytest.raises(
        ValueError, match="kind=<InnerKind.BILINEAR: 'bilinear'>.*assembled linear"
    ):
        inner(x * v, kind=InnerKind.BILINEAR)

    with pytest.raises(ValueError, match="'unknown' is not a valid InnerKind"):
        inner(v * u, kind=cast(InnerKind, "unknown"))


# ---------------- Two-argument inner(a, b) ---------------- #
def test_inner_two_args_scalar() -> None:
    V = Legendre(8)
    x = V.system.x
    u = TrialFunction(V)
    v = TestFunction(V)
    A = inner(u, v, kind="bilinear").todense()
    assert jnp.allclose(A, inner(u * v, kind="bilinear").todense())
    assert jnp.allclose(A, inner(v, u, kind="bilinear").todense())
    assert jnp.allclose(
        cast(Array, inner(x, v, kind="linear")),
        cast(Array, inner(x * v, kind="linear")),
    )


def test_inner_two_args_system() -> None:
    D = FunctionSpace(8, Legendre, bcs={"left": {"D": 1}, "right": {"D": 2}})
    x = D.system.x
    u = TrialFunction(D)
    v = TestFunction(D)
    A0, b0 = inner(u.diff(x, 2) + x, v, kind="system")
    A1, b1 = inner((u.diff(x, 2) + x) * v, kind="system")
    assert jnp.allclose(A0.todense(), A1.todense())
    assert jnp.allclose(cast(Array, b0), cast(Array, b1))


def _dirichlet_vector_space(
    N: int,
) -> tuple[TensorProductSpace, VectorTensorProductSpace]:
    D = FunctionSpace(N, Legendre, bcs={"left": {"D": 0}, "right": {"D": 0}})
    T = TensorProduct(D, D)
    return T, CartesianProduct(T, T, rank=1)


def test_inner_two_args_vector() -> None:
    _, V = _dirichlet_vector_space(6)
    u = TrialFunction(V)
    v = TestFunction(V)
    M = inner(u, v, kind="bilinear").todense()
    assert jnp.allclose(M, inner(Dot(u, v), kind="bilinear").todense())


def test_inner_two_args_vector_laplacian() -> None:
    # Grad(u) is rank 2, so the double contraction gives (grad u, grad v)
    _, V = _dirichlet_vector_space(6)
    u = TrialFunction(V)
    v = TestFunction(V)
    A = inner(Grad(u), Grad(v), kind="bilinear").todense()
    B = inner(Dot(Div(Grad(u)), v), kind="bilinear").todense()
    assert jnp.allclose(A, -B)


def test_inner_two_args_rank_mismatch() -> None:
    T, V = _dirichlet_vector_space(6)
    with pytest.raises(TypeError, match="vector and scalar"):
        inner(TrialFunction(V), TestFunction(T))


def test_inner_rejects_non_scalar_integrands() -> None:
    T, V = _dirichlet_vector_space(4)
    u = TrialFunction(V)
    v = TestFunction(V)
    s = TestFunction(T)
    with pytest.raises(ValueError, match="is a vector"):
        inner(Grad(s))
    with pytest.raises(ValueError, match="is a vector"):
        inner(TrialFunction(T) * v)
    # A single contraction of two dyadics is still a dyadic
    with pytest.raises(ValueError, match="is a dyadic"):
        inner(Dot(Grad(u), Grad(v)))
    with pytest.raises(ValueError, match="No TestFunction"):
        inner(u)


def test_inner_keeps_jaxfunction_terms_apart() -> None:
    V = FunctionSpace(5, Legendre, bcs={"left": {"D": 0}, "right": {"D": 0}})
    ah = jnp.ones(V.num_dofs)
    a = JAXFunction(ah, V, name="a")
    u, v = TrialFunction(V), TestFunction(V)
    va = cast(Array, inner(v * a))
    # The terms u v and a v share basis functions, but not their coefficients
    A, b = inner(3 * v * u + 2 * v * a, kind="system")
    tol = 10 * ulp(1.0)
    assert jnp.allclose(cast(Array, A @ ah), 3 * va, atol=tol)
    assert jnp.allclose(cast(Array, b), -2 * va, atol=tol)


# Some data from shenfun
answer1 = {
    "Chebyshev": jnp.array(
        [
            1.570796326794896,
            0.785398163397448,
            0.785398163397448,
            0.785398163397448,
            0.785398163397448,
            0.785398163397448,
            0.785398163397448,
            0.785398163397448,
            0.785398163397448,
            0.785398163397448,
        ]
    ),
    "Legendre": jnp.array(
        [
            0.6666666666666666,
            0.2666666666666666,
            0.1714285714285713,
            0.126984126984127,
            0.101010101010101,
            0.0839160839160839,
            0.0717948717948718,
            0.0627450980392157,
            0.0557275541795665,
            0.050125313283208,
        ]
    ),
}

answer2 = {
    "Chebyshev": {
        -3: jnp.array(
            [
                -0.7853981633974483,
                -0.7853981633974483,
                -0.7853981633974483,
                -0.7853981633974483,
                -0.7853981633974483,
                -0.7853981633974483,
            ]
        ),
        -1: jnp.array(
            [
                -4.71238898038469,
                -8.63937979737193,
                -11.780972450961723,
                -14.922565104551516,
                -18.06415775814131,
                -21.205750411731103,
                -24.347343065320896,
                -27.48893571891069,
            ]
        ),
        1: jnp.array(
            [
                4.71238898038469,
                7.0685834705770345,
                10.210176124166829,
                13.351768777756622,
                16.493361431346415,
                19.634954084936208,
                22.776546738526,
                25.918139392115794,
            ]
        ),
        3: jnp.array(
            [
                -0.7853981633974483,
                -0.7853981633974483,
                -0.7853981633974483,
                -0.7853981633974483,
                -0.7853981633974483,
                -0.7853981633974483,
            ]
        ),
    },
    "Legendre": {
        -3: jnp.array(
            [
                -0.1714285714285714,
                -0.126984126984127,
                -0.101010101010101,
                -0.0839160839160839,
                -0.0717948717948718,
                -0.0627450980392157,
            ]
        ),
        -1: jnp.array(
            [
                -1.4285714285714286,
                -1.7777777777777777,
                -1.8545454545454545,
                -1.89010989010989,
                -1.9111111111111112,
                -1.9251336898395721,
                -1.9352226720647774,
                -1.9428571428571428,
            ]
        ),
        1: jnp.array(
            [
                2.571428571428571,
                2.2222222222222223,
                2.1454545454545455,
                2.10989010989011,
                2.088888888888889,
                2.0748663101604277,
                2.064777327935223,
                2.057142857142857,
            ]
        ),
        3: jnp.array(
            [
                -0.1714285714285714,
                -0.126984126984127,
                -0.101010101010101,
                -0.0839160839160839,
                -0.0717948717948718,
                -0.0627450980392157,
            ]
        ),
    },
}


@pytest.mark.parametrize("space", (Legendre, Chebyshev))
def test_linear_inner(space):
    N = 11
    V = space(N)
    x = V.system.x
    v = TestFunction(V)
    a = JAXFunction(sp.sin(x), V, name="a")
    f = [sp.sin(x), a]
    l0 = []
    for fi in f:
        l0.append(cast(Array, inner(v * fi)))
    assert jnp.allclose(l0[0], l0[1], atol=ulp(100))

    l1 = []
    for fi in f:
        l1.append(cast(Array, inner(v.diff(x, 1) * fi)))
    assert jnp.allclose(l1[0], l1[1], atol=ulp(1000))


@pytest.mark.parametrize("space", (Legendre, Chebyshev))
def test_linear_inner_2d(space):
    N = 11
    V = space(N)
    T = TensorProduct(V, V)
    x, y = T.system.base_scalars()
    v = TestFunction(T)
    a = JAXFunction(sp.sin(x) * sp.cos(y), T, name="a")
    xj, yj = T.mesh()
    f = [sp.sin(x) * sp.cos(y), a]
    l0 = []
    for fi in f:
        l0.append(cast(Array, inner(v * fi)))
    assert jnp.allclose(l0[0], l0[1], atol=ulp(100)), jnp.max(jnp.abs(l0[0] - l0[1]))

    l1 = []
    for fi in f:
        l1.append(cast(Array, inner(v.diff(x, 1) * fi)))
    assert jnp.allclose(l1[0], l1[1], atol=ulp(10000)), jnp.max(jnp.abs(l1[0] - l1[1]))


@pytest.mark.parametrize("space", (Legendre, Chebyshev))
def test_linear_inner_3d(space):
    N = 11
    V = space(N)
    T = TensorProduct(V, V, V)
    x, y, z = T.system.base_scalars()
    v = TestFunction(T)
    a = JAXFunction(sp.sin(x) * sp.cos(y) * sp.sin(z), T, name="a")
    xj, yj, zj = T.mesh()
    f = [sp.sin(x) * sp.cos(y) * sp.sin(z), a]
    l0 = []
    for fi in f:
        l0.append(cast(Array, inner(v * fi)))
    assert jnp.allclose(l0[0], l0[1], atol=ulp(100)), jnp.max(jnp.abs(l0[0] - l0[1]))

    l1 = []
    for fi in f:
        l1.append(cast(Array, inner(v.diff(x, 1) * fi)))
    assert jnp.allclose(l1[0], l1[1], atol=ulp(10000)), jnp.max(jnp.abs(l1[0] - l1[1]))


@pytest.mark.parametrize("space", (Legendre, Chebyshev))
def test_nonlinear_inner_3d(space):
    N = 11
    V = space(N)
    T = TensorProduct(V, V, V)
    x, y, z = T.system.base_scalars()
    v = TestFunction(T)
    a = JAXFunction(sp.sin(x) * sp.cos(y) * sp.sin(z), T, name="a")
    xj, yj, zj = T.mesh()
    f = [(sp.sin(x) * sp.cos(y) * sp.sin(z)) ** 2, a**2]  # nonlinear jaxfunction
    l0 = []
    for fi in f:
        l0.append(cast(Array, inner(v * fi)))
    assert jnp.allclose(l0[0], l0[1], atol=ulp(100))

    l1 = []
    for fi in f:
        l1.append(cast(Array, inner(v.diff(y, 1) * fi)))
    assert jnp.allclose(l1[0], l1[1], atol=ulp(1000))


@pytest.mark.parametrize("space", (Legendre, Chebyshev))
def test_bilinear_inner(space):
    N = 11
    V = space(N)
    x = V.system.x
    v = TestFunction(V)
    u = TrialFunction(V)
    a = JAXFunction(sp.sin(x), V, name="a")
    f = [sp.sin(x), a]
    l0 = []
    for fi in f:
        l0.append(inner(v * u * fi, kind="bilinear"))

    assert jnp.allclose(l0[0].data, l0[1].data, atol=ulp(100))

    l1 = []
    for fi in f:
        l1.append(inner(v.diff(x, 1) * u * fi, kind="bilinear"))
    assert jnp.allclose(l1[0].data, l1[1].data, atol=ulp(1000)), jnp.max(
        jnp.abs(l1[0].data - l1[1].data)
    )


@pytest.mark.parametrize("space", (Legendre, Chebyshev))
def test_inner_padding_resolved(
    space: type[Legendre | Chebyshev],
) -> None:
    D = space(36)
    x = D.system.x
    uf = JAXFunction(sp.sin(x * 2 * sp.pi), D)
    v = TestFunction(D)
    y0 = inner(v * uf**2, num_quad_points=None, kind="linear")
    y1 = inner(v * uf**2, num_quad_points=48, kind="linear")
    # Since the function is well-resolved with 36 modes, we expect no
    # aliasing and thus the same result with or without padding
    assert jnp.linalg.norm(cast(Array, y0) - cast(Array, y1)) < jnp.sqrt(ulp(100))
    y2 = D.forward(uf.backward() ** 2)
    y3 = D.forward(uf.backward(N=48) ** 2)
    assert jnp.linalg.norm(y2 - y3) < jnp.sqrt(ulp(100))


@pytest.mark.parametrize("space", (Legendre, Chebyshev))
def test_inner_padding_not_resolved(
    space: type[Legendre | Chebyshev],
) -> None:
    D = space(8)
    x = D.system.x
    uf = JAXFunction(sp.sin(x * 2 * sp.pi), D)
    v = TestFunction(D)
    y0 = inner(v * uf**2, num_quad_points=None, kind="linear")
    y1 = inner(v * uf**2, num_quad_points=12, kind="linear")
    # Since the function is not well-resolved with 8 modes, we expect
    # aliasing and thus different results with or without padding
    assert not jnp.linalg.norm(cast(Array, y0) - cast(Array, y1)) < jnp.sqrt(ulp(100))
    y2 = D.forward(uf.backward() ** 2)
    y3 = D.forward(uf.backward(N=12) ** 2)
    assert not jnp.linalg.norm(y2 - y3) < jnp.sqrt(ulp(100))
    # No further change with more padding
    y4 = D.forward(uf.backward(N=16) ** 2)
    assert jnp.linalg.norm(y3 - y4) < jnp.sqrt(ulp(100))


@pytest.mark.parametrize("space", (Legendre, Chebyshev))
def test_inner_padding_resolved_2d(
    space: type[Legendre | Chebyshev],
) -> None:
    D = space(36)
    T = TensorProduct(D, D)
    x, y = T.system.base_scalars()
    f = sp.sin(x * 2 * sp.pi) * sp.sin(y * 2 * sp.pi)
    uf = JAXFunction(f, T)
    v = TestFunction(T)
    y0 = inner(v * uf**2, num_quad_points=None, kind="linear")
    y1 = inner(v * uf**2, num_quad_points=(48, 48), kind="linear")
    # Since the function is well-resolved with 36 modes, we expect no
    # aliasing and thus the same result with or without padding
    assert jnp.linalg.norm(cast(Array, y0) - cast(Array, y1)) < jnp.sqrt(ulp(100))
    y2 = T.forward(uf.backward() ** 2)
    y3 = T.forward(uf.backward(N=(48, 48)) ** 2)
    assert jnp.linalg.norm(y2 - y3) < jnp.sqrt(ulp(100))


@pytest.mark.parametrize("space", (Legendre, Chebyshev))
def test_inner_padding_not_resolved_2d(
    space: type[Legendre | Chebyshev],
) -> None:
    D = space(8)
    T = TensorProduct(D, D)
    x, y = T.system.base_scalars()
    f = sp.sin(x * 2 * sp.pi) * sp.sin(y * 2 * sp.pi)
    uf = JAXFunction(f, T)
    v = TestFunction(T)
    y0 = inner(v * uf**2, num_quad_points=None, kind="linear")
    y1 = inner(v * uf**2, num_quad_points=(12, 12), kind="linear")
    # Since the function is not well-resolved with 8 modes, we expect
    # aliasing and thus different results with or without padding
    assert not jnp.linalg.norm(cast(Array, y0) - cast(Array, y1)) < jnp.sqrt(ulp(100))
    y2 = T.forward(uf.backward() ** 2)
    y3 = T.forward(uf.backward(N=(12, 12)) ** 2)
    assert not jnp.linalg.norm(y2 - y3) < jnp.sqrt(ulp(100))
    # No further change with more padding
    y4 = T.forward(uf.backward(N=(16, 16)) ** 2)
    assert jnp.linalg.norm(y3 - y4) < jnp.sqrt(ulp(100))


def test_inner_padding_Fourier() -> None:
    F = Fourier(6)
    x = F.system.x
    uf = JAXFunction(sp.exp(4j * x), F)
    v = TestFunction(F)
    y0 = inner(v * uf**2, num_quad_points=None, kind="linear")
    y1 = inner(v * uf**2, num_quad_points=9, kind="linear")
    # uf**2 has wavenumber 8, which is above the Nyquist wavenumber of 6,
    # thus aliased to wavenumber 2. With padding, no aliasing occurs and
    # we correctly get zero when truncating to 6 wavenumbers.
    assert jnp.linalg.norm(y1) < jnp.sqrt(ulp(100))  # No aliasing - thus zero
    assert abs(y0[2] - 2 * jnp.pi) < jnp.sqrt(ulp(100))  # Aliasing error
    y2 = F.forward(uf.backward() ** 2)
    y3 = F.forward(uf.backward(N=9) ** 2)
    assert jnp.linalg.norm(y3) < jnp.sqrt(ulp(100))  # No aliasing - thus zero
    assert abs(y2[2] - 1) < jnp.sqrt(ulp(100))  # Aliasing error


def test_inner_padding_Fourier_2d() -> None:
    F = Fourier(6)
    T = TensorProduct(F, F)
    x, y = T.system.base_scalars()
    uf = JAXFunction(sp.exp(4j * x) * sp.exp(4j * y), T)
    v = TestFunction(T)
    y0 = inner(v * uf**2, num_quad_points=None, kind="linear")
    y1 = inner(v * uf**2, num_quad_points=(9, 9), kind="linear")

    assert jnp.linalg.norm(y1) < jnp.sqrt(ulp(100))  # No aliasing - thus zero
    assert abs(cast(Array, y0)[2, 2] - (2 * jnp.pi) ** 2) < jnp.sqrt(
        ulp(100)
    )  # Aliasing error  # noqa: E501
    y2 = T.forward(uf.backward() ** 2)
    y3 = T.forward(uf.backward(N=(9, 9)) ** 2)
    assert jnp.linalg.norm(y3) < jnp.sqrt(ulp(100))  # No aliasing - thus zero
    assert abs(y2[2, 2] - 1) < jnp.sqrt(ulp(100))  # Aliasing error


@pytest.mark.parametrize("space", (Legendre, Chebyshev))
def test_inner_padding_composite_resolved(
    space: type[Legendre | Chebyshev],
) -> None:
    bcs = {"left": {"D": 0}, "right": {"D": 0}}
    D = FunctionSpace(36, space, bcs=bcs)
    x = D.system.x
    uf = JAXFunction(sp.sin(x * 2 * sp.pi), D)
    v = TestFunction(D)
    y0 = inner(v * uf**2, num_quad_points=None, kind="linear")
    y1 = inner(v * uf**2, num_quad_points=48, kind="linear")
    # Since the function is well-resolved with 36 modes, we expect no
    # aliasing and thus the same result with or without padding
    assert jnp.linalg.norm(cast(Array, y0) - cast(Array, y1)) < jnp.sqrt(ulp(100))
    y2 = D.forward(uf.backward() ** 2)
    y3 = D.forward(uf.backward(N=48) ** 2)
    assert jnp.linalg.norm(y2 - y3) < jnp.sqrt(ulp(100))


@pytest.mark.parametrize("space", (Legendre, Chebyshev))
def test_inner_padding_directsum_resolved(
    space: type[Legendre | Chebyshev],
) -> None:
    bcs = {"left": {"D": 1}, "right": {"D": 1}}
    D = FunctionSpace(36, space, bcs=bcs)
    x = D.system.x
    uf = JAXFunction(sp.cos(x * 2 * sp.pi), D)
    v = TestFunction(D)
    y0 = inner(v * uf**2, num_quad_points=None, kind="linear")
    y1 = inner(v * uf**2, num_quad_points=48, kind="linear")
    # Since the function is well-resolved with 36 modes, we expect no
    # aliasing and thus the same result with or without padding
    assert jnp.linalg.norm(cast(Array, y0) - cast(Array, y1)) < jnp.sqrt(ulp(100))
    O = D.get_orthogonal()
    y2 = O.forward(uf.backward() ** 2)
    y3 = O.forward(uf.backward(N=48) ** 2)
    assert jnp.linalg.norm(y2 - y3) < jnp.sqrt(ulp(100))


@pytest.mark.parametrize("space", (Legendre, Chebyshev))
def test_inner_padding_directsumtps_resolved_2d(
    space: type[Legendre | Chebyshev],
) -> None:
    R2 = R(2)
    x, y = R2.base_scalars()

    f = sp.cos(x * 2 * sp.pi) * sp.cos(y * 2 * sp.pi)
    bcsx = {"left": {"D": f.subs(x, -1)}, "right": {"D": f.subs(x, 1)}}
    bcsy = {"left": {"D": f.subs(y, -1)}, "right": {"D": f.subs(y, 1)}}
    Dx = FunctionSpace(36, space, bcs=bcsx, name="Dx")
    Dy = FunctionSpace(36, space, bcs=bcsy, name="Dy")
    T = TensorProduct(Dx, Dy, name="T")
    uf = JAXFunction(f, T)
    v = TestFunction(T)
    y0 = inner(v * uf**2, num_quad_points=None, kind="linear")
    y1 = inner(v * uf**2, num_quad_points=(48, 48), kind="linear")
    # Since the function is well-resolved with 36 modes, we expect no
    # aliasing and thus the same result with or without padding
    assert jnp.linalg.norm(cast(Array, y0) - cast(Array, y1)) < jnp.sqrt(ulp(100))
    O = T.get_orthogonal()
    y2 = O.forward(uf.backward() ** 2)
    y3 = O.forward(uf.backward(N=(48, 48)) ** 2)
    assert jnp.linalg.norm(y2 - y3) < jnp.sqrt(ulp(100))


def test_inner_exact_poly():
    N = 6
    L = Legendre(N, name="L")
    u = TrialFunction(L)
    v = TestFunction(L)
    x = L.system.x
    t = sp.integrate(
        x**2 * sp.legendre(N - 1, x) * sp.legendre(N - 1, x), (x, -1, 1)
    ).n()

    # Check that without padding we get wrong result
    A = inner(x**2 * v * u, use_precomputed_matrices=False, kind="bilinear")
    assert not jnp.allclose(A[N - 1, N - 1], float(t), atol=jnp.sqrt(ulp(100)))
    # Check that with padding we get correct result
    A = inner(
        x**2 * v * u,
        num_quad_points=7,
        use_precomputed_matrices=False,
        kind="bilinear",
    )
    assert jnp.allclose(A[N - 1, N - 1], float(t), atol=jnp.sqrt(ulp(100)))


def test_inner_exact_poly_2d():
    N = 6
    L = Legendre(N, name="L")
    T = TensorProduct(L, L)
    x, y = T.system.base_scalars()
    u = TrialFunction(T)
    v = TestFunction(T)
    x, y = T.system.base_scalars()

    t = sp.integrate(
        x**2 * sp.legendre(N - 1, x) * sp.legendre(N - 1, x), (x, -1, 1)
    ).n()

    # Check that without padding we get wrong result
    B = cast(
        TPMatrices,
        inner((x**2 + y**2) * v * u, use_precomputed_matrices=False, kind="bilinear"),
    )
    A = B.tpmats[0].mats[0].data
    assert not jnp.allclose(A[N - 1, N - 1], float(t), atol=jnp.sqrt(ulp(100)))
    A = B.tpmats[1].mats[1].data
    assert not jnp.allclose(A[N - 1, N - 1], float(t), atol=jnp.sqrt(ulp(100)))
    # Check that with padding we get correct result
    B = cast(
        TPMatrices,
        inner(
            (x**2 + y**2) * v * u,
            num_quad_points=(7, 7),
            use_precomputed_matrices=False,
            kind="bilinear",
        ),
    )
    A = B.tpmats[0].mats[0].data
    assert jnp.allclose(A[N - 1, N - 1], float(t), atol=jnp.sqrt(ulp(100)))
    A = B.tpmats[1].mats[1].data
    assert jnp.allclose(A[N - 1, N - 1], float(t), atol=jnp.sqrt(ulp(100)))


def test_inner_exact_jaxfunction_2d():
    N = 6
    L = Legendre(N, name="L")
    T = TensorProduct(L, L)
    x, y = T.system.base_scalars()
    u = TrialFunction(T)
    v = TestFunction(T)
    x, y = T.system.base_scalars()

    t = sp.integrate(
        (x**2 + y**2)
        * sp.legendre(N - 1, x)
        * sp.legendre(N - 1, x)
        * sp.legendre(N - 1, y)
        * sp.legendre(N - 1, y),
        (x, -1, 1),
        (y, -1, 1),
    ).n()

    uf = JAXFunction(x**2 + y**2, T)

    # Check that without padding we get wrong result
    B = inner(uf * v * u, kind="bilinear")
    A = B.data
    assert not jnp.allclose(A[-1, -1, -1, -1], float(t), atol=jnp.sqrt(ulp(100)))
    # Check that with padding we get correct result
    B = inner(uf * v * u, num_quad_points=(7, 7), kind="bilinear")
    A = B.data
    assert jnp.allclose(A[-1, -1, -1, -1], float(t), atol=jnp.sqrt(ulp(100)))


def test_inner_exact_multivar_2d():
    N = 6
    L = Legendre(N, name="L")
    T = TensorProduct(L, L)
    x, y = T.system.base_scalars()
    u = TrialFunction(T)
    v = TestFunction(T)

    x, y = sp.symbols("x,y", real=True)
    t, err = dblquad(
        sp.lambdify(
            (x, y),
            sp.sqrt(x**2 + y**2)
            * sp.legendre(N - 1, x) ** 2
            * sp.legendre(N - 1, y) ** 2,
        ),
        -1,
        1,
        -1,
        1,
        epsabs=ulp(100),
    )

    x, y = T.system.base_scalars()

    # Check that without padding we get wrong result
    B = inner(sp.sqrt(x**2 + y**2) * v * u, kind="bilinear")
    A = B.data
    assert not jnp.allclose(A[-1, -1, -1, -1], float(t), atol=jnp.sqrt(ulp(100)))
    # Check that with padding we can get correct result (much padding since not
    # polynomial coefficient)
    B = inner(
        sp.sqrt(x**2 + y**2) * v * u,
        num_quad_points=(32, 32),
        kind="bilinear",
    )
    A = B.data
    assert jnp.allclose(A[-1, -1, -1, -1], float(t), atol=jnp.sqrt(ulp(100))), abs(
        A[-1, -1, -1, -1] - float(t)
    )


def test_inner_multivar_with_unequal_axes() -> None:
    N, M = (5, 4), (7, 5)  # basis functions and quadrature points per axis
    T = TensorProduct(Legendre(N[0], name="L0"), Legendre(N[1], name="L1"))
    x, y = T.system.base_scalars()
    form = TestFunction(T) * TrialFunction(T) / (3 + x + y)
    A = inner(form, num_quad_points=M, kind="bilinear").data
    # The same Gauss quadrature, written out
    (xp, wp), (yq, wq) = (np.polynomial.legendre.leggauss(m) for m in M)
    Px = np.polynomial.legendre.legvander(xp, N[0] - 1)
    Py = np.polynomial.legendre.legvander(yq, N[1] - 1)
    c = 1 / (3 + xp[:, None] + yq[None, :])
    ref = np.einsum("p,q,pq,pi,pk,qj,ql->ikjl", wp, wq, c, Px, Px, Py, Py)
    assert jnp.allclose(A, ref, atol=ulp(100))


@pytest.mark.parametrize("bilinear", (False, True))
@pytest.mark.parametrize(
    "case",
    ("r + 1", "g2 + 1", "r + g2", "r*g2 + 1", "r*g2 + r", "r*g2 + g2", "r + x"),
)
def test_inner_sums_terms_of_different_kinds(case: str, bilinear: bool) -> None:
    """A form assembles to the sum of its terms, whatever kind each term is.

    Terms sharing every separable factor are merged before assembly, and that
    used to happen across kinds: a plain term beside a `multivar` one was
    dropped, beside a `jaxfunction` one it raised, and a term carrying both
    lost its `jaxfunction`. A bilinear form could not add a separable operator
    to a non-separable one at all.
    """
    T = TensorProduct(Legendre(8, name="Lk"), Legendre(8, name="Lm"))
    x, y = T.system.base_scalars()
    v, u = TestFunction(T), TrialFunction(T)
    r = sp.sqrt(x**2 + y**2 + 1)
    g2 = JAXFunction(x * y, T) ** 2
    names = {"r": r, "g2": g2, "r*g2": r * g2, "1": sp.S.One, "x": x}
    terms = [names[name.strip()] for name in case.split("+")]

    def assemble(expr: sp.Expr) -> Array:
        if bilinear:
            return inner(
                v * u * expr, kind="bilinear", num_quad_points=(24, 24)
            ).todense()
        return cast(Array, inner(v * expr, kind="linear", num_quad_points=(24, 24)))

    got = assemble(sp.Add(*terms))
    expected = sum(assemble(term) for term in terms)
    assert jnp.allclose(got, expected, atol=ulp(1000)), jnp.abs(got - expected).max()


@pytest.mark.parametrize("dims", (1, 2))
def test_linear_form_keeps_its_sign_beside_a_jaxfunction(dims: int) -> None:
    """A term linear in a JAXFunction must not flip the plain terms beside it.

    It is filed with the bilinear forms and contracted to a vector, and the
    plain linear terms used to be negated as if moved across the equation. In a
    system both move to the right-hand side, so they must agree there too.
    """
    if dims == 1:
        V = Legendre(8, name="Ls")
        (x,) = V.system.base_scalars()
        g = JAXFunction(x, V)
    else:
        V = TensorProduct(Legendre(8, name="Lsx"), Legendre(8, name="Lsy"))
        x, y = V.system.base_scalars()
        g = JAXFunction(x * y, V)
    v, u = TestFunction(V), TrialFunction(V)

    def linear(expr: sp.Expr) -> Array:
        return cast(Array, inner(v * expr, kind="linear"))

    expected = linear(g) + linear(sp.S.One)
    got = linear(g + 1)
    assert jnp.allclose(got, expected, atol=ulp(1000)), jnp.abs(got - expected).max()
    _, b = inner(v * (u - g - 1), kind="system")
    assert jnp.allclose(cast(Array, b), expected, atol=ulp(1000))


@pytest.mark.parametrize("dims", (1, 2))
def test_project_and_forward_refuse_a_boundary_lifting(dims: int) -> None:
    """Neither a projection nor a forward transform knows about a lifting."""
    D = FunctionSpace(6, Legendre, bcs={"left": {"D": 0}, "right": {"D": 1}})
    V = D if dims == 1 else TensorProduct(D, Legendre(6))
    with pytest.raises(ValueError, match="get_orthogonal"):
        project(V.system.base_scalars()[0], V)
    with pytest.raises(TypeError, match="get_orthogonal"):
        V.forward(jnp.zeros(V.num_quad_points))


def test_project_in_cartesian_coordinates_of_a_curvilinear_system() -> None:
    theta, r = sp.symbols("theta r", real=True, positive=True)
    P = get_CoordSys("P", sp.Lambda((theta, r), (r * sp.cos(theta), r * sp.sin(theta))))
    T = TensorProduct(
        FunctionSpace(6, Legendre, domain=(0, sp.pi / 2)),
        FunctionSpace(6, Legendre, domain=(1, 2)),
        system=P,
    )
    x, y = P.position_vector()
    got = project(P.x**2 * P.y, T)
    assert jnp.allclose(got, project(x**2 * y, T), atol=ulp(100))
    assert jnp.allclose(cast(Array, JAXFunction(P.x**2 * P.y, T).array), got)


def test_inner_merges_terms_that_share_factors():
    D = FunctionSpace(8, Legendre, bcs={"left": {"D": 0}, "right": {"D": 0}})
    T = TensorProduct(D, D)
    u, v = TrialFunction(T), TestFunction(T)
    x, y = T.system.base_scalars()
    # B⊗D + 2 B⊗B is the single term B⊗(D + 2B).
    A = inner((u.diff(y) + 2 * u) * v, sparse=True)
    assert isinstance(A, TPMatrix)
    parts = [cast(TPMatrix, inner(f * v, sparse=True)) for f in (u.diff(y), 2 * u)]
    assert jnp.allclose(A.todense(), (parts[0] + parts[1]).todense())
    # Helmholtz: K⊗M + M⊗K + c M⊗M has only two separate terms.
    H = inner((-Div(Grad(u)) + 3 * u) * v, sparse=True)
    assert isinstance(H, TPMatrices) and len(H) == 2


@pytest.mark.parametrize("shared", ["x", "y"])
def test_inner_assembles_each_shared_factor_once(
    shared: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two terms sharing their factor along one axis assemble it once, with the
    scalar coefficient of each term still applied."""
    inner_module = importlib.import_module("jaxfun.galerkin.inner")
    original = inner_module.inner_bilinear
    calls: list[sp.Expr] = []

    def counting(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(inner_module, "inner_bilinear", counting)
    V = Legendre(5)
    T = TensorProduct(V, V)
    x, y = T.system.base_scalars()
    s = y if shared == "x" else x  # the varying factor lives on the other axis
    v, u = TestFunction(T), TrialFunction(T)
    A = cast(TPMatrices, inner(v * u * (3 + 2 * s), kind="bilinear"))
    assert len(calls) == 3  # the shared factor once, plus one per varying factor

    terms = [inner(3 * v * u, kind="bilinear"), inner(2 * s * v * u, kind="bilinear")]
    expected = sum(cast(TPMatrix, t).todense() for t in terms)
    assert jnp.allclose(A.todense(), expected, atol=ulp(100))


def test_linear_jaxfunction_with_nonseparable_coefficient() -> None:
    """A JAXFunction term whose coefficient does not separate is the matrix of
    the same term with a trial function, applied to the coefficients."""
    T = TensorProduct(Legendre(4), Legendre(4))
    x, y = T.system.base_scalars()
    c = jnp.arange(1.0, 17.0).reshape(4, 4) / 16
    v, u = TestFunction(T), TrialFunction(T)
    b = inner(3 * v * JAXFunction(c, T) / (2 + x * y), kind="linear")
    A = inner(3 * v * u / (2 + x * y), kind="bilinear")
    assert isinstance(b, Array)
    assert jnp.allclose(b, (A.todense() @ c.ravel()).reshape(4, 4), atol=ulp(100))


def test_inner_symbolic_metric_matches_explicit() -> None:
    """A system keeping det(g_ij) as a symbol assembles the same operator."""
    xi, eta = sp.symbols("xi,eta", real=True)
    mapping = sp.Lambda((xi, eta), ((1 + xi) * (7 - eta) / 4, (1 + eta) * (5 - xi) / 4))
    assumptions = (
        sp.Q.positive(xi + 1)
        & sp.Q.positive(1 - xi)
        & sp.Q.positive(eta + 1)
        & sp.Q.positive(1 - eta)
    )
    dense = []
    for name, symbolic in (("IE", False), ("IS", True)):
        C = get_CoordSys(
            name, mapping, assumptions=assumptions, symbolic_metric=symbolic
        )
        bcs = {"left": {"D": 0}, "right": {"D": 0}}
        T = TensorProduct(
            FunctionSpace(4, Legendre, bcs), FunctionSpace(4, Legendre, bcs), system=C
        )
        v, u = TestFunction(T), TrialFunction(T)
        A = cast(TPMatrices, inner(v * Div(Grad(u)) * C.sg**2, sparse=True))
        dense.append(A.todense())
    assert jnp.allclose(dense[0], dense[1], atol=ulp(1000))


def test_fourier_quadrature_conjugates_the_test_function() -> None:
    F = FunctionSpace(6, Fourier)
    x = F.system.base_scalars()[0]
    v, u = TestFunction(F), TrialFunction(F)
    # Quadrature agrees with the precomputed matrix, Nyquist mode k = 3 aside
    A = inner(v * u.diff(x), kind="bilinear").todense()
    B = inner(v * u.diff(x), use_precomputed_matrices=False, kind="bilinear").todense()
    keep = np.array([0, 1, 2, 4, 5])
    assert jnp.allclose(A[keep][:, keep], B[keep][:, keep], atol=ulp(100))
    # A variable coefficient applied to an odd function: (sin cos, v)
    c = JAXFunction(sp.cos(x), F).array
    assert isinstance(c, Array)
    S = inner(v * sp.sin(x) * u, kind="bilinear").todense()
    b = inner(v * sp.sin(x) * sp.cos(x), kind="linear")
    assert isinstance(b, Array)
    assert jnp.allclose(S @ c, b, atol=ulp(1000))
