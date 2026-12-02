"""Forward/backward transform tests for TensorProductSpace with 2 local devices.

Exercises the SPMD code paths (sharded forward/backward) that activate when
``jax.device_count() > 1``.  Only Chebyshev, Legendre, and Fourier are
included because these are the most relevant bases for the SPMD use-cases.

All tests are marked ``spmd`` and are **skipped by default**.  Run with
``--num-devices=2`` to enable them::

    pytest tests/galerkin/test_forward_backward_spmd.py --num-devices=2
"""

import re

import jax
import jax.numpy as jnp
import pytest
import sympy as sp

from jaxfun.coordinates import R
from jaxfun.galerkin import (
    Chebyshev,
    Fourier,
    FunctionSpace,
    JAXFunction,
    Legendre,
    TensorProduct,
)
from jaxfun.galerkin.inner import project
from jaxfun.sharding import physical_sharding, spectral_sharding
from jaxfun.utils.common import lambdify, ulp

pytestmark = pytest.mark.spmd

if jax.device_count() not in (1, 2, 4):
    pytest.skip("SPMD tests require 1, 2 or 4 devices", allow_module_level=True)

# ---------------------------------------------------------------------------
# 2-D
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "space0, space1",
    [
        (Chebyshev.Chebyshev, Chebyshev.Chebyshev),
        (Legendre.Legendre, Legendre.Legendre),
        (Fourier.Fourier, Fourier.Fourier),
        (Fourier.Fourier, Chebyshev.Chebyshev),
        (Fourier.Fourier, Legendre.Legendre),
    ],
    ids=["ChexChe", "LegxLeg", "FxF", "FxChe", "FxLeg"],
)
def test_forward_backward_2d_spmd(space0, space1) -> None:
    T = TensorProduct(space0(8), space1(8))
    x, y = T.system.base_scalars()
    ue = project(sp.sin(x) * sp.sin(y), T)
    uj = T.backward(ue)
    uh = T.forward(uj)
    assert jnp.linalg.norm(uh - ue) < ulp(100)


@pytest.mark.parametrize(
    "space0, space1",
    [
        (Chebyshev.Chebyshev, Chebyshev.Chebyshev),
        (Legendre.Legendre, Legendre.Legendre),
        (Fourier.Fourier, Fourier.Fourier),
        (Fourier.Fourier, Chebyshev.Chebyshev),
        (Fourier.Fourier, Legendre.Legendre),
    ],
    ids=["ChexChe", "LegxLeg", "FxF", "FxChe", "FxLeg"],
)
def test_scalar_product_2d_spmd(space0, space1) -> None:
    T = TensorProduct(space0(8), space1(8))
    u = jax.device_put(jnp.ones(T.shape), physical_sharding)
    uh = T.scalar_product(u)
    assert uh.sharding == spectral_sharding


# ---------------------------------------------------------------------------
# 3-D
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "space0, space1, space2",
    [
        (Chebyshev.Chebyshev, Chebyshev.Chebyshev, Chebyshev.Chebyshev),
        (Fourier.Fourier, Chebyshev.Chebyshev, Legendre.Legendre),
        (Fourier.Fourier, Fourier.Fourier, Legendre.Legendre),
    ],
    ids=["ChexChexChe", "FxChexLeg", "FxFxLeg"],
)
def test_forward_backward_3d_spmd(space0, space1, space2) -> None:
    T = TensorProduct(space0(8), space1(8), space2(8))
    x, y, z = T.system.base_scalars()
    ue = project(sp.cos(x) * sp.sin(y) * sp.cos(z), T)
    uj = T.backward(ue)
    uh = T.forward(uj)
    assert jnp.linalg.norm(uh - ue) < ulp(100)


@pytest.mark.parametrize(
    "space0, space1, space2",
    [
        (Chebyshev.Chebyshev, Chebyshev.Chebyshev, Chebyshev.Chebyshev),
        (Fourier.Fourier, Chebyshev.Chebyshev, Legendre.Legendre),
        (Fourier.Fourier, Fourier.Fourier, Legendre.Legendre),
    ],
    ids=["ChexChexChe", "FxChexLeg", "FxFxLeg"],
)
def test_scalar_product_3d_spmd(space0, space1, space2) -> None:
    T = TensorProduct(space0(8), space1(8), space2(8))
    u = jax.device_put(jnp.ones(T.shape), physical_sharding)
    uh = T.scalar_product(u)
    assert uh.sharding == spectral_sharding


@pytest.mark.parametrize("domain", [(-1, 1), (0, 2), (-2, 2)])
def test_backward_primitive_tps_2d(domain):
    N = 16
    D = FunctionSpace(N, Legendre.Legendre, domain=domain)
    T = TensorProduct(D, D)
    x, y = T.system.base_scalars()
    f = sp.sin(x) * sp.cos(y)
    uf = JAXFunction(f, T)
    du = JAXFunction(sp.diff(f, x, y), T)
    df = T.backward_primitive(uf.get_array(), (1, 1))
    error = jnp.linalg.norm(df - du.backward())

    assert error < jnp.sqrt(ulp(100))
    if jax.config.jax_enable_x64:
        du = JAXFunction(sp.diff(f, x, 2, y, 1), T)
        df = T.backward_primitive(uf.get_array(), (2, 1))
        error = jnp.linalg.norm(df - du.backward())
        assert error < jnp.sqrt(ulp(100)), error


@pytest.mark.parametrize("domain", [(-1, 1), (0, 2), (-2, 2)])
def test_backward_primitive_tps_3d(domain):
    if jax.config.jax_enable_x64:
        N = 16
        D = FunctionSpace(N, Legendre.Legendre, domain=domain)
        T = TensorProduct(D, D, D)
        x, y, z = T.system.base_scalars()
        f = sp.sin(x) * sp.cos(y) * sp.sin(z)
        uf = JAXFunction(f, T)
        du = JAXFunction(sp.diff(f, x, y, z), T)
        df = T.backward_primitive(uf.get_array(), (1, 1, 1))
        error = jnp.linalg.norm(df - du.backward())

        assert error < jnp.sqrt(ulp(100))
        du = JAXFunction(sp.diff(f, x, 2, y, 1, z, 1), T)
        df = T.backward_primitive(uf.get_array(), (2, 1, 1))
        error = jnp.linalg.norm(df - du.backward())
        assert error < jnp.sqrt(ulp(100)), error


def test_cached_basis_survives_shard_map() -> None:
    """A cached array must not carry the shard_map mesh out with it.

    `cache_static` evaluates eagerly, so a value first computed inside a
    `shard_map` would otherwise be tagged with that mesh (`axis_types=Manual`)
    and clash with ordinary arrays everywhere it was reused afterwards.
    """
    N = 8
    F = FunctionSpace(N, Fourier.Fourier, name="F")
    D = FunctionSpace(N, Legendre.Legendre, {"left": {"D": 0}, "right": {"D": 0}})
    T = TensorProduct(F, D, name="T")
    x, y = T.system.base_scalars()
    uh = project(sp.sin(x) * (1 - y**2), T)

    # Sharded, so the transform goes through shard_map and populates the caches
    # for the padded point count from inside it.
    pad = (2 * N, 2 * N)
    uj = T.backward(jax.device_put(uh, spectral_sharding), N=pad)

    # Now reuse the same cached quadrature points outside the shard_map, and mix
    # the two. Before the fix this raised "Mesh for all inputs should be equal".
    xj = T.mesh(N=pad, broadcast=True)
    ue = lambdify((x, y), sp.sin(x) * (1 - y**2))(*xj)
    assert jnp.linalg.norm(uj.real - ue) < ulp(100)


def test_lazy_mass_matrix_survives_shard_map() -> None:
    """A composite space builds its mass matrix on first use, here inside the
    sharded forward's `shard_map`, and must not keep that map's mesh."""
    N = 8
    F = FunctionSpace(N, Fourier.Fourier, name="F")
    D = FunctionSpace(N, Chebyshev.Chebyshev, {"left": {"D": 0}, "right": {"D": 0}})
    # `project` transforms forward too, so it gets its own copies of F and D.
    T0 = TensorProduct(F, D, name="T0")
    x, y = T0.system.base_scalars()
    uh = project(sp.sin(x) * (1 - y**2), T0)
    T = TensorProduct(F, D, name="T")
    D = T.basespaces[1]
    assert "_mass_matrix" not in D.__dict__

    uj = jax.device_put(T.backward(uh), physical_sharding)
    assert jnp.linalg.norm(T.forward(uj) - uh) < ulp(100)
    assert "_mass_matrix" in D.__dict__

    # Mixed with a sharded array outside the shard_map. Built with the manual
    # mesh, this raised "Mesh for all inputs should be equal".
    scaled = jax.jit(lambda u: u * D.mass_matrix().data.sum())(uj)
    assert jnp.isfinite(scaled).all()


def _batch_case(N: int = 8, bcs: bool = False) -> tuple:
    """A sharded coefficient array and the space it belongs to.

    Without `bcs` every extent is `N`, so the sharded path applies at any device
    count that divides it. Two Dirichlet conditions make the polynomial axis
    carry `N - 2` coefficients against `N` quadrature points, and `_use_spmd`
    wants both divisible -- which only ever holds for two devices. That case is
    worth transforming anyway; it just may take the local path.
    """
    F = FunctionSpace(N, Fourier.Fourier, name="F")
    D_bcs = {"left": {"D": 0}, "right": {"D": 0}} if bcs else None
    D = FunctionSpace(N, Legendre.Legendre, bcs=D_bcs, name="D")
    T = TensorProduct(F, D, name="T")
    x, y = T.system.base_scalars()
    uh = jax.device_put(project(sp.sin(x) * (1 - y**2), T), spectral_sharding)
    return T, uh


@pytest.mark.parametrize("bcs", (False, True), ids=["orthogonal", "composite"])
@pytest.mark.parametrize(
    "method", ("backward", "backward_primitive", "forward", "scalar_product")
)
def test_batch_matches_one_at_a_time_sharded(method: str, bcs: bool) -> None:
    """A batched transform of sharded input must equal the per-field result.

    The batch axis rides along replicated while the space axes keep their
    sharding, so batching changes only how the arithmetic is issued -- exactly
    the guarantee the unsharded batch already makes.
    """
    T, uh = _batch_case(bcs=bcs)
    spectral = method.startswith("backward")
    arg = uh if spectral else jax.device_put(T.backward(uh), physical_sharding)
    kwargs = {"k": (1, 0)} if method == "backward_primitive" else {}

    fields = jnp.stack([arg, 2.0 * arg, -arg])
    batched = getattr(T, method + "_batch")(fields, **kwargs)
    one_at_a_time = jnp.stack(
        [getattr(T, method)(fields[i], **kwargs) for i in range(fields.shape[0])]
    )
    assert batched.shape == one_at_a_time.shape
    assert jnp.linalg.norm(batched - one_at_a_time) < ulp(100)


def _batch_case_3d(N: int = 8) -> tuple:
    """A sharded rank-3 coefficient array: two Fourier axes and one polynomial.

    The batched transforms carry one extra axis, so a three-dimensional space
    puts them at rank 4 -- which nothing else in the suite does, every other
    batch case here being a rank-2 space. It is the shape a channel solver
    works in, and the documented fallback for `KMM3D`
    (examples/navierstokes/3D/ChannelFlow3D.py), which hand-writes the same
    three transforms to form its vorticity between them.

    Every extent is `N`, so both conditions `_use_spmd` applies in 3D hold at
    any device count that divides it: the leading axis on the way out, and the
    *middle* axis's quadrature count on the way in.
    """
    F0 = FunctionSpace(N, Fourier.Fourier, name="F0")
    F1 = FunctionSpace(N, Fourier.Fourier, name="F1")
    D = FunctionSpace(N, Legendre.Legendre, name="D")
    T = TensorProduct(F0, F1, D, name="T3")
    x, y, z = T.system.base_scalars()
    uh = jax.device_put(
        project(sp.sin(x) * sp.cos(y) * (1 - z**2), T), spectral_sharding
    )
    return T, uh


@pytest.mark.parametrize(
    "method", ("backward", "backward_primitive", "forward", "scalar_product")
)
def test_batch_matches_one_at_a_time_sharded_3d(method: str) -> None:
    """The rank-4 batched transforms agree with the per-field ones."""
    T, uh = _batch_case_3d()
    spectral = method.startswith("backward")
    arg = uh if spectral else jax.device_put(T.backward(uh), physical_sharding)
    kwargs = {"k": (1, 0, 1)} if method == "backward_primitive" else {}

    fields = jnp.stack([arg, 2.0 * arg, -arg])
    batched = getattr(T, method + "_batch")(fields, **kwargs)
    one_at_a_time = jnp.stack(
        [getattr(T, method)(fields[i], **kwargs) for i in range(fields.shape[0])]
    )
    assert batched.shape == one_at_a_time.shape
    assert jnp.linalg.norm(batched - one_at_a_time) < ulp(100)


def _split_axes(x) -> tuple[int, ...]:
    """The axes of `x` that are actually spread over the mesh.

    Read off the spec rather than compared to one: JAX drops trailing `None`s,
    so `P(None, "k")` and `P(None, "k", None)` are the same placement of a
    rank-3 array and only one of them is what comes back.
    """
    return tuple(ax for ax, part in enumerate(x.sharding.spec) if part is not None)


def test_batch_transposes_the_sharding() -> None:
    """The batch axis stays whole; the space axes swap which one is split."""
    T, uh = _batch_case()
    assert T._use_spmd(T._spectral_sharding, uh.shape, T.num_quad_points)
    fields = jnp.stack([uh, uh])

    uj = T.backward_batch(fields)
    assert _split_axes(uj) == (2,)  # physical: last space axis

    back = T.forward_batch(uj)
    assert _split_axes(back) == (1,)  # spectral: first space axis, never the batch
    assert jnp.linalg.norm(back - fields) < ulp(100)


def test_batch_communicates_once_for_the_whole_batch() -> None:
    """One `all_to_all` per batched transform, not one per field, and no gather.

    A gather on the split axis would mean the fields are not distributed at all,
    which is the failure the histogram catches and a correctness check does not.
    """
    T, uh = _batch_case()
    assert T._use_spmd(T._spectral_sharding, uh.shape, T.num_quad_points)
    fields = jnp.stack([uh, uh, uh])
    hlo = jax.jit(T.backward_batch).lower(fields).compile().as_text()
    assert isinstance(hlo, str), hlo
    assert len(re.findall(r"\ball-to-all\(", hlo)) == 1, hlo
    assert "all-gather(" not in hlo


def _direct_sum_batch_case(N: int = 8, transient: bool = False) -> tuple:
    """A sharded batch of fields on a space with inhomogeneous boundary values.

    Unlike `_batch_case(bcs=True)`, the device count does not have to be 2: the
    array that reaches the transform has already been mapped to the orthogonal
    basis, so it carries `N` coefficients rather than the `N - 2` a composite
    stores, and both of `_use_spmd`'s divisibility conditions hold at any count
    that divides `N`.
    """
    F = FunctionSpace(N, Fourier.Fourier, name="F")
    right = sp.exp(-R(2).base_time()) if transient else 0
    Tb = FunctionSpace(N, Legendre.Legendre, {"left": {"D": 1}, "right": {"D": right}})
    VT = TensorProduct(F, Tb, name="VT")
    x, y = VT.system.base_scalars()
    O = VT.get_orthogonal()
    fields = jnp.stack(
        [
            jax.device_put(VT.from_orthogonal(project(f, O)), spectral_sharding)
            for f in (sp.sin(x) * (1 - y**2), sp.cos(x) * y, sp.sin(2 * x) * y**2)
        ]
    )
    return VT, fields


@pytest.mark.parametrize(
    "method", ("backward", "backward_primitive", "from_orthogonal")
)
def test_direct_sum_batch_matches_one_at_a_time_sharded(method: str) -> None:
    """A sharded batch on a direct sum must equal the per-field result.

    The boundary lifting is what used to keep a direct sum out of the batched
    path entirely; it is now added to the batch and the transform handed to the
    orthogonal space, so the answer must not depend on which one is used.
    """
    VT, fields = _direct_sum_batch_case()
    if method == "from_orthogonal":
        fields = VT.to_orthogonal_batch(fields)
    kwargs = {"k": (1, 0)} if method == "backward_primitive" else {}

    batched = getattr(VT, method + "_batch")(fields, **kwargs)
    one_at_a_time = jnp.stack(
        [getattr(VT, method)(fields[i], **kwargs) for i in range(fields.shape[0])]
    )
    assert batched.shape == one_at_a_time.shape
    assert jnp.linalg.norm(batched - one_at_a_time) < ulp(100)


def test_direct_sum_batch_transposes_the_sharding() -> None:
    """The batch axis stays whole on a direct sum too, and the round trip holds."""
    VT, fields = _direct_sum_batch_case()
    uj = VT.backward_batch(fields)
    assert _split_axes(uj) == (2,)  # physical: last space axis

    back = VT.from_orthogonal_batch(VT.get_orthogonal().forward_batch(uj))
    assert _split_axes(back) == (1,)  # spectral: first space axis, never the batch
    assert jnp.linalg.norm(back - fields) < ulp(100)


def test_direct_sum_batch_communicates_once() -> None:
    """The lifting rides along without a collective of its own.

    A steady lifting is one array for the whole batch, broadcast over the
    replicated batch axis, so it must not add a gather to the single
    `all_to_all` the transform already costs.
    """
    VT, fields = _direct_sum_batch_case()
    hlo = jax.jit(VT.backward_batch).lower(fields).compile().as_text()
    assert hlo is not None
    assert len(re.findall(r"\ball-to-all\(", hlo)) == 1, hlo
    assert "all-gather(" not in hlo


def test_direct_sum_batch_transient_sharded() -> None:
    """A moving boundary value gets one lifting per field, under sharding too."""
    VT, fields = _direct_sum_batch_case(transient=True)
    ts = jnp.linspace(0.0, 1.0, fields.shape[0])

    batched = VT.backward_batch(fields, t=ts)
    one_at_a_time = jnp.stack(
        [VT.backward(fields[i], t=ts[i]) for i in range(fields.shape[0])]
    )
    assert jnp.linalg.norm(batched - one_at_a_time) < ulp(100)

    # The times are what make the fields differ, so omitting them is an error
    # rather than a default -- every field would be lifted at build time.
    with pytest.raises(ValueError, match="one time per field"):
        VT.backward_batch(fields)
