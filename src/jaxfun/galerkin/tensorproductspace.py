from __future__ import annotations

import copy
import itertools
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, NoReturn, cast

import jax
import jax.core
import jax.numpy as jnp
import sympy as sp
from jax import Array, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P
from jax.typing import DTypeLike

from jaxfun.coordinates import CartCoordSys, CoordSys, R
from jaxfun.sharding import (
    _apply_separable_spmd_shard_map,
    _build_local_apply_fn,
    batched_physical_sharding,
    batched_spectral_sharding,
    physical_sharding,
    place,
    spectral_sharding,
)
from jaxfun.typing import ArrayFun, MeshKind, RankTag, TauBasis, TestSpaceKind
from jaxfun.utils.common import jit_method, lambdify

from .composite import (
    BCGeneric,
    BoundaryConditions,
    Composite,
    DirectSum,
    _compose_name,
    _lambdify_bnd_vals,
    _name_is_composed,
    _refuse_forward,
    values_dtype,
)
from .orthogonal import OrthogonalSpace

tensor_product_symbol = "\u2297"
multiplication_sign = "\u00d7"

if TYPE_CHECKING:
    from jaxfun.galerkin import CartesianTensorProductSpace
    from jaxfun.galerkin.cartesianproductspace import CartesianBaseSpace
    from jaxfun.typing import ScalarSpaceType


def _derived_name(
    space: TensorProductSpace | CartesianBaseSpace, suffix: str = ""
) -> str | None:
    """Return the name of a space derived from `space`, or None to compose one."""
    # A name that is only the composition describes the factors rather than
    # labels the space, so a space derived from it composes its own.
    return None if _name_is_composed(space) else space.name + suffix


IndivisibleError = ValueError

# Sentinel restricting TensorProductSpace/DirectSumTPS creation to the
# TensorProduct() factory (and this module's own derived-space helpers) \u2014
# a tensor product space should only ever result from the tensor product
# operation, not be assembled by hand.
_tensorproduct_token = object()


def _cheapest_first(
    shape: tuple[int, ...], sizes: tuple[int, ...], last: int | None = None
) -> tuple[int, ...]:
    """Return the axes of a separable transform ordered cheapest-first.

    Each axis maps ``shape[ax]`` points to ``sizes[ax]``, and applying one costs
    the work along it times the *current* extent of every other axis. The axes
    commute, so doing the ones that shrink the array before the ones that grow it
    is the same arithmetic on smaller operands.

    It matters whenever the padding is not uniform. With the 3/2 rule along
    Fourier and none along the polynomial direction, evaluating the polynomial
    direction first runs its (dense, and by far the more expensive) matrix
    product on 2/3 as many rows.

    Args:
        shape: Current extent of each axis.
        sizes: Extent each axis is transformed to.
        last: Axis forced to the end regardless of cost. The axes only commute
            while every one of them is complex-linear, which a half-spectrum
            axis is not: its `irfft` returns a real array, so running it before
            the other axes have been transformed discards the imaginary parts
            still carrying their information. The result is silently wrong
            rather than an error, so the pin is not an optimisation.
    """
    order = sorted(range(len(sizes)), key=lambda ax: sizes[ax] / shape[ax])
    if last is not None:
        order = [ax for ax in order if ax != last] + [last]
    return tuple(order)


def _validate_hermitian_axis(
    basespaces: Sequence[OrthogonalSpace | DirectSum],
) -> int | None:
    """Return the index of the half-spectrum axis, checking there is at most one.

    A real field's spectrum is Hermitian under a *joint* reflection of every
    axis, `c[-k, -l] = conj(c[k, l])`, which pairs half the coefficients with
    the other half and lets exactly one axis be stored half. Halving two would
    keep one quadrant of four and drop two that nothing determines.

    The axis is additionally required to be the first, which is what both
    orderings assume: the forward transform runs in axis order and the real
    `rfft` has to consume the array while it is still real, and the sharded
    paths transform the unsharded axes first, `physical_sharding` splitting
    axis 1 and `spectral_sharding` axis 0.
    """
    axes = [i for i, space in enumerate(basespaces) if space.is_hermitian_half]
    if not axes:
        return None
    if len(axes) > 1:
        names = ", ".join(basespaces[i].name for i in axes)
        raise ValueError(
            f"at most one axis may store half a Hermitian spectrum, got {len(axes)} "
            f"({names}). A real field's spectrum is Hermitian under a joint "
            "reflection of all axes, so halving one axis already uses up the "
            "symmetry; halving a second would drop coefficients nothing "
            "determines. Keep one and make the rest ordinary Fourier spaces."
        )
    if axes[0] != 0:
        raise ValueError(
            f"a half-spectrum axis must be the first axis, but "
            f"{basespaces[axes[0]].name} is axis {axes[0]}. The forward transform "
            "has to reach it while the "
            "array is still real, and the sharded paths assume the same order. "
            "Put it first in the tensor product."
        )
    return 0


class DirectInstantiationWarning(UserWarning):
    """Raised when a product space is instantiated directly, bypassing its factory."""


class TensorProductSpace:
    """d-dimensional tensor product of 1D BaseSpace instances.

    Provides:
        * Logical / Cartesian mesh generation
        * Forward / backward spectral transforms (dimension-wise vmap)
        * Series evaluation on tensor-product meshes or scattered points
        * Support for heterogeneous underlying bases (Fourier / polynomial)
        * Automatic mapping between true and reference domains per axis

    Boundary condition handling:
        Each 1D factor may itself be a Composite/DirectSum (BC aware). This
        class itself stays agnostic; non-homogeneous BC logic is handled by
        DirectSumTPS wrapper.

    Attributes:
        basespaces: Ordered list of 1D BaseSpace objects.
        system: Coordinate system (created if None).
        composition: Pretty tensor product name (e.g. "V0⊗V1").
        name: User label; defaults to `composition`.

    Notes:
        Returned coefficient/tensor shapes follow the ordering of
        basespaces. Methods vectorize over trailing axes with vmap.
    """

    is_transient = False

    def __init__(
        self,
        basespaces: Sequence[OrthogonalSpace],
        system: CoordSys | None = None,
        name: str | None = None,
        leaf: CartesianTensorProductSpace | None = None,
        global_index: int = 0,
        *,
        _token: object = None,
    ) -> None:
        if _token is not _tensorproduct_token:
            warnings.warn(
                "TensorProductSpace should be created via TensorProduct(), "
                "not instantiated directly — a tensor product space is normally "
                "the result of the tensor product operation.",
                DirectInstantiationWarning,
                stacklevel=2,
            )
        self.system: CoordSys = R(len(basespaces)) if system is None else system
        self.basespaces: list[OrthogonalSpace] = list(basespaces)
        self._hermitian_axis = _validate_hermitian_axis(self.basespaces)
        self.composition = _compose_name(tensor_product_symbol, basespaces)
        self.name = name if name is not None else self.composition
        self._spectral_sharding = spectral_sharding if len(jax.devices()) > 1 else None
        self._physical_sharding = physical_sharding if len(jax.devices()) > 1 else None
        self._spmd_local_fn_cache: dict = {}
        self.global_index = global_index
        self.leaf = leaf

    def __len__(self) -> int:
        """Return number of spatial dimensions."""
        return len(self.basespaces)

    def __iter__(self) -> Iterator[OrthogonalSpace]:
        """Iterate over factor spaces."""
        return iter(self.basespaces)

    def __getitem__(self, i: int) -> OrthogonalSpace:
        """Return i-th factor space."""
        return self.basespaces[i]

    @property
    def ndim(self) -> int:
        """Return number of spatial dimensions."""
        return len(self)

    @property
    def rank(self) -> RankTag:
        """Return tensor rank (0 for scalar-valued space)."""
        return RankTag.SCALAR

    @property
    def is_homogeneous(self) -> bool:
        """Return True if no axis carries inhomogeneous boundary data."""
        return all(space.is_homogeneous for space in self.basespaces)

    @property
    def is_orthogonal(self) -> bool:
        """Return True if underlying bases are all orthogonal."""
        return all(space.is_orthogonal for space in self.basespaces)

    @property
    def hermitian_axis(self) -> int | None:
        """Return the axis storing half of a Hermitian spectrum, or None.

        At most one axis may store half, and it has to be the first -- see the
        check in `__init__`. The index matters because the axes of a separable
        transform stop commuting once one of them is a half spectrum, so both
        the forward and the backward orderings have to place it.
        """
        return self._hermitian_axis

    @property
    def is_hermitian_half(self) -> bool:
        """Return True if an axis stores only half of a Hermitian spectrum.

        One such axis is enough to make the whole field real and its
        reconstruction real-linear: the dropped coefficients are the conjugates
        of kept ones under a *joint* reflection of every axis, so folding them
        back weights that axis alone and the result's real part is the field.
        """
        return self._hermitian_axis is not None

    @property
    def shape(self) -> tuple[int, ...]:
        """Return physical-space shape (number of quadrature points per axis)."""
        return tuple(space.num_quad_points for space in self.basespaces)

    @property
    def dim(self) -> int:
        """Return the dimension of the space, the number of basis functions."""
        return int(
            jnp.prod(
                jnp.array([space.dim for space in self.basespaces], dtype=int),
                dtype=int,
            )
        )

    @property
    def num_dofs(self) -> tuple[int, ...]:
        """Return the number of unknown coefficients per axis."""
        return tuple(space.num_dofs for space in self.basespaces)

    @property
    def num_quad_points(self) -> tuple[int, ...]:
        """Return tuple of quadrature points per axis."""
        return tuple(space.num_quad_points for space in self.basespaces)

    def mesh(
        self,
        kind: MeshKind | str = MeshKind.QUADRATURE,
        N: tuple[int | None, ...] | None = None,
        broadcast: bool = True,
    ) -> tuple[Array, ...]:
        """Return tensor mesh (as tuple of arrays) in true domain.

        Args:
            kind: Mesh type for backward evaluation (MeshKind.QUADRATURE or
            MeshKind.UNIFORM).
            N: Optional per-axis counts (defaults each to space.num_quad_points).
            broadcast: If True broadcast each axis array to nd-grid shape.

        Returns:
            Tuple (X0, X1, ...) each either 1D or broadcasted.
        """
        mesh = []
        N = tuple(
            self.basespaces[ax].num_quad_points if N is None else N[ax]
            for ax in range(len(self))
        )
        for ax, space in enumerate(self.basespaces):
            X = space.mesh(kind, N[ax])
            mesh.append(self.broadcast_to_ndims(X, ax) if broadcast else X)
        return tuple(mesh)

    def weights(
        self,
        kind: MeshKind | str = MeshKind.QUADRATURE,
        N: tuple[int | None, ...] | None = None,
        broadcast: bool = True,
    ) -> tuple[Array, ...]:
        """Return tensor weights (as tuple of arrays).

        Args:
            kind: Mesh type for backward evaluation (MeshKind.QUADRATURE or
            MeshKind.UNIFORM).
            N: Optional per-axis counts (defaults each to space.num_quad_points).
            broadcast: If True broadcast each axis array to nd-grid shape.

        Returns:
            Tuple (W0, W1, ...) each either 1D or broadcasted.
        """
        weights = []
        kind = MeshKind(kind)
        N = tuple(
            self.basespaces[ax].num_quad_points if N is None else N[ax]
            for ax in range(len(self))
        )
        for ax, space in enumerate(self.basespaces):
            n_ax = space.num_quad_points if N[ax] is None else cast(int, N[ax])
            if kind == MeshKind.QUADRATURE:
                X = space.quad_points_and_weights(n_ax)[1]
            else:
                X = jnp.ones(n_ax)
            weights.append(self.broadcast_to_ndims(X, ax) if broadcast else X)
        return tuple(weights)

    def flatmesh(
        self,
        kind: MeshKind | str = MeshKind.QUADRATURE,
        N: tuple[int | None, ...] | None = None,
    ) -> Array:
        """Return flattened list of all coordinate tuples.

        Args:
            kind: Sampling kind.
            N: Optional per-axis counts.

        Returns:
            Array (M,) with the per-point weight (the product of per-axis weights).
        """
        mesh = self.mesh(kind, N, broadcast=False)
        return jnp.array(
            list(itertools.product(*[m.flatten() for m in mesh])), dtype=mesh[0].dtype
        )

    def flatweights(
        self,
        kind: MeshKind | str = MeshKind.QUADRATURE,
        N: tuple[int | None, ...] | None = None,
    ) -> Array:
        """Return flattened quadrature weights for the tensor-product grid.

        Args:
            kind: Sampling kind.
            N: Optional per-axis counts.

        Returns:
            Array (M,) with Cartesian products of weights.
        """
        weights = self.weights(kind, N, broadcast=False)
        return jnp.prod(
            jnp.array(
                list(itertools.product(*[m.flatten() for m in weights])),
                dtype=weights[0].dtype,
            ),
            axis=-1,
        )

    def cartesian_mesh(
        self,
        kind: MeshKind | str = MeshKind.QUADRATURE,
        N: tuple[int | None, ...] | None = None,
    ) -> tuple[Array, ...]:
        """Return mapped Cartesian mesh (position vector evaluation)."""
        rv = self.system.position_vector(False)
        assert isinstance(rv, sp.Tuple)
        x = self.system.base_scalars()
        xj = self.mesh(kind, N, True)
        mesh = []
        for r in rv:
            mesh.append(lambdify(x, r.doit(), modules="jax")(*xj))
        return tuple(mesh)

    def broadcast_to_ndims(self, x: Array, axis: int = 0) -> Array:
        """Return 1D array x expanded to full tensor-product shape."""
        s = [jnp.newaxis] * len(self)
        s[axis] = slice(None)
        return x[tuple(s)]

    def map_expr_true_domain(self, u: sp.Expr) -> sp.Expr:
        """Map reference variables in expression u to true domain coords."""
        for space in self.basespaces:
            u = space.map_expr_true_domain(u)
        return u

    def map_expr_reference_domain(self, u: sp.Expr) -> sp.Expr:
        """Map true domain variables in expression u to reference coords."""
        for space in self.basespaces:
            u = space.map_expr_reference_domain(u)
        return u

    def _resolve_quad_points(self, N: tuple[int | None, ...] | None) -> tuple[int, ...]:
        """Resolve the per-axis quadrature counts a transform was asked for.

        `None` means "that axis's default", and it may appear either as the whole
        argument or as a single entry of it. Both are filled in here rather than
        left to the 1-D transforms, because the result is what the cache key and
        the axis ordering are built from, and neither can work with a `None`.

        Args:
            N: Per-axis counts, any of which may be None, or None for all of them.

        Returns:
            One int per axis.
        """
        resolved: list[int] = []
        for ax in range(len(self)):
            n = None if N is None else N[ax]
            resolved.append(self.basespaces[ax].num_quad_points if n is None else n)
        return tuple(resolved)

    def evaluate_mesh(
        self,
        c: Array,
        kind: MeshKind | str = MeshKind.QUADRATURE,
        N: tuple[int | None, ...] | None = None,
    ) -> Array:
        """Evaluate expansion on tensor-product mesh.

        Args:
            c: Coefficient array
            kind: Mesh type for backward evaluation (MeshKind.QUADRATURE or
                MeshKind.UNIFORM).
            N: Optional per-axis counts (defaults each to space.num_quad_points).

        Returns:
            Array of evaluated field values with broadcast shape.
        """
        kind = MeshKind(kind)
        nq = self._resolve_quad_points(N)
        cache_key = ("evaluate_mesh", kind, nq)
        if cache_key not in self._spmd_local_fn_cache:
            self._spmd_local_fn_cache[cache_key] = tuple(
                _build_local_apply_fn(
                    len(self),
                    ax,
                    partial(self.basespaces[ax].evaluate_mesh, kind=kind, N=nq[ax]),
                )
                for ax in range(len(self))
            )
        fns = self._spmd_local_fn_cache[cache_key]
        if self._use_spmd(self._spectral_sharding, c.shape, nq):
            # Orders the axes itself, so `fns` stays indexed by axis.
            return _apply_separable_spmd_shard_map(
                c, fns, spectral_sharding, self._spmd_local_fn_cache
            )
        for ax in _cheapest_first(c.shape, nq, self.hermitian_axis):
            c = fns[ax](c)
        return c

    @jit_method
    def _evaluate_single_device(self, x: Array, c: Array) -> Array:
        """Evaluate expansion at scattered points — single-device path."""
        dim = len(self)
        T = self.basespaces
        C = [
            T[i].eval_reconstruction(T[i].map_reference_domain(x[..., i]))
            for i in range(dim)
        ]
        path = "...i,...j,ij" if dim == 2 else "...i,...j,...k,ijk"
        z = jnp.einsum(path, *C, c)
        return z.real if self.is_hermitian_half else z

    def evaluate(self, x: Array, c: Array) -> Array:
        """Evaluate expansion at scattered points.

        Args:
            x: Stacked coordinate array, shape (n_pts, d).
            c: Coefficient tensor

        Returns:
            Scalar or (n_pts,) array of evaluated values.
        """
        if self._use_spmd(self._spectral_sharding, c.shape):
            dim = len(self)
            T = self.basespaces

            C = [
                T[i].eval_reconstruction(T[i].map_reference_domain(x[:, i]))
                for i in range(dim)
            ]

            cache_key = ("evaluate_spmd",)
            if cache_key not in self._spmd_local_fn_cache:
                dc = "abcdef"[:dim]
                einsum_str = ",".join(f"j{ch}" for ch in dc) + f",{dc}->j"

                c_spec = spectral_sharding.spec
                p_spec = physical_sharding.spec

                def _local_eval(c_loc, C0_loc, *C_rest_loc):
                    return jax.lax.psum(
                        jnp.einsum(einsum_str, C0_loc, *C_rest_loc, c_loc), "k"
                    )

                def _jitted(c, C0, *C_rest):
                    C0_sharded = jax.device_put(C0, physical_sharding)
                    return shard_map(
                        _local_eval,
                        mesh=spectral_sharding.mesh,
                        in_specs=(c_spec, p_spec) + tuple(P() for _ in range(1, dim)),
                        out_specs=P(),
                        check_vma=False,
                    )(c, C0_sharded, *C_rest)

                self._spmd_local_fn_cache[cache_key] = jax.jit(_jitted)

            z = self._spmd_local_fn_cache[cache_key](c, C[0], *C[1:])
            return z.real if self.is_hermitian_half else z

        return self._evaluate_single_device(x, c)

    def get_orthogonal(self) -> TensorProductSpace:
        """Return underlying orthogonal basis instance."""
        if self.is_orthogonal:
            return self
        orthogonal_spaces = [space.get_orthogonal() for space in self.basespaces]
        return TensorProductSpace(
            orthogonal_spaces,
            system=self.system,
            name=_derived_name(self, "_o"),
            _token=_tensorproduct_token,
        )

    def get_testspace(
        self,
        kind: TestSpaceKind | str = TestSpaceKind.GALERKIN,
        name: str | None = None,
        tau_basis: TauBasis | None = None,
        order: int | None = None,
    ) -> TensorProductSpace:
        """Return the tensor product of every axis's test space of `kind`.

        Each axis contributes its own ``get_testspace(kind)``, so an axis with
        no test space of that kind, such as Fourier, contributes itself. Test
        spaces carry no boundary lifting, so the test space of a `DirectSumTPS`
        is homogeneous. It is this space itself when every axis is its own test
        space and no `name` is given.

        Args:
            kind: Test space kind, e.g. ``"G"``, ``"PG"``, ``"GR"`` or ``"tau"``.
            name: Name of the test space; defaults to this space's name, or,
                if that is only its composition, to the composition of the
                test spaces.
            tau_basis: The tau polynomials of the ``"tau"`` test space, given
                to every axis; the axes with boundary conditions use them. See
                `TauRecombined`.
            order: The order of the Petrov-Galerkin test functions, given to
                every axis; by default each axis's number of boundary
                conditions. Axes without such test functions, such as Fourier,
                ignore it.
        """
        spaces = [
            space.get_testspace(kind, tau_basis=tau_basis, order=order)
            for space in self.basespaces
        ]
        if name is None and all(
            s is t for s, t in zip(spaces, self.basespaces, strict=True)
        ):
            return self
        return TensorProduct(
            *spaces,
            system=self.system,
            name=_derived_name(self) if name is None else name,
        )

    def _use_spmd(
        self,
        sharding: NamedSharding | None,
        in_shape: tuple[int, ...],
        out_shape: tuple[int, ...] | None = None,
    ) -> bool:
        """Whether the sharded transform path applies to arrays of these shapes.

        Decided from the shapes, never from an array's placement. Placement is
        not knowable inside `jit`: `Tracer.devices()` raises, and this build of
        JAX does not carry sharding on avals either. Every transform here has to
        be callable from inside a jitted time step -- `BaseIntegrator` takes a
        scalar product of its nonlinear terms at every stage -- so a test that
        only works on concrete arrays makes the whole class unusable there. A
        shape is static under trace and answers the same question.

        Exactly two extents have to divide by the device count, and they are not
        all of them:

        * the axis actually split across devices, for the sharding itself;
        * the axis `lax.all_to_all` splits to transpose that -- `unsharded[0]`,
          at the extent it has *after* the local phase, which is its extent in
          `out_shape`.

        The others are free. A composite polynomial axis with two boundary
        conditions carries `N - 2` coefficients against `N` quadrature points,
        and only the quadrature count is ever split, so `N - 2` may be any
        number at all.

        Failing either one means running locally, which costs the parallelism
        and nothing else -- with one exception. A half spectrum stores
        `N // 2 + 1` coefficients, odd for every power-of-two `N`, and
        `RFourier` pads that up to a multiple of the device count precisely so
        the leading axis can be split. A half-spectrum space whose leading axis
        still does not divide is therefore a request the library was asked to
        satisfy and could not, rather than a size that happens not to suit, so
        that one case raises instead of degrading quietly.

        Both index lists below are non-empty because a tensor product space has
        at least two axes -- `TensorProduct` refuses fewer -- while both
        `spectral_sharding` and `physical_sharding` split exactly one. A rank-1
        space would leave one of them empty and index out of range here, which is
        why the factory rejects it rather than this guarding against it twice.

        Args:
            sharding: `self._spectral_sharding` or `self._physical_sharding` --
                None on a single device, which is the common early exit.
            in_shape: Shape of the array going in, space axes only.
            out_shape: Shape it comes out with, space axes only. Omitted by the
                paths that do not transpose the split, which then constrain only
                the split axis itself.
        """
        if sharding is None:
            return False
        n = len(jax.devices())

        if self.is_hermitian_half and self.num_dofs[0] % n:
            raise IndivisibleError(
                f"{self.name}: the half spectrum stores {self.num_dofs[0]} "
                f"coefficients on its leading axis, which {n} devices cannot "
                "divide, so it cannot be split. `RFourier` pads that count up to "
                "a multiple of the device count by default -- reaching this means "
                "the padding was turned off with `n_extra`, or the space was "
                "built before the other processes' devices were visible."
            )

        spec = sharding.spec
        sharded = [
            ax for ax in range(len(in_shape)) if ax < len(spec) and spec[ax] is not None
        ]
        unsharded = [ax for ax in range(len(in_shape)) if ax not in sharded]
        if in_shape[sharded[0]] % n:
            return False
        return out_shape is None or out_shape[unsharded[0]] % n == 0

    def backward(
        self,
        c: Array,
        N: tuple[int | None, ...] | None = None,
    ) -> Array:
        """Backward transform.

        Args:
            c: Coefficient array.
            N: Optional per-axis counts (defaults each to space.num_quad_points).

        Returns:
            Array of backward transform values on quadrature mesh.

        See `backward_batch` for transforming several coefficient arrays at once.
        """
        nq = self._resolve_quad_points(N)
        if self._use_spmd(self._spectral_sharding, c.shape, nq):
            # Orders the axes itself, so the transforms stay indexed by axis.
            return _apply_separable_spmd_shard_map(
                c, self._backward_fns(nq), spectral_sharding, self._spmd_local_fn_cache
            )
        return self._apply_backward(c, nq)

    def backward_batch(
        self,
        c: Array,
        N: tuple[int | None, ...] | None = None,
    ) -> Array:
        """Backward transform of several coefficient arrays at once.

        Args:
            c: Coefficient arrays stacked along one leading batch axis.
            N: Optional per-axis counts, as for `backward`.

        Returns:
            The transformed fields, batch axis first.

        Worth using whenever several fields are transformed together: `vmap`
        turns each per-axis transform into one batched matrix product, which
        keeps the arithmetic intensity up where a product per field does not.
        The result is identical to transforming them one at a time -- this is
        purely how the same arithmetic is issued.

        Sharded coefficients take the same distributed path `backward` does,
        with the batch axis carried along replicated: the fields differ only in
        their values, so each device holds the same wavenumbers of all of them
        and one `all_to_all` transposes the whole batch at once.
        """
        nq = self._resolve_quad_points(N)
        if self._use_spmd(self._spectral_sharding, c.shape[1:], nq):
            return _apply_separable_spmd_shard_map(
                c,
                self._backward_fns(nq, batch_dims=1),
                batched_spectral_sharding,
                self._spmd_local_fn_cache,
                batch_dims=1,
            )
        return jax.vmap(lambda ci: self._apply_backward(ci, nq))(c)

    def _backward_fns(
        self, nq: tuple[int, ...], batch_dims: int = 0
    ) -> tuple[ArrayFun, ...]:
        """Return the cached per-axis backward transforms, indexed by space axis."""
        cache_key = ("backward", nq, batch_dims)
        if cache_key not in self._spmd_local_fn_cache:
            self._spmd_local_fn_cache[cache_key] = tuple(
                _build_local_apply_fn(
                    len(self) + batch_dims,
                    batch_dims + ax,
                    partial(self.basespaces[ax].backward, N=nq[ax]),
                )
                for ax in range(len(self))
            )
        return self._spmd_local_fn_cache[cache_key]

    def _apply_backward(self, c: Array, nq: tuple[int, ...]) -> Array:
        """Apply every axis's backward transform to a local (unsharded) array.

        Kept apart from `backward` so that `backward_batch` can `vmap` it: the
        sharding test in `backward` reads `c.devices()`, which is not available
        on a traced array.
        """
        fns = self._backward_fns(nq)
        for ax in _cheapest_first(c.shape, nq, self.hermitian_axis):
            c = fns[ax](c)
        return c

    def scalar_product(self, u: Array) -> Array:
        """Return tensor of inner products along each axis (separable).

        Args:
            u: Input array.

        Returns:
            Array of inner products along each axis.

        See `scalar_product_batch` for several arrays at once.
        """
        u = self._weight_by_metric(u)
        if self._use_spmd(self._physical_sharding, u.shape, self.num_dofs):
            return _apply_separable_spmd_shard_map(
                u,
                self._scalar_product_fns(),
                physical_sharding,
                self._spmd_local_fn_cache,
            )
        return self._apply_scalar_product(u)

    def scalar_product_batch(self, u: Array) -> Array:
        """Inner products of several arrays at once.

        Args:
            u: Input arrays stacked along one leading batch axis.

        Returns:
            The inner products, batch axis first.

        The batched counterpart of `scalar_product`; see `backward_batch` for
        what batching buys and how a sharded batch is handled.
        """
        if self._use_spmd(self._physical_sharding, u.shape[1:], self.num_dofs):
            return _apply_separable_spmd_shard_map(
                self._weight_by_metric(u),
                self._scalar_product_fns(batch_dims=1),
                batched_physical_sharding,
                self._spmd_local_fn_cache,
                batch_dims=1,
            )
        return jax.vmap(
            lambda ui: self._apply_scalar_product(self._weight_by_metric(ui))
        )(u)

    def _weight_by_metric(self, u: Array) -> Array:
        """Weight by the metric determinant, when the system has a non-unit one."""
        sg = self.system.sg
        if sg == 1:
            return u
        return u * lambdify(self.system.base_scalars(), sg)(*self.mesh())

    def _scalar_product_fns(self, batch_dims: int = 0) -> tuple[ArrayFun, ...]:
        """Return the cached per-axis scalar products, indexed by space axis."""
        cache_key = ("scalar_product", batch_dims)
        if cache_key not in self._spmd_local_fn_cache:
            self._spmd_local_fn_cache[cache_key] = tuple(
                _build_local_apply_fn(
                    len(self) + batch_dims,
                    batch_dims + ax,
                    self.basespaces[ax].scalar_product,
                )
                for ax in range(len(self))
            )
        return self._spmd_local_fn_cache[cache_key]

    def _apply_scalar_product(self, u: Array) -> Array:
        """Apply every axis's scalar product to a local (unsharded) array.

        Kept apart from `scalar_product` so `scalar_product_batch` can `vmap`
        it: the sharding test reads `u.devices()`, unavailable on a tracer.

        In axis order, for the same reason as `_apply_forward`: a half-spectrum
        axis takes an `rfft` and has to see the array while it is still real.
        """
        for fn in self._scalar_product_fns():
            u = fn(u)
        return u

    def forward(self, u: Array) -> Array:
        """Forward transform with optional truncation.

        Args:
            u: Input array.

        Returns:
            Array of forward transform values.

        See `forward_batch` for transforming several arrays at once.
        """
        if self._use_spmd(self._physical_sharding, u.shape, self.num_dofs):
            return _apply_separable_spmd_shard_map(
                u, self._forward_fns(), physical_sharding, self._spmd_local_fn_cache
            )
        return self._apply_forward(u)

    def forward_batch(self, u: Array) -> Array:
        """Forward transform of several arrays at once.

        Args:
            u: Input arrays stacked along one leading batch axis.

        Returns:
            The transformed arrays, batch axis first.

        The batched counterpart of `forward`; see `backward_batch` for what
        batching buys and how a sharded batch is handled.
        """
        if self._use_spmd(self._physical_sharding, u.shape[1:], self.num_dofs):
            return _apply_separable_spmd_shard_map(
                u,
                self._forward_fns(batch_dims=1),
                batched_physical_sharding,
                self._spmd_local_fn_cache,
                batch_dims=1,
            )
        return jax.vmap(self._apply_forward)(u)

    def _forward_fns(self, batch_dims: int = 0) -> tuple[ArrayFun, ...]:
        """Return the cached per-axis forward transforms, indexed by space axis."""
        cache_key = ("forward", batch_dims)
        if cache_key not in self._spmd_local_fn_cache:
            self._spmd_local_fn_cache[cache_key] = tuple(
                _build_local_apply_fn(
                    len(self) + batch_dims,
                    batch_dims + ax,
                    self.basespaces[ax].forward,
                )
                for ax in range(len(self))
            )
        return self._spmd_local_fn_cache[cache_key]

    def _apply_forward(self, u: Array) -> Array:
        """Apply every axis's forward transform to a local (unsharded) array.

        In axis order, which is not arbitrary when an axis stores half a
        Hermitian spectrum: its `rfft` only accepts a real array, so it has to
        run before any other axis has made the array complex. `__init__` pins
        such an axis to index 0, so iterating forwards is what that requires.
        """
        for fn in self._forward_fns():
            u = fn(u)
        return u

    def backward_primitive(
        self,
        c: Array,
        k: tuple[int, ...],
        N: tuple[int | None, ...] | None = None,
    ) -> Array:
        """Evaluate the field or mixed derivatives on a tensor-product mesh.

        Args:
            c: Coefficient array.
            k: Tuple of derivative orders along each axis.
            N: Optional per-axis counts (defaults each to space.num_quad_points).

        Returns:
            Array of backward primitive values on tensor-product mesh.

        See `backward_primitive_batch` for several coefficient arrays at once.
        """
        nq = self._resolve_quad_points(N)
        if self._use_spmd(self._spectral_sharding, c.shape, nq):
            # Orders the axes itself, so the transforms stay indexed by axis.
            return _apply_separable_spmd_shard_map(
                c,
                self._backward_primitive_fns(k, nq),
                spectral_sharding,
                self._spmd_local_fn_cache,
            )
        return self._apply_backward_primitive(c, k, nq)

    def backward_primitive_batch(
        self,
        c: Array,
        k: tuple[int, ...],
        N: tuple[int | None, ...] | None = None,
    ) -> Array:
        """Evaluate a derivative of several coefficient arrays at once.

        Args:
            c: Coefficient arrays stacked along one leading batch axis.
            k: Tuple of derivative orders along each axis, shared by the batch.
            N: Optional per-axis counts, as for `backward_primitive`.

        Returns:
            The evaluated fields, batch axis first.

        The batched counterpart of `backward_primitive`; see `backward_batch`
        for what batching buys and how a sharded batch is handled. `k` is
        shared, so fields wanting different derivative orders need separate
        calls -- along a polynomial axis each order is a different Vandermonde,
        which is exactly what a batch has to hold fixed.
        """
        nq = self._resolve_quad_points(N)
        if self._use_spmd(self._spectral_sharding, c.shape[1:], nq):
            return _apply_separable_spmd_shard_map(
                c,
                self._backward_primitive_fns(k, nq, batch_dims=1),
                batched_spectral_sharding,
                self._spmd_local_fn_cache,
                batch_dims=1,
            )
        return jax.vmap(lambda ci: self._apply_backward_primitive(ci, k, nq))(c)

    def _backward_primitive_fns(
        self, k: tuple[int, ...], nq: tuple[int, ...], batch_dims: int = 0
    ) -> tuple[ArrayFun, ...]:
        """Return the cached per-axis derivative transforms, indexed by space axis."""
        cache_key = ("backward_primitive", k, nq, batch_dims)
        if cache_key not in self._spmd_local_fn_cache:
            self._spmd_local_fn_cache[cache_key] = tuple(
                _build_local_apply_fn(
                    len(self) + batch_dims,
                    batch_dims + ax,
                    partial(
                        self.basespaces[ax].backward_primitive,
                        k=k[ax],
                        N=nq[ax],
                    ),
                )
                for ax in range(len(self))
            )
        return self._spmd_local_fn_cache[cache_key]

    def _apply_backward_primitive(
        self, c: Array, k: tuple[int, ...], nq: tuple[int, ...]
    ) -> Array:
        """Apply every axis's derivative transform to a local (unsharded) array."""
        fns = self._backward_primitive_fns(k, nq)
        for ax in _cheapest_first(c.shape, nq, self.hermitian_axis):
            c = fns[ax](c)
        return c

    def _stencil_axes(self) -> tuple[int, ...]:
        """The axes whose basis is not already the orthogonal one.

        An orthogonal space carries the identity as both `S` and `P`, so its
        products map every coefficient to itself -- which is why the 1-D
        `OrthogonalSpace.to_orthogonal` returns its argument untouched rather
        than multiplying by anything. Skipping those axes is exact, not an
        approximation, and it saves a pass over the whole array per axis.
        """
        return tuple(i for i, s in enumerate(self.basespaces) if not s.is_orthogonal)

    def to_orthogonal(self, c: Array) -> Array:
        """Return coefficients c mapped to underlying orthogonal basis.

        Args:
            c: Coefficient array.

        Returns:
            Array of coefficients in the orthogonal basis.
        """
        z = c
        for i in self._stencil_axes():
            z = self.basespaces[i].S.rmatvec(z, axis=i)

        # Sharded if possible, otherwise replicated -- and never under a trace.
        return place(z, self._spectral_sharding)

    def from_orthogonal(self, c: Array) -> Array:
        """Return coefficients c mapped from underlying orthogonal basis.

        Args:
            c: Coefficient array in orthogonal basis.

        Returns:
            Array of coefficients in the original basis.
        """
        z = c
        for i in self._stencil_axes():
            s = self.basespaces[i]
            z = s.P.solve(s.S.matvec(z, axis=i), axis=i)

        # Sharded if possible, otherwise replicated -- and never under a trace.
        return place(z, self._spectral_sharding)

    @property
    def _batched_spectral_sharding(self) -> NamedSharding | None:
        """`_spectral_sharding`'s counterpart for an array with a batch axis.

        A property rather than an attribute so that `DirectSumTPS`, which builds
        its own `__init__` rather than calling this one, gets it for free.
        """
        return None if self._spectral_sharding is None else batched_spectral_sharding

    def to_orthogonal_batch(self, c: Array) -> Array:
        """Map several coefficient arrays at once to the orthogonal basis.

        Args:
            c: Coefficient arrays stacked along one leading batch axis.

        Returns:
            The coefficients in the orthogonal basis, batch axis first.

        A `vmap` of `to_orthogonal` rather than the same products at `axis=1+i`,
        and the difference is a collective. `DiaMatrix.rmatvec` flattens every
        axis it is not contracting into one before it multiplies, so an explicit
        batch axis gets merged with the split axis and XLA has to gather it.
        Under `vmap` the batch stays outside that reshape and the split axis is
        untouched. The values are identical either way.
        """
        return place(jax.vmap(self.to_orthogonal)(c), self._batched_spectral_sharding)

    def from_orthogonal_batch(self, c: Array) -> Array:
        """Map several coefficient arrays at once back from the orthogonal basis.

        Args:
            c: Coefficient arrays in the orthogonal basis, batch axis first.

        Returns:
            The coefficients in this space's basis, batch axis first.

        The inverse of `to_orthogonal_batch`; see it for why this is a `vmap`.
        """
        return place(jax.vmap(self.from_orthogonal)(c), self._batched_spectral_sharding)


def _halve_leading_fourier(
    basespaces: Sequence[OrthogonalSpace | DirectSum],
    n_extra: int | None = None,
) -> list[OrthogonalSpace | DirectSum]:
    """Return `basespaces` with the leading Fourier axis stored as a half spectrum.

    `RFourier(N)` and `Fourier(N)` resolve the same field, so the swap is in
    place: same quadrature points, same domain, same name, half the
    coefficients. Only the first axis is swapped even when several are Fourier,
    because a real field's spectrum is Hermitian under a *joint* reflection of
    every axis and halving one spends that symmetry -- see
    `_validate_hermitian_axis`.
    """
    from .Fourier import Fourier, RFourier

    out = list(basespaces)
    head = out[0] if out else None
    if isinstance(head, RFourier):
        return out  # already halved; asking twice is not an error
    if not isinstance(head, Fourier):
        where = [i for i, sp_ in enumerate(out) if isinstance(sp_, Fourier)]
        raise ValueError(
            "real=True stores one Fourier axis as half a Hermitian spectrum, so "
            "the first axis has to be Fourier"
            + (
                f", but it is {type(head).__name__} and the Fourier axis is "
                f"{where[0]}. Put the Fourier space first in the tensor product."
                if where
                else f", but got {type(head).__name__} and no axis is Fourier."
            )
        )
    return [
        RFourier(
            head.num_quad_points,
            domain=head.domain,
            system=head.system,
            name=head.name,
            fun_str=head.fun_str,
            n_extra=n_extra,
        ),
        *out[1:],
    ]


def TensorProduct(
    *basespaces: OrthogonalSpace | DirectSum,
    system: CoordSys | None = None,
    name: str | None = None,
    real: bool = False,
    n_extra: int | None = None,
    _validate_bcs: bool = True,
) -> TensorProductSpace | DirectSumTPS:
    """Factory returning TensorProductSpace or DirectSumTPS.

    Handles:
      * Deep copy of bases to assign distinct coordinate subsystems
      * Propagation of subsystem coordinates into Composite / DirectSum

    If any axis is a DirectSum (inhomogeneous BC), returns DirectSumTPS.

    Args:
        *basespaces: 1D BaseSpace / DirectSum instances.
        system: Optional global coordinate system.
        name: Name of the tensor product space; defaults to the composition
            of the base space names (e.g. "V0⊗V1").
        real: Whether the fields expanded in this space are real. If they are,
            the leading Fourier axis is stored as `RFourier` -- the
            non-negative half of its Hermitian spectrum -- which halves the
            coefficients, the per-wavenumber linear algebra and the transforms
            along every other axis. Declared rather than detected: the
            coefficient count differs between the two, and it is read at
            construction to size operators and initial conditions, long before
            any field exists to inspect. Passing a complex field to a space
            built with `real=True` raises from the forward transform.
        n_extra: Padding for the half spectrum, forwarded to `RFourier`. Only
            meaningful with `real=True`; defaults to whatever the current device
            count needs, which is nothing on one device.

    Returns:
        Instance of TensorProductSpace or DirectSumTPS.
    """
    if real:
        basespaces = tuple(_halve_leading_fourier(basespaces, n_extra))

    if len(basespaces) < 2:
        raise ValueError(
            f"{name}: a tensor product needs at least two base spaces, got "
            f"{len(basespaces)}. A single space is already usable on its own, and "
            "a rank-1 tensor product space is not supported -- the sharded "
            "transforms need one split axis and one unsplit axis, and it has "
            "only one axis in total."
        )
    system = R(len(basespaces)) if system is None else system

    basespaces_list: list[OrthogonalSpace | DirectSum] = [
        copy.deepcopy(space) for space in basespaces
    ]

    for i, space in enumerate(basespaces_list):
        space.system = system.sub_system(i)  # ty:ignore[invalid-assignment]
        if isinstance(space, Composite):
            space.orthogonal.system = space.system
        if isinstance(space, DirectSum):
            space.basespaces[0].system = space.system
            if isinstance(space.basespaces[0], Composite):
                space.basespaces[0].orthogonal.system = space.system
            space.basespaces[1].system = space.system
            space.basespaces[1].orthogonal.system = space.system

    if any(isinstance(s, DirectSum) for s in basespaces_list):
        return DirectSumTPS(
            basespaces_list,
            system,
            name,
            _token=_tensorproduct_token,
            _validate_bcs=_validate_bcs,
        )

    assert all(isinstance(s, OrthogonalSpace) for s in basespaces_list)
    return TensorProductSpace(
        cast(list[OrthogonalSpace], basespaces_list),
        system,
        name,
        _token=_tensorproduct_token,
    )


class DirectSumTPS(TensorProductSpace):
    """Tensor product space where one or two basespaces are DirectSums.

    Builds a dictionary of homogeneous tensor-product subspaces produced
    by expanding DirectSum components. Also precomputes boundary lifting
    contributions needed to evaluate / transform functions with
    inhomogeneous boundary conditions in one or two dimensions.

    Args:
        basespaces: List of 1D spaces, some of which may be DirectSums.
        system: Global coordinate system.
        name: Base name for the tensor product space.

    Attributes:
        tpspaces: Mapping from tuples of 1D spaces -> TensorProductSpace.
        bndvals: Dict storing boundary lifting coefficient arrays.
    """

    def __init__(
        self,
        basespaces: list[OrthogonalSpace | DirectSum],
        system: CoordSys,
        name: str | None = None,
        global_index: int = 0,
        leaf: CartesianTensorProductSpace | None = None,
        *,
        _token: object = None,
        _validate_bcs: bool = True,
    ) -> None:
        if _token is not _tensorproduct_token:
            warnings.warn(
                "DirectSumTPS should be created via TensorProduct(), "
                "not instantiated directly — a tensor product space is normally "
                "the result of the tensor product operation.",
                DirectInstantiationWarning,
                stacklevel=2,
            )

        self.basespaces: list[OrthogonalSpace | DirectSum] = basespaces
        self._hermitian_axis = _validate_hermitian_axis(self.basespaces)
        self.system = system
        self.composition = _compose_name(tensor_product_symbol, basespaces)
        self.name = name if name is not None else self.composition
        self._spectral_sharding = spectral_sharding if len(jax.devices()) > 1 else None
        self._physical_sharding = physical_sharding if len(jax.devices()) > 1 else None
        self.global_index = global_index
        self.leaf = leaf

        bcindices = [
            i for i, space in enumerate(basespaces) if isinstance(space, DirectSum)
        ]
        if len(basespaces) == 3 and bcindices[0] == 0:
            raise ValueError(
                "DirectSum cannot be the first space in a 3D tensor product."
            )

        self.tpspaces: dict[tuple[OrthogonalSpace, ...], TensorProductSpace] = (
            self.split(basespaces)
        )

        # `lifting` gives the boundary blocks at any time; `bndvals` is it
        # evaluated once, and is what everything downstream still reads.
        self.lifting = BoundaryLifting(
            basespaces, tuple(self.tpspaces), system, validate=_validate_bcs
        )

        self.bndvals: dict[tuple[OrthogonalSpace, ...], Array] = self.lifting(
            0.0 if self.lifting.is_transient else None
        )

        self.orthogonal = self.get_orthogonal()

    def split(
        self, spaces: list[OrthogonalSpace | DirectSum]
    ) -> dict[tuple[OrthogonalSpace, ...], TensorProductSpace]:
        """Return dict of all homogeneous tensor combinations."""
        tensorspaces = itertools.product(*_summands(spaces))
        return {
            s: TensorProductSpace(
                s,
                self.system,
                None,
                leaf=self.leaf,
                global_index=self.global_index,
                _token=_tensorproduct_token,
            )
            for i, s in enumerate(tensorspaces)
        }

    def get_homogeneous(self) -> TensorProductSpace:
        """Return tensor space built from homogeneous components only."""
        ai = [
            space[0] if isinstance(space, DirectSum) else space
            for space in self.basespaces
        ]
        return self.tpspaces[tuple(ai)]

    def backward(
        self,
        c: Array,
        N: tuple[int | None, ...] | None = None,
        t: float | Array | None = None,
        *,
        lifting: dict | None = None,
    ) -> Array:
        return self.orthogonal.backward(self.to_orthogonal(c, t, lifting=lifting), N=N)

    def _batch_times(
        self, t: Array | Sequence[float] | None, n: int, what: str
    ) -> Array | None:
        """Resolve a per-field time array, or `None` for the steady path."""
        if t is None:
            # A batch is usually a run's snapshots, so omitting `t` when the
            # boundary data moves means lifting every snapshot at the time the
            # space was built -- wrong, and wrong quietly. `bndvals` stays the
            # default for the unbatched transforms, where a single field at the
            # construction-time lifting is a coherent thing to ask for.
            if self.lifting.is_transient:
                raise ValueError(
                    f"{what} needs `t` on a space whose boundary data depends "
                    f"on time: one time per field, an array of shape ({n},). "
                    "Without it every field would be lifted at the time the "
                    "space was built."
                )
            return None
        # One lifting per field, so the two have to line up exactly: a shorter
        # `t` would otherwise be zipped silently against the wrong fields.
        ts = jnp.asarray(t)
        if ts.ndim != 1 or ts.shape[0] != n:
            raise ValueError(
                f"{what} takes one time per field: expected an array of shape "
                f"({n},), got {ts.shape}. Pass jnp.full({n}, t) to place the "
                "whole batch at a single time."
            )
        return ts

    def backward_batch(
        self,
        c: Array,
        N: tuple[int | None, ...] | None = None,
        t: Array | Sequence[float] | None = None,
    ) -> Array:
        """Backward transform of several coefficient arrays at once.

        Args:
            c: Coefficient arrays stacked along one leading batch axis.
            N: Optional per-axis counts, as for `backward`.
            t: One time per field, shape `(c.shape[0],)`. Required when the
                boundary data depends on time; `None` uses the cached `bndvals`
                and is allowed only for a steady lifting.

        Returns:
            The transformed fields, batch axis first.

        The lifting is applied to the batch and the transform itself is handed
        to the orthogonal space, so a sharded batch takes the same distributed
        path a plain tensor product does -- one `all_to_all` for the whole
        batch, with the batch axis carried along replicated.

        Unlike the steady case, a batch given `t` agrees with transforming the
        fields one at a time only to round-off, not bit-for-bit: each field
        carries its own lifting, so the projection that builds it is batched
        along with the transform.
        """
        ts = self._batch_times(t, c.shape[0], "backward_batch")
        return self.orthogonal.backward_batch(self.to_orthogonal_batch(c, ts), N=N)

    def forward_batch(self, u: Array) -> NoReturn:
        """Raise: a forward transform knows nothing of boundary conditions."""
        _refuse_forward(self.name)

    def forward(self, u: Array) -> NoReturn:
        """Raise: a forward transform knows nothing of boundary conditions."""
        _refuse_forward(self.name)

    def scalar_product(self, u: Array) -> NoReturn:
        raise RuntimeError(
            "Scalar product requires homogeneous test space (call on get_homogeneous())"
        )

    def scalar_product_batch(self, u: Array) -> NoReturn:
        raise RuntimeError(
            "Scalar product requires homogeneous test space (call on get_homogeneous())"
        )

    def evaluate(
        self,
        x: Array,
        c: Array,
        t: float | Array | None = None,
        *,
        lifting: dict | None = None,
    ) -> Array:
        return self.orthogonal.evaluate(x, self.to_orthogonal(c, t, lifting=lifting))

    def evaluate_mesh(
        self,
        c: Array,
        kind: MeshKind | str = MeshKind.QUADRATURE,
        N: tuple[int | None, ...] | None = None,
        t: float | Array | None = None,
        *,
        lifting: dict | None = None,
    ) -> Array:
        return self.orthogonal.evaluate_mesh(
            self.to_orthogonal(c, t, lifting=lifting), kind=kind, N=N
        )

    def backward_primitive(
        self,
        c: Array,
        k: tuple[int, ...],
        N: tuple[int | None, ...] | None = None,
        t: float | Array | None = None,
        *,
        lifting: dict | None = None,
    ) -> Array:
        return self.orthogonal.backward_primitive(
            self.to_orthogonal(c, t, lifting=lifting), k=k, N=N
        )

    def backward_primitive_batch(
        self,
        c: Array,
        k: tuple[int, ...],
        N: tuple[int | None, ...] | None = None,
        t: Array | Sequence[float] | None = None,
    ) -> Array:
        """Evaluate a derivative of several coefficient arrays at once.

        Args:
            c: Coefficient arrays stacked along one leading batch axis.
            k: Tuple of derivative orders along each axis, shared by the batch.
            N: Optional per-axis counts, as for `backward_primitive`.
            t: One time per field, as for `backward_batch`.

        Returns:
            The evaluated fields, batch axis first.
        """
        ts = self._batch_times(t, c.shape[0], "backward_primitive_batch")
        return self.orthogonal.backward_primitive_batch(
            self.to_orthogonal_batch(c, ts), k, N=N
        )

    def _lifting_values(
        self, t: float | Array | None, lifting: dict | None
    ) -> dict[tuple[OrthogonalSpace, ...], Array]:
        """Resolve which lifting coefficients a transform should use.

        An explicit `lifting` wins, then a `t`, and otherwise the cached
        `bndvals`.
        """
        # A `t` rebuilds the blocks without touching the cached ones, which is
        # what makes it safe to call from inside a trace.
        if lifting is not None:
            return lifting
        if t is None:
            return self.bndvals
        return self.lifting(t)

    def update_bndvals(self, t: float | Array | None = None) -> None:
        """Recompute the cached `bndvals` at time `t`.

        For use outside a jitted computation. Inside a trace, pass `t=` or
        `lifting=` to the transform instead, which leaves the cache alone.
        """
        # It rebinds a plain dict held on a shared space, so calling it under a
        # trace would capture tracers there.
        self.bndvals = self.lifting(t)

    def _lifting_batch(self, shape: tuple[int, ...], ts: Array | None) -> Array:
        """The lifting's orthogonal contribution for a batch of fields.

        Steady (`ts is None`): the boundary data does not depend on the field,
        so one block serves the whole batch. It is left unbatched and broadcast
        at the add, which costs nothing -- the batch axis is the replicated one,
        so every device already holds the slice it needs.

        Transient: one block per field. Under sharding they are built in a
        Python loop rather than a `vmap`, because the lifting's blocks are
        transformed on their own spaces, which take the `shard_map` path -- in
        3D a block's target is itself a `TensorProduct` -- and `vmap` over
        `shard_map` is a corner nothing else here relies on. The loop traces
        fine (`ts.shape[0]` is static and the plans are traceable in `t`), and
        it costs one projection per field on a lower-dimensional mesh, while
        the n-D transform that follows stays batched either way.
        """
        if ts is None:
            return self._lifting_orthogonal(shape)
        if self._spectral_sharding is None:
            return jax.vmap(lambda ti: self._lifting_orthogonal(shape, ti))(ts)
        return jnp.stack(
            [self._lifting_orthogonal(shape, ts[i]) for i in range(ts.shape[0])]
        )

    def to_orthogonal_batch(self, c: Array, t: Array | None = None) -> Array:
        """Map several coefficient arrays at once to the orthogonal basis.

        Args:
            c: Coefficient arrays stacked along one leading batch axis.
            t: One time per field, as for `backward_batch`, or `None` for a
                steady lifting.

        Returns:
            The coefficients in the orthogonal basis, batch axis first.

        Overrides rather than inherits: the inherited version applies this
        space's own per-axis stencils and would drop the boundary lifting
        entirely.
        """
        z = self.get_homogeneous().to_orthogonal_batch(c)
        return z + self._lifting_batch(z.shape[1:], t)

    def from_orthogonal_batch(
        self, c: Array, t: Array | Sequence[float] | None = None
    ) -> Array:
        """Map several coefficient arrays at once back from the orthogonal basis.

        Args:
            c: Coefficient arrays in the orthogonal basis, batch axis first.
            t: One time per field, as for `backward_batch`.

        Returns:
            The coefficients in this space's basis, batch axis first.

        The inverse of `to_orthogonal_batch`, and an override for the same
        reason. Unlike the unbatched `from_orthogonal` it states no placement
        for the lifting: the target is known statically here, and the broadcast
        against the batched sharding needs no resharding to begin with.
        """
        ts = self._batch_times(t, c.shape[0], "from_orthogonal_batch")
        return self.get_homogeneous().from_orthogonal_batch(
            c - self._lifting_batch(c.shape[1:], ts)
        )

    def _lifting_orthogonal(
        self,
        shape: tuple[int, ...],
        t: float | Array | None = None,
        lifting: dict | None = None,
    ) -> Array:
        """The lifting's contribution in the orthogonal basis, padded to `shape`.

        `to_orthogonal` adds this and `from_orthogonal` subtracts it -- the two
        differ by that sign and by nothing else, which is why it is built here
        rather than twice. The boundary blocks are the entries of `tpspaces`
        that the lifting has a value for; `_lifting_plans` never files one for
        the all-homogeneous key, which is the block `get_homogeneous` handles.

        Each block is placed on the unbatched `spectral_sharding` by the
        `to_orthogonal` that builds it, and stays there: the batched callers
        broadcast it over their batch axis, which is the replicated one, so no
        resharding is needed to add it to a batched array.
        """
        bndvals = self._lifting_values(t, lifting)
        result: Array = jnp.zeros(1)
        for f, v in self.tpspaces.items():
            if f not in bndvals:
                continue
            ai = v.to_orthogonal(bndvals[f])  # sharded if possible
            result = result + jnp.pad(
                ai, [(0, shape[i] - ai.shape[i]) for i in range(len(shape))]
            )
        return result

    def to_orthogonal(
        self,
        c: Array,
        t: float | Array | None = None,
        *,
        lifting: dict | None = None,
    ) -> Array:
        result = self.get_homogeneous().to_orthogonal(c)
        return result + self._lifting_orthogonal(result.shape, t, lifting)

    def from_orthogonal(
        self,
        c: Array,
        t: float | Array | None = None,
        *,
        lifting: dict | None = None,
    ) -> Array:
        # Note that c may be replicated, because the orthogonal space is not the
        # same as the original space, so we can't assume the sharding is compatible.
        result = -self._lifting_orthogonal(c.shape, t, lifting)
        # Match c's sharding where there is one to match; a traced c has none.
        target = None if isinstance(c, jax.core.Tracer) else c.sharding
        result = c + place(result, target)
        return self.get_homogeneous().from_orthogonal(result)


@dataclass(frozen=True)
class _LiftPlan:
    """How to build one lifting block, as data rather than as a value.

    `items` pairs each boundary value with the space it is projected onto, in
    `orderedvals` order; a `None` target means the value is already a scalar
    coefficient (the corner block, where both coordinates have been evaluated at
    a wall). `stack` is the branch-specific assembly of the projected pieces --
    which axis the boundary index ends up on differs per branch.

    Splitting the plan from its value is what lets the same block be rebuilt at
    a new time without redoing any of the symbolic work: the targets, the
    stacking and the expressions are all fixed at construction, and only the
    evaluation moves.
    """

    key: tuple[OrthogonalSpace, ...]
    items: tuple[tuple[sp.Expr, ScalarSpaceType | None], ...]
    stack: Callable[[list[Array]], Array]

    def evaluate(self, time: sp.Symbol, t: float | Array | None) -> Array:
        pieces = []
        for expr, target in self.items:
            if target is None:
                pieces.append(lambdify((time,), expr)(0.0 if t is None else t))
            else:
                pieces.append(_transform_onto(expr, target, time, t))
        return self.stack(pieces)


def _transform_onto(
    expr: sp.Expr, target: ScalarSpaceType, time: sp.Symbol, t: float | Array | None
) -> Array:
    """Return the coefficients in `target` of `expr`, interpolated at time `t`.

    A target that lifts boundary data of its own -- the corner values under a
    side block -- is transformed on its orthogonal space, and its own lifting at
    `t` is then taken out.
    """
    args = (time, *target.system.base_scalars())
    mesh = target.mesh()
    points = (mesh,) if target.ndim == 1 else cast(tuple[Array, ...], mesh)
    uj = lambdify(args, expr)(0.0 if t is None else t, *cast(tuple[Array, ...], points))
    uj = jnp.broadcast_to(uj, target.num_quad_points)
    if target.ndim > 1:
        uj = place(uj, cast(TensorProductSpace, target)._physical_sharding)
    if isinstance(target, DirectSum | DirectSumTPS):
        return target.from_orthogonal(target.orthogonal.forward(uj), t)
    return target.forward(uj)


class BoundaryLifting:
    """The coefficients of a boundary lifting, as a function of time.

    Calling it returns the same dict of coefficient arrays that
    `DirectSumTPS.bndvals` holds, keyed by tensor subspace and evaluated at the
    given time; `rate` returns the time derivative of that dict. Both are
    traceable in `t`.

    Args:
        basespaces: The 1D spaces of the tensor product, some of them DirectSums.
        keys: The tensor-subspace keys, in the order `DirectSumTPS.split` gives.
        system: The coordinate system of the tensor product.
        validate: Whether to check the boundary values for symbols the space
            cannot evaluate.
    """

    # The lifting is linear in the boundary values, jointly over all of them.
    # So when every value is a sum of products f_m(t) h_m(x), the lifting is
    # sum_m f_m(t) L_m, with L_m the steady lifting of the data h_m: projected
    # once, here, and only scaled afterwards. A single L_m need not agree with
    # its neighbours at the corners; only the sum has to, and the sum is the
    # lifting of the data as written.
    #
    # Data with no such form, such as exp(-(x - t)**2), keeps one plan per block
    # and re-projects it at every `t`. Its `rate` differentiates the boundary
    # values symbolically and pushes them through an otherwise identical set of
    # plans. That is exact by the same linearity, and it avoids AD through the
    # transforms, which would return a silent zero for whatever `lambdify` maps
    # to a non-differentiable primitive.

    def __init__(
        self,
        basespaces: list[OrthogonalSpace | DirectSum],
        keys: Sequence[tuple[OrthogonalSpace, ...]],
        system: CoordSys,
        validate: bool = True,
    ) -> None:
        # Only boundary values a caller wrote are checked. The sub-products that
        # `_lifting_plans` builds carry values derived from already-checked ones,
        # and they are filed under a coordinate system of their own -- so
        # re-checking them would compare the outer system's symbols against the
        # inner system's and reject what the caller got right.
        if validate:
            _validate_bc_symbols(basespaces, system)
        self.time = time = system.base_time()
        bcs = [s.basespaces[1].bcs for s in basespaces if isinstance(s, DirectSum)]
        splits = [b.separate_time(time) for b in bcs]

        self.plans: tuple[_LiftPlan, ...] | None = None
        self.factors: tuple[sp.Expr, ...] = ()
        self.blocks: tuple[dict[tuple[OrthogonalSpace, ...], Array], ...] = ()
        self._rate_cache: tuple[_LiftPlan, ...] | None = None

        if any(split is None for split in splits):
            self.plans = _lifting_plans(basespaces, keys, system)
            self._rate_plans = lambda: _lifting_plans(
                _with_bcs(basespaces, [b.diff_time(time) for b in bcs]), keys, system
            )
            return

        parts = cast(list[dict[sp.Expr, BoundaryConditions]], splits)
        self.factors = tuple(dict.fromkeys(f for part in parts for f in part))
        zeros = [b.with_values([0] * b.num_bcs()) for b in bcs]

        for f in self.factors:
            spaces = (
                basespaces  # steady data, as written
                if self.factors == (sp.S.One,)
                else _with_bcs(basespaces, [p.get(f, z) for p, z in zip(parts, zeros)])
            )
            plans = _lifting_plans(spaces, keys, system)
            self.blocks += ({plan.key: plan.evaluate(time, None) for plan in plans},)

    @property
    def is_transient(self) -> bool:
        """Return True if any boundary value varies in time."""
        # Data that fails to separate necessarily depends on time.
        return self.plans is not None or any(f.has(self.time) for f in self.factors)

    def __call__(self, t: float | Array | None = None) -> dict:
        """Return the lifting coefficients at time `t`, keyed by tensor subspace.

        Raises:
            ValueError: If `t` is None and the boundary values depend on time.
        """
        if t is None and self.is_transient:
            raise ValueError("Boundary values depend on time; the lifting needs a `t`.")
        if self.plans is not None:
            return {plan.key: plan.evaluate(self.time, t) for plan in self.plans}
        return self._combine(self.factors, t)

    def rate(self, t: float | Array | None = None) -> dict:
        """Return d/dt of the lifting coefficients at time `t`."""
        if self.plans is None:
            return self._combine(tuple(f.diff(self.time) for f in self.factors), t)
        if self._rate_cache is None:
            self._rate_cache = self._rate_plans()
        return {plan.key: plan.evaluate(self.time, t) for plan in self._rate_cache}

    def _combine(self, factors: tuple[sp.Expr, ...], t: float | Array | None) -> dict:
        """Return the sum of `factors[m](t) * blocks[m]`, block by block."""
        weights = _lambdify_bnd_vals(factors, self.time)(0.0 if t is None else t)
        out: dict[tuple[OrthogonalSpace, ...], Array] = {}
        for w, blocks in zip(weights, self.blocks, strict=True):
            for key, block in blocks.items():
                out[key] = w * block if key not in out else out[key] + w * block
        return out


def _with_bcs(
    basespaces: list[OrthogonalSpace | DirectSum],
    bcs: Sequence[BoundaryConditions],
) -> list[OrthogonalSpace | DirectSum]:
    """Return a copy of `basespaces` with the DirectSums' boundary conditions replaced.

    `bcs` holds one set per DirectSum, in order. Only the values may differ from
    the originals: the bases are not rebuilt.
    """
    spaces = copy.deepcopy(basespaces)
    sums = [space for space in spaces if isinstance(space, DirectSum)]
    for space, new in zip(sums, bcs, strict=True):
        space.basespaces[1].bcs = new
        space.bcs = new
    return spaces


def _lifting_plans(
    basespaces: list[OrthogonalSpace | DirectSum],
    keys: Sequence[tuple[OrthogonalSpace, ...]],
    system: CoordSys,
) -> tuple[_LiftPlan, ...]:
    """Build one lifting plan per non-homogeneous combination of `basespaces`.

    `keys` are the tensor-subspace keys the plans must be filed under, in the
    order `split` produces them. They are passed in rather than derived so that
    a plan built from other boundary values -- which necessarily lives on
    copied spaces -- still keys into the original `tpspaces`.
    """
    bcindices = [
        i for i, space in enumerate(basespaces) if isinstance(space, DirectSum)
    ]
    has_two_inhomogeneous = len(bcindices) == 2

    projected_bcs: list[list[BoundaryConditions]] = []
    if has_two_inhomogeneous:
        # If there are two DirectSums, we need to project to the other for each.
        # When projecting to the other space, we need to use the BC values
        # corresponding to the current space's BC values.
        bc_pair = (
            cast(DirectSum, basespaces[bcindices[0]]).basespaces[1],
            cast(DirectSum, basespaces[bcindices[1]]).basespaces[1],
        )
        bc0, bc1 = bc_pair
        bc0bcs = copy.deepcopy(bc0.bcs)
        bc1bcs = copy.deepcopy(bc1.bcs)

        def lr(bcz: BCGeneric, z: str) -> float:
            return {
                "left": float(bcz.domain.lower),
                "right": float(bcz.domain.upper),
            }[z]

        for bcthis, bcother, zother in zip(
            [bc0bcs, bc1bcs], [bc1bcs, bc0bcs], [bc1, bc0], strict=False
        ):
            projected_bcs.append([])
            df = 2.0 / (zother.domain.upper - zother.domain.lower)
            s = zother.system.base_scalars()[0]
            for bcval in bcthis.orderedvals():
                bcs: BoundaryConditions = copy.deepcopy(bcother)
                for lr_other, bco in bcs.items():
                    z = lr(zother, lr_other)
                    for key in bco:
                        if key == "D":
                            f = sp.sympify(bcval).subs(s, z)
                            if len(f.free_symbols) == 0:
                                bco[key] = complex(f) if f.has(sp.I) else float(f)
                            else:
                                bco[key] = f
                        elif key[0] == "N":
                            nd = 1 if len(key) == 1 else int(key[1])
                            f = (sp.sympify(bcval).diff(s, nd) / df**nd).subs(s, z)
                            if len(f.free_symbols) == 0:
                                bco[key] = complex(f) if f.has(sp.I) else float(f)
                            else:
                                bco[key] = f

                projected_bcs[-1].append(bcs)

    plans: list[_LiftPlan] = []
    for key, tensorspace in zip(
        keys, itertools.product(*_summands(basespaces)), strict=True
    ):
        otherspaces: list[OrthogonalSpace] = [
            p for p in tensorspace if not isinstance(p, BCGeneric)
        ]
        bcspaces: list[BCGeneric] = [p for p in tensorspace if isinstance(p, BCGeneric)]
        bcsindex: list[int] = [
            i for i, p in enumerate(tensorspace) if isinstance(p, BCGeneric)
        ]
        items: list[tuple[sp.Expr, ScalarSpaceType | None]] = []

        if len(otherspaces) == 0:
            rows, cols = len(projected_bcs[0]), len(projected_bcs[0][0].orderedvals())
            values = [z.orderedvals() for z in projected_bcs[0]]
            items = [(sp.sympify(v), None) for row in values for v in row]
            dtype = values_dtype(v for row in values for v in row)
            stack = partial(_stack_reshape, shape=(rows, cols), dtype=dtype)

        elif len(otherspaces) == 1 and len(bcspaces) == 1:
            bcspace = bcspaces[0]
            for j, bc in enumerate(bcspace.bcs.orderedvals()):
                otherspace: OrthogonalSpace | DirectSum = otherspaces[0]
                if has_two_inhomogeneous:
                    bco: BCGeneric = copy.deepcopy(bc_pair[(bcsindex[0] + 1) % 2])
                    bco.bcs = projected_bcs[bcsindex[0]][j]
                    otherspace = DirectSum(cast(Composite, otherspace), bco)
                items.append((sp.sympify(bc), otherspace))
            stack = _stack_rows if bcsindex[0] == 0 else _stack_columns

        elif len(otherspaces) == 2 and len(bcspaces) == 1:
            # find BCGeneric index. 1 or 2.
            isbc = [isinstance(space, BCGeneric) for space in tensorspace]
            bcind = isbc.index(True)
            ind_other = 1 if bcind == 2 else 2
            bcspace = bcspaces[0]
            for j, bc in enumerate(bcspace.bcs.orderedvals()):
                otherbc: OrthogonalSpace | DirectSum = tensorspace[ind_other]
                if has_two_inhomogeneous:
                    bco = copy.deepcopy(bc_pair[0 if bcind == 2 else 1])
                    bco.bcs = projected_bcs[bcind - 1][j]
                    otherbc = DirectSum(cast(Composite, tensorspace[ind_other]), bco)

                newspaces = [
                    copy.deepcopy(space) for space in [otherspaces[0], otherbc]
                ]
                othertpspace = TensorProduct(
                    *newspaces,
                    _validate_bcs=False,
                    system=CartCoordSys(
                        "T",
                        (
                            newspaces[0].system.base_scalars()[0],
                            newspaces[1].system.base_scalars()[0],
                        ),
                    ),
                )
                items.append((sp.sympify(bc), othertpspace))
            axes = (1, 2, 0) if bcind == 2 else (1, 0, 2)
            stack = partial(_stack_transpose, axes=axes)

        elif len(otherspaces) == 1 and len(bcspaces) == 2:
            for bci in projected_bcs[0]:
                for bc0 in bci.orderedvals():
                    items.append((sp.sympify(bc0), otherspaces[0]))
            shape = (-1, len(projected_bcs[0]), len(projected_bcs[1]))
            stack = partial(_stack_columns_reshape, shape=shape)

        if items:
            plans.append(_LiftPlan(key, tuple(items), stack))

    return tuple(plans)


def _validate_bc_symbols(
    basespaces: Sequence[OrthogonalSpace | DirectSum], system: CoordSys
) -> None:
    """Reject boundary values written in symbols the space cannot evaluate.

    A boundary value may depend on the coordinates and on time, and on nothing
    else -- those are the only arguments the lifting has to supply. They must be
    the system's own `base_scalars()` and `base_time()`, not plain sympy symbols
    that merely share their names.

    Raises:
        ValueError: If a boundary value holds any other symbol.
    """
    # Matched on the symbols themselves, not on their names. A plain
    # `sp.Symbol("y")` written where `base_scalars()` was meant has to be
    # rejected: the corner-consistency machinery differentiates a value against
    # the base scalar, and `sin(y).diff(y_base)` is 0 with no free symbols left,
    # so such a Neumann value would be silently zeroed rather than raise.
    #
    # Equality, not identity: `BaseScalar` and `BaseTime` compare equal across
    # two equal systems, so a value may be written with the symbols of any
    # `R(dim)` of the same shape -- which a tensor product needs, since it
    # builds a system of its own.
    time = system.base_time()
    allowed = set(system.base_scalars()) | {time}
    for space in basespaces:
        if not isinstance(space, DirectSum):
            continue
        bcs = space.basespaces[1].bcs
        for val in bcs.orderedvals():
            unknown = sp.sympify(val).free_symbols - allowed
            if unknown:
                raise ValueError(
                    f"Boundary value {val} of {space.name} uses "
                    f"{sorted(map(str, unknown))}, which the space cannot "
                    f"evaluate. Boundary data may depend on the coordinates "
                    f"{sorted(map(str, allowed - {time}))} and on time "
                    f"({time}), and on nothing else -- and must be written with "
                    "the system's own symbols, e.g. `x, y = R(2).base_scalars()`, "
                    "not plain sympy symbols of the same name."
                )


def _summands(
    spaces: Sequence[OrthogonalSpace | DirectSum],
) -> list[Iterable[OrthogonalSpace]]:
    """Return, per axis, the spaces a direct sum expands into."""
    return [space if isinstance(space, DirectSum) else [space] for space in spaces]


# The per-branch stacking, as named functions rather than lambdas so that a plan
# stays inspectable and picklable.


def _stack_rows(pieces: list[Array]) -> Array:
    return jnp.array(pieces)


def _stack_columns(pieces: list[Array]) -> Array:
    return jnp.array(pieces).T


def _stack_reshape(
    pieces: list[Array], shape: tuple[int, ...], dtype: DTypeLike
) -> Array:
    return jnp.array(pieces, dtype=dtype).reshape(shape)


def _stack_transpose(pieces: list[Array], axes: tuple[int, ...]) -> Array:
    return jnp.array(pieces).transpose(axes)


def _stack_columns_reshape(pieces: list[Array], shape: tuple[int, ...]) -> Array:
    return jnp.array(pieces).T.reshape(shape)
