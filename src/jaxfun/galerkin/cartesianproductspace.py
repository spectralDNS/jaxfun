from __future__ import annotations

import copy
import math
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, Literal, Self, cast, overload

if TYPE_CHECKING:
    from jaxfun.pinns.nnspaces import CartesianNNSpace, NNSpace

import jax
import jax.numpy as jnp
from jax import Array

from jaxfun.coordinates import CoordSys
from jaxfun.galerkin.composite import DirectSum, _compose_name
from jaxfun.galerkin.orthogonal import OrthogonalSpace
from jaxfun.galerkin.tensorproductspace import (
    DirectInstantiationWarning,
    TensorProductSpace,
    _derived_name,
    multiplication_sign,
)
from jaxfun.sharding import physical_sharding, spectral_sharding
from jaxfun.typing import MeshKind, RankTag, TauBasis, TestSpaceKind

type MultiDimensionalSpace = TensorProductSpace | CartesianTensorProductSpace
type OneDimensionalSpace = OrthogonalSpace | DirectSum | CartesianProductSpace

# Sentinel restricting CartesianProductSpace/CartesianTensorProductSpace
# creation to the CartesianProduct() factory — a Cartesian product space
# should only ever result from the Cartesian product operation, not be
# assembled by hand.
_cartesianproduct_token = object()


@overload
def CartesianProduct(
    *basespaces: NNSpace,
    name: str | None = None,
    rank: int | RankTag = RankTag.NONE,
) -> CartesianNNSpace: ...
@overload
def CartesianProduct(
    *basespaces: MultiDimensionalSpace,
    name: str | None = None,
    rank: Literal[1, RankTag.VECTOR],
) -> VectorTensorProductSpace: ...
@overload
def CartesianProduct(
    *basespaces: MultiDimensionalSpace,
    name: str | None = None,
    rank: int | RankTag = RankTag.NONE,
) -> CartesianTensorProductSpace: ...
@overload
def CartesianProduct(
    *basespaces: OneDimensionalSpace,
    name: str | None = None,
    rank: int | RankTag = RankTag.NONE,
) -> CartesianProductSpace: ...
def CartesianProduct(
    *basespaces: Any,
    name: str | None = None,
    rank: int | RankTag = RankTag.NONE,
) -> CartesianTensorProductSpace | CartesianProductSpace | CartesianNNSpace:
    """Factory returning the appropriate Cartesian product space.

    Returns CartesianNNSpace for NNSpace components, CartesianProductSpace for
    1D spectral components, VectorTensorProductSpace when rank==1, and
    CartesianTensorProductSpace otherwise.

    Args:
        *basespaces: Component spaces (all must have the same ndim).
        name: Label for the Cartesian product space; defaults to the
            composition of the component names (e.g. "V0×V1").
        rank: Rank of the Cartesian (tensor) product space.

    Returns:
        CartesianNNSpace, CartesianTensorProductSpace, CartesianProductSpace, or
        VectorTensorProductSpace instance.
    """
    # lazy — avoids circular import between galerkin and pinns subpackages
    from jaxfun.pinns.nnspaces import (
        CartesianNNSpace as _CartesianNNSpace,
        NNSpace as _NNSpace,
    )

    rank_tag = RankTag(rank) if isinstance(rank, int) else rank
    basespaces_list = [copy.deepcopy(space) for space in basespaces]
    if any(isinstance(b, _CartesianNNSpace) for b in basespaces_list):
        raise TypeError(
            "Nesting a CartesianNNSpace inside CartesianProduct() is not "
            "supported — pass its component NNSpace objects directly instead."
        )
    if basespaces_list and all(isinstance(b, _NNSpace) for b in basespaces_list):
        return _CartesianNNSpace(*basespaces_list, name=name, rank=rank_tag)
    if all(basespace.ndim == 1 for basespace in basespaces_list):
        return CartesianProductSpace(
            *cast(list[OneDimensionalSpace], basespaces_list),
            name=name,
            rank=rank_tag,
            _token=_cartesianproduct_token,
        )
    assert all(basespace.ndim > 1 for basespace in basespaces_list)
    assert len({b.ndim for b in basespaces_list}) == 1

    if rank_tag == RankTag.VECTOR:
        return VectorTensorProductSpace(
            *cast(list[MultiDimensionalSpace], basespaces_list),
            name=name,
            rank=RankTag.VECTOR,
            _token=_cartesianproduct_token,
        )
    return CartesianTensorProductSpace(
        *cast(list[MultiDimensionalSpace], basespaces_list),
        name=name,
        rank=rank_tag,
        _token=_cartesianproduct_token,
    )


class CartesianBaseSpace(ABC):
    """Abstract space for all Cartesian classes."""

    is_transient = False
    basespaces: Sequence[OneDimensionalSpace | MultiDimensionalSpace]
    name: str
    composition: str
    _rank: RankTag

    @abstractmethod
    def __iter__(self) -> Iterator[Any]:
        """return iterator over basespaces"""

    @abstractmethod
    def __getitem__(self, i: int) -> Any:
        """Return component space i."""

    @abstractmethod
    def flatten(self) -> list[Any]:
        """Return flattened list of all component TensorProductSpace objects."""

    @abstractmethod
    def get_homogeneous(self) -> Self:
        """Return self as homogeneous space"""

    @abstractmethod
    def get_orthogonal(self) -> Self:
        """Return orthogonal version of self"""

    def get_testspace(
        self,
        kind: TestSpaceKind | str = TestSpaceKind.GALERKIN,
        name: str | None = None,
        tau_basis: TauBasis | None = None,
        order: int | None = None,
    ) -> Self:
        """Return the Cartesian product of every component's test space of `kind`.

        Each component contributes its own ``get_testspace(kind)``, nested
        Cartesian products included, and the product keeps its rank. It is this
        space itself when every component is its own test space and no `name`
        is given. Components that need test spaces of different orders, such
        as velocity and pressure, are tested by the `CartesianProduct` of their
        own test spaces.

        Args:
            kind: Test space kind, e.g. ``"G"``, ``"PG"``, ``"GR"`` or ``"tau"``.
            name: Name of the test space; defaults to this space's name, or,
                if that is only its composition, to the composition of the
                test spaces.
            tau_basis: The tau polynomials of the ``"tau"`` test space, given
                to every component. See `TauRecombined`.
            order: The order of the Petrov-Galerkin test functions, given to
                every component; by default each axis's number of boundary
                conditions.
        """
        # Components mix 1D, tensor-product and Cartesian product spaces.
        spaces: list[Any] = [
            space.get_testspace(kind, tau_basis=tau_basis, order=order)
            for space in self.basespaces
        ]
        if name is None and all(
            s is t for s, t in zip(spaces, self.basespaces, strict=True)
        ):
            return self
        return cast(
            Self,
            CartesianProduct(
                *spaces,
                name=_derived_name(self) if name is None else name,
                rank=self.rank,
            ),
        )

    @abstractmethod
    def evaluate_mesh(
        self,
        u: Array | tuple[Array, ...],
        kind: MeshKind | str = MeshKind.QUADRATURE,
        N: Any = None,
    ) -> Array: ...

    @abstractmethod
    def backward(
        self,
        u: Array | tuple[Array, ...],
        N: Any = None,
    ) -> Array: ...

    @abstractmethod
    def backward_primitive(
        self,
        u: Array | tuple[Array, ...],
        k: Any,
        N: Any = None,
    ) -> Array: ...

    def __len__(self) -> int:
        """Return number of subspaces."""
        return len(self.basespaces)

    @property
    def num_components(self) -> int:
        """Return total number of scalar components."""
        return len(self.flatten())

    @property
    def rank(self) -> RankTag:
        """Return tensor rank (1 for vector fields, -1 for composite)."""
        return self._rank

    @property
    def ndim(self) -> int:
        """Return spatial dimension."""
        return self.basespaces[0].ndim

    @property
    def dim(self) -> int:
        """Return the dimension of the space, the number of basis functions."""
        return sum(space.dim for space in self.flatten())

    @property
    def block_sizes(self) -> tuple[int, ...]:
        """Return the number of unknown coefficients per component."""
        return tuple(math.prod(nd) for nd in self.num_dofs)

    @property
    def num_dofs(self) -> tuple[tuple[int, ...], ...]:
        """Return the number of unknown coefficients per component and axis."""
        result = []
        for space in self.flatten():
            nd = space.num_dofs
            result.append((nd,) if isinstance(nd, int) else nd)
        return tuple(result)

    @property
    def is_homogeneous(self) -> bool:
        """Return True if no component carries inhomogeneous boundary data."""
        return all(space.is_homogeneous for space in self.basespaces)

    @property
    def is_orthogonal(self) -> bool:
        """Return True if underlying bases are all orthogonal."""
        return all(space.is_orthogonal for space in self.basespaces)

    @property
    def shape(self) -> Any:
        """Return physical-space shape for each subspace."""
        return tuple(space.shape for space in self.basespaces)

    def evaluate(self, x: Array, c: tuple[Array, ...]) -> Array:
        """Evaluate each component at scattered points and stack into one Array."""
        return jnp.array(
            [space.evaluate(x, c[i]) for i, space in enumerate(self.flatten())]
        )

    def forward(self, u: Array) -> tuple[Array, ...]:
        """Forward transform each physical component into spectral space."""
        return tuple(space.forward(u[i]) for i, space in enumerate(self.flatten()))

    def scalar_product(self, u: Array) -> tuple[Array, ...]:
        """Return scalar products along each axis for all components."""
        return tuple(
            space.scalar_product(u[i]) for i, space in enumerate(self.flatten())
        )

    def to_orthogonal(self, c: tuple[Array, ...]) -> tuple[Array, ...]:
        """Convert coefficients to orthogonal basis."""
        return tuple(
            space.to_orthogonal(c[i]) for i, space in enumerate(self.flatten())
        )

    def from_orthogonal(self, c: tuple[Array, ...]) -> tuple[Array, ...]:
        """Convert coefficients from orthogonal basis."""
        return tuple(
            space.from_orthogonal(c[i]) for i, space in enumerate(self.flatten())
        )


class CartesianTensorProductSpace(CartesianBaseSpace):
    """Composite tensor product space for ND (ndim > 1) problems.

    Holds a tuple of TensorProductSpace (or DirectSumTPS) components, such as
    used for vector-valued or mixed-variable formulations on multi-dimensional
    domains (e.g. Stokes equations in 2D/3D).

    Attributes:
        basespaces: List of component tensor product spaces.
        system: Shared coordinate system.
        name: Label; defaults to `composition`.
        composition: Joined printable representation.
        leaf: CartesianTensorProductSpace this space is part of or self.
    """

    is_transient = False
    basespaces: Sequence[MultiDimensionalSpace]

    def __init__(
        self,
        *basespaces: MultiDimensionalSpace,
        name: str | None = None,
        rank: int | RankTag = RankTag.NONE,
        _token: object = None,
    ) -> None:
        if _token is not _cartesianproduct_token:
            warnings.warn(
                f"{type(self).__name__} should be created via CartesianProduct(), "
                "not instantiated directly — a Cartesian product space is normally "
                "the result of the Cartesian product operation.",
                DirectInstantiationWarning,
                stacklevel=2,
            )
        from jaxfun.galerkin import DirectSumTPS

        self.basespaces = list(basespaces)
        self.system: CoordSys = self.basespaces[0].system
        self.composition = _compose_name(multiplication_sign, self.basespaces)
        self.name = name if name is not None else self.composition
        self._spectral_sharding = spectral_sharding if len(jax.devices()) > 1 else None
        self._physical_sharding = physical_sharding if len(jax.devices()) > 1 else None
        self._rank = RankTag(rank) if isinstance(rank, int) else rank
        self.leaf: CartesianTensorProductSpace = self

        for space in self.basespaces:
            space.leaf = self

        for i, space in enumerate(self.flatten()):
            space.global_index = i
            space.leaf = self
            if isinstance(space, DirectSumTPS):
                for tpspace in space.tpspaces.values():
                    tpspace.global_index = i
                    tpspace.leaf = self

        self.mesh = self.basespaces[0].mesh
        self.num_quad_points = self.basespaces[0].num_quad_points

    def __iter__(self) -> Iterator[MultiDimensionalSpace]:
        """Iterate over component spaces."""
        return iter(self.basespaces)

    def __getitem__(self, i: int) -> MultiDimensionalSpace:
        """Return component space i."""
        return self.basespaces[i]

    def flatten(self) -> list[TensorProductSpace]:
        """Return flattened list of all component TensorProductSpace objects."""
        spaces: list[TensorProductSpace] = []
        for space in self.basespaces:
            if isinstance(space, CartesianTensorProductSpace):
                spaces.extend(space.flatten())
            else:
                spaces.append(space)
        return spaces

    def get_homogeneous(self) -> CartesianTensorProductSpace:
        from .tensorproductspace import DirectSumTPS

        if self.is_homogeneous:
            return self
        f = []
        for space in self.basespaces:
            f.append(
                space.get_homogeneous()
                if isinstance(space, DirectSumTPS | CartesianTensorProductSpace)
                else space
            )
        return CartesianProduct(*f, name=_derived_name(self, "_h"), rank=self.rank)

    def get_orthogonal(self) -> CartesianTensorProductSpace:
        if self.is_orthogonal:
            return self
        orthogonal_spaces = [space.get_orthogonal() for space in self.basespaces]
        return CartesianProduct(
            *orthogonal_spaces, name=_derived_name(self, "_o"), rank=self.rank
        )

    def evaluate_mesh(
        self,
        u: Array | tuple[Array, ...],
        kind: MeshKind | str = MeshKind.QUADRATURE,
        N: tuple[int | None, ...] | None = None,
    ) -> Array:
        """Evaluate each component on a mesh and stack into one Array.

        Args:
            u: input coefficients.
            kind: Mesh type for backward evaluation (MeshKind.QUADRATURE or
                MeshKind.UNIFORM).
            N: Number of physical points along each axis.

        Note:
            All basespaces must use the same number of points in physical space.

        """
        results = []
        for i, space in enumerate(self.flatten()):
            results.append(space.evaluate_mesh(u[i], kind=kind, N=N))
        return jnp.stack(results)

    def backward(
        self,
        u: Array | tuple[Array, ...],
        N: tuple[int | None, ...] | None = None,
    ) -> Array:
        """Backward transform per-component spectral coefficients to physical
        space.

        Args:
            u: input coefficients
            N: Number of physical points along each axis.

        Note:
            All basespaces must use the same number of points in physical space.

        """
        coeffs = [space.backward(u[i], N=N) for i, space in enumerate(self.flatten())]
        return jnp.stack(coeffs)

    def backward_primitive(
        self,
        u: Array | tuple[Array, ...],
        k: tuple[tuple[int, ...], ...],
        N: tuple[int | None, ...] | None = None,
    ) -> Array:
        """Backward primitive transform for all components.

        Args:
            u: input coefficients
            k: tuple of the number of derivatives for each direction. One
                tuple item for each basespace.
            N: Number of physical points along each axis.

        Note:
            All basespaces must use the same number of points in physical space.
        """
        coeffs = [
            space.backward_primitive(u[i], k=k[i], N=N)
            for i, space in enumerate(self.flatten())
        ]
        return jnp.stack(coeffs)


class CartesianProductSpace(CartesianBaseSpace):
    """Composite 1D function space (Cartesian product of OrthogonalSpace objects).

    Represents a tuple of 1D spaces for mixed-variable formulations on 1D
    domains (e.g. a 1D Stokes-type problem).

    Attributes:
        basespaces: List of component 1D spaces.
        system: Shared coordinate system.
        name: Label; defaults to `composition`.
        composition: Joined printable representation.
        leaf: CartesianProductSpace this space is part of or self.
    """

    is_transient = False
    basespaces: Sequence[OneDimensionalSpace]
    _rank: RankTag

    def __init__(
        self,
        *basespaces: OneDimensionalSpace,
        name: str | None = None,
        rank: int | RankTag = RankTag.NONE,
        _token: object = None,
    ) -> None:
        if _token is not _cartesianproduct_token:
            warnings.warn(
                "CartesianProductSpace should be created via CartesianProduct(), "
                "not instantiated directly — a Cartesian product space is normally "
                "the result of the Cartesian product operation.",
                DirectInstantiationWarning,
                stacklevel=2,
            )
        self.basespaces = list(basespaces)
        self.system: CoordSys = self.basespaces[0].system
        self.composition = _compose_name(multiplication_sign, self.basespaces)
        self.name = name if name is not None else self.composition
        self._rank = RankTag(rank) if isinstance(rank, int) else rank
        self.leaf: CartesianProductSpace = self

        for space in self.basespaces:
            space.leaf = self

        for i, space in enumerate(self.flatten()):
            space.global_index = i
            space.leaf = self
            if isinstance(space, DirectSum):
                for subspace in space.basespaces:
                    subspace.global_index = i
                    subspace.leaf = self

        self.mesh = self.basespaces[0].mesh
        self.num_quad_points = self.basespaces[0].num_quad_points

    def __iter__(self) -> Iterator[OneDimensionalSpace]:
        """Iterate over component spaces."""
        return iter(self.basespaces)

    def __getitem__(self, i: int) -> OneDimensionalSpace:
        """Return component space i."""
        return self.basespaces[i]

    def flatten(self) -> list[OrthogonalSpace | DirectSum]:
        """Return flattened list of all component 1D spaces."""
        spaces: list[OrthogonalSpace | DirectSum] = []
        for space in self.basespaces:
            if isinstance(space, CartesianProductSpace):
                spaces.extend(space.flatten())
            else:
                spaces.append(space)
        return spaces

    @property
    def ndim(self) -> int:
        """Return spatial dimension (always 1)."""
        return 1

    def get_homogeneous(self) -> CartesianProductSpace:
        if self.is_homogeneous:
            return self
        f = []
        for space in self.basespaces:
            f.append(
                space.get_homogeneous()
                if isinstance(space, DirectSum | CartesianProductSpace)
                else space
            )
        return CartesianProduct(*f, name=_derived_name(self, "_h"), rank=self.rank)

    def get_orthogonal(self) -> CartesianProductSpace:
        if self.is_orthogonal:
            return self
        orthogonal_spaces = [space.get_orthogonal() for space in self.basespaces]
        return CartesianProduct(
            *orthogonal_spaces, name=_derived_name(self, "_o"), rank=self.rank
        )

    def evaluate_mesh(
        self,
        u: Array | tuple[Array, ...],
        kind: MeshKind | str = MeshKind.QUADRATURE,
        N: int | None = None,
    ) -> Array:
        """Evaluate each component on a mesh and stack into one Array.

        Args:
            u: input coefficients.
            kind: Mesh type for backward evaluation (MeshKind.QUADRATURE or
                MeshKind.UNIFORM).
            N: Number of physical points along each axis.

        Note:
            All basespaces must use the same number of points in physical space.

        """
        results = []
        for i, space in enumerate(self.flatten()):
            results.append(space.evaluate_mesh(u[i], kind=kind, N=N))
        return jnp.stack(results)

    def backward(
        self,
        u: Array | tuple[Array, ...],
        N: int | None = None,
    ) -> Array:
        """Backward transform per-component spectral coefficients to physical
        space.

        Args:
            u: input coefficients
            N: Number of physical points.

        Note:
            All basespaces must use the same number of points in physical space.

        """
        coeffs = [space.backward(u[i], N=N) for i, space in enumerate(self.flatten())]
        return jnp.stack(coeffs)

    def backward_primitive(
        self,
        u: Array | tuple[Array, ...],
        k: tuple[int, ...],
        N: int | None = None,
    ) -> Array:
        """Backward primitive transform for all components.

        Args:
            u: input coefficients
            k: tuple of the number of derivatives for each space.
            N: Number of physical points.

        Note:
            All basespaces must use the same number of points in physical space.
        """
        coeffs = [
            space.backward_primitive(u[i], k=k[i], N=N)
            for i, space in enumerate(self.flatten())
        ]
        return jnp.stack(coeffs)


class VectorTensorProductSpace(CartesianTensorProductSpace):
    """Vector-valued tensor product space (rank-1 CartesianTensorProductSpace)."""

    def __iter__(self) -> Iterator[TensorProductSpace]:
        """Iterate over component spaces."""
        return iter(cast(list[TensorProductSpace], self.basespaces))

    def __getitem__(self, i: int) -> TensorProductSpace:
        """Return component space i."""
        return cast(list[TensorProductSpace], self.basespaces)[i]
