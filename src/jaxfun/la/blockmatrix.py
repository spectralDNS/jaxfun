from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Self, cast

import jax.numpy as jnp
from flax import nnx
from jax import Array

from jaxfun.la.diamatrix import DiaMatrix
from jaxfun.la.matrix import Matrix
from jaxfun.la.matrixprotocol import (
    BaseMatrix,
    DiaMatrixSolveMethod,
    _CacheBox,
)
from jaxfun.la.operators import GlobalArray, GlobalMatrix
from jaxfun.la.tpmatrix import (
    TPMatrices,
    TPMatrix,
    _merge_shared_factors,
    tpmats_to_kron,
)

if TYPE_CHECKING:
    from jaxfun.galerkin import (
        CartesianProductSpace,
        CartesianTensorProductSpace,
        JAXFunction,
    )
    from jaxfun.la.blockwavenumber import (
        BlockBandedWavenumberSolver,
        BlockFourierSolver,
        BlockGlobalSolver,
        BlockTriangularSolver,
        BlockWavenumberSolver,
        Pin,
    )

    type _BlockSolver = (
        BlockFourierSolver
        | BlockWavenumberSolver
        | BlockBandedWavenumberSolver
        | BlockTriangularSolver
        | BlockGlobalSolver
    )

type _SparseMatrixCache = _CacheBox[DiaMatrix]
type _SolverCache = _CacheBox[dict[tuple, _BlockSolver]]


class BlockMatrix[
    MatrixT: TPMatrix | GlobalMatrix,
    SpaceT: CartesianTensorProductSpace | CartesianProductSpace,
](BaseMatrix):
    """Shared implementation for block matrices over a Cartesian-product space.

    Works for both multidimensional CartesianTensorProductSpace and the single-
    dimensional CartesianProductSpace.

    """

    _combined_blocks: nnx.Dict
    test_space: SpaceT
    trial_space: SpaceT
    test_block_sizes: tuple[int, ...]
    trial_block_sizes: tuple[int, ...]
    shape: tuple[int, int]

    def __init__(
        self,
        mats: list[MatrixT],
        test_space: SpaceT,
        trial_space: SpaceT,
    ) -> None:
        self.mats = nnx.List(mats)
        self.test_space = test_space
        self.trial_space = trial_space
        self.test_block_sizes: tuple[int, ...] = self.test_space.block_sizes
        self.trial_block_sizes: tuple[int, ...] = self.trial_space.block_sizes
        self.shape = (sum(self.test_block_sizes), sum(self.trial_block_sizes))

        if isinstance(mats[0], TPMatrix):
            # Terms of a block that share factors are summed, which leaves
            # fewer Kronecker products to build here and to apply in solvers.
            mats = cast(
                list[MatrixT], _merge_shared_factors(cast(list[TPMatrix], mats))
            )
            self.mats = nnx.List(mats)
            _grouped: dict[str, TPMatrices] = {}
            for mat in mats:
                idx = f"{mat.global_indices[0]},{mat.global_indices[1]}"
                if idx not in _grouped:
                    _grouped[idx] = TPMatrices([cast(TPMatrix, mat)])
                else:
                    _grouped[idx].tpmats.append(cast(TPMatrix, mat))
            self._combined_blocks = nnx.Dict(
                {idx: tpmats_to_kron(list(tpm.tpmats)) for idx, tpm in _grouped.items()}
            )
        else:
            _grouped: dict[str, Matrix | DiaMatrix] = {}
            for mi in mats:
                gm = cast(GlobalMatrix, mi)
                key = f"{gm.global_indices[0]},{gm.global_indices[1]}"
                if key not in _grouped:
                    _grouped[key] = gm.data
                else:
                    _grouped[key] = _grouped[key] + gm.data
            self._combined_blocks = nnx.Dict(_grouped)

    def _matmul_array(self, w: tuple[Array, ...]) -> tuple[Array, ...]:
        shapes = self.test_space.num_dofs
        out = [jnp.zeros(shape) for shape in shapes]
        for s, block_mat in self._combined_blocks.items():
            bi, bj = map(int, s.split(","))
            out[bi] = out[bi] + (block_mat @ w[bj].ravel()).reshape(shapes[bi])
        return tuple(out)

    @property
    def dtype(self) -> jnp.dtype:
        dtype = jnp.float32
        for block_mat in self._combined_blocks.values():
            dtype = jnp.result_type(dtype, block_mat.dtype)
        return jnp.dtype(dtype)

    def _block_slice(self, bi: int, bj: int) -> tuple[slice, slice]:
        N = self.test_block_sizes
        M = self.trial_block_sizes
        return (
            slice(sum(N[:bi]), sum(N[: bi + 1])),
            slice(sum(M[:bj]), sum(M[: bj + 1])),
        )

    def todense(self) -> Array:
        """Return dense array."""
        out = jnp.zeros(self.shape)
        for s, block_mat in self._combined_blocks.items():
            bi, bj = map(int, s.split(","))
            out = out.at[self._block_slice(bi, bj)].add(block_mat.todense())
        return out

    def to_matrix(self) -> Matrix:
        """Return dense matrix object."""
        return Matrix(self.todense())

    def tosparse(self, *, tol: int = 100) -> DiaMatrix:
        """Assemble global :class:`~jaxfun.la.DiaMatrix` from all blocks.

        Works for both :class:`~jaxfun.la.DiaMatrix` and dense
        :class:`~jaxfun.la.Matrix` factor blocks.  Dense blocks are converted
        to :class:`~jaxfun.la.DiaMatrix` via
        :meth:`~jaxfun.la.DiaMatrix.from_dense` before assembly.

        The assembled matrix is cached on the instance so repeated calls are
        free.

        Args:
            tol: Near-zero elimination tolerance passed to
                :meth:`~jaxfun.la.DiaMatrix.from_dense` when any block is
                dense.  Entries smaller than ``ulp(tol)`` times the maximum
                entry are treated as zero.  Default 100.

        Returns:
            :class:`~jaxfun.la.DiaMatrix` of shape ``(total_rows, total_cols)``.
        """
        cached: _SparseMatrixCache | None = getattr(self, "_sparse_cache", None)
        if cached is not None:
            return cached.value

        test_block_sizes = [int(s) for s in self.test_block_sizes]
        trial_block_sizes = [int(s) for s in self.trial_block_sizes]
        test_starts = [sum(test_block_sizes[:i]) for i in range(len(test_block_sizes))]
        trial_starts = [
            sum(trial_block_sizes[:i]) for i in range(len(trial_block_sizes))
        ]
        total_rows = sum(test_block_sizes)
        total_cols = sum(trial_block_sizes)

        block_dias: dict[tuple[int, int], DiaMatrix] = {}
        global_offsets: set[int] = set()
        for s, block_kron in self._combined_blocks.items():
            bi, bj = map(int, s.split(","))
            if isinstance(block_kron, Matrix):
                block_dia = DiaMatrix.from_dense(block_kron.todense(), tol=tol)
            else:
                block_dia = block_kron
            block_dias[(bi, bj)] = block_dia
            shift = trial_starts[bj] - test_starts[bi]
            for k in block_dia.offsets:
                global_offsets.add(int(k) + shift)

        sorted_offsets = tuple(sorted(global_offsets))
        offset_to_idx = {k: i for i, k in enumerate(sorted_offsets)}

        dtype = jnp.result_type(*[d.data.dtype for d in block_dias.values()])
        global_data = jnp.zeros((len(sorted_offsets), total_cols), dtype=dtype)
        for (bi, bj), block_dia in block_dias.items():
            col_start = trial_starts[bj]
            shift = col_start - test_starts[bi]
            n_cols_block = trial_block_sizes[bj]
            for d_b, k_b in enumerate(block_dia.offsets):
                d_g = offset_to_idx[int(k_b) + shift]
                global_data = global_data.at[
                    d_g, col_start : col_start + n_cols_block
                ].add(block_dia.data[d_b])

        result = DiaMatrix(
            data=global_data, offsets=sorted_offsets, shape=(total_rows, total_cols)
        )
        object.__setattr__(self, "_sparse_cache", _CacheBox(result))
        return result

    def __call__(self, u: BlockArray | JAXFunction) -> BlockArray:
        """Apply block matrix to coefficient array u.

        Uses direct sparse matvec when the sparse cache has been populated
        (after a :meth:`tosparse` call); otherwise falls back to the per-block
        path.
        """
        if not isinstance(u, BlockArray):
            w = BlockArray(self.test_space, tuple_array=u.get_array())
        else:
            w = u

        sparse_box: _SparseMatrixCache | None = getattr(self, "_sparse_cache", None)
        if sparse_box is not None:
            wf = w.flatten()
            z = sparse_box.value.matvec(wf)
            return BlockArray(self.test_space, flat_array=z)

        return BlockArray(self.test_space, tuple_array=self._matmul_array(w.array))

    def __matmul__(self, u: BlockArray | JAXFunction) -> BlockArray:
        """Alias to __call__ for @ operator."""
        return self.__call__(u)

    def __len__(self) -> int:
        """Return number of rows (test space dimension)."""
        return self.shape[0]

    def solver(
        self,
        *,
        pins: Sequence[Pin] = (),
        method: DiaMatrixSolveMethod | str = DiaMatrixSolveMethod.AUTO,
        auto_threshold: int = 100,
    ) -> _BlockSolver:
        """Return a solver for this matrix, factorized on the first call.

        The matrix is factorized by
        :func:`~jaxfun.la.blockwavenumber.block_lu_factor`, with pivoting. Later
        calls with the same ``pins`` and options, including those made by
        :meth:`solve`, return the same solver.

        Args:
            pins: ``(component, index)`` pairs whose unknowns are fixed to zero,
                e.g. ``[(2, (0, 0))]`` for the constant mode of a pressure in
                component 2. Unknowns whose row and column are both zero are
                pinned automatically.
            method: One of ``"auto"``, ``"banded"``, ``"rcm"``, or
                ``"dense"``.  Default ``"auto"``.
            auto_threshold: Threshold for the ``"auto"`` method of a global
                sparse solve.  Default 100.

        Returns:
            A solver whose ``solve`` maps one right-hand side per test
            component to one solution per trial component. A
            :class:`~jaxfun.la.blockwavenumber.BlockGlobalSolver` also holds the
            pinned global matrix as ``matrix``.
        """
        from jaxfun.la.blockwavenumber import block_lu_factor

        pins = tuple((int(c), tuple(int(i) for i in index)) for c, index in pins)
        key = (pins, str(method), auto_threshold)
        box: _SolverCache | None = getattr(self, "_solver_cache", None)
        if box is None:
            box = _CacheBox({})
            object.__setattr__(self, "_solver_cache", box)
        if key not in box.value:
            box.value[key] = block_lu_factor(
                self, pins=pins, method=method, auto_threshold=auto_threshold
            )
        return box.value[key]

    def solve(
        self,
        b: BlockArray,
        *,
        pins: Sequence[Pin] = (),
        method: DiaMatrixSolveMethod | str = DiaMatrixSolveMethod.AUTO,
        auto_threshold: int = 100,
    ) -> BlockArray:  # ty:ignore[invalid-method-override]
        """Solve ``M x = b`` with the solver from :meth:`solver`.

        Args:
            b: Right-hand side, one block per test component.
            pins: ``(component, index)`` pairs whose unknowns are fixed to zero;
                see :meth:`solver`.
            method: One of ``"auto"``, ``"banded"``, ``"rcm"``, or
                ``"dense"``.  Default ``"auto"``.
            auto_threshold: Threshold for the ``"auto"`` method of a global
                sparse solve.  Default 100.

        Returns:
            The solution, one block per trial component.
        """
        solver = self.solver(pins=pins, method=method, auto_threshold=auto_threshold)
        return BlockArray(self.trial_space, tuple_array=solver.solve(b.array))

    def scale(self, alpha: complex | Array) -> Self:
        scaled = cast(
            list[MatrixT],
            [cast(GlobalMatrix | TPMatrix, m).scale(alpha) for m in self.mats],
        )
        return self.__class__(scaled, self.test_space, self.trial_space)

    def __add__(self, other: Self) -> Self:
        return self.__class__(
            list(self.mats) + list(other.mats), self.test_space, self.trial_space
        )

    def __sub__(self, other: Self) -> Self:
        scaled = cast(
            list[MatrixT],
            [cast(GlobalMatrix | TPMatrix, m).scale(-1) for m in other.mats],
        )
        return self.__class__(
            list(self.mats) + scaled, self.test_space, self.trial_space
        )


class BlockArray(nnx.Pytree):
    """Block of Array objects.

    Args:
        cartspace: descriptor for the (leaf) space.
        indexed_arrays: List of GlobalArray objects.
        flat_array: 1D Array with one entry per unknown, sum(block_sizes).
        tuple_array: tuple of Arrays for flattened space, one item
            for each space in the flattened space. This
            is, e.g., the output from forward/scalar_product.

    Attributes:
        data: nnx.List of Arrays representing each block.
        block_sizes: tuple of ints, the number of unknowns of each block.
        num_dofs: tuple of tuple of ints, the unknowns of each block per axis.
        cartspace: CartesianTensorProductSpace or CartesianProductSpace.
    """

    def __init__(
        self,
        cartspace: CartesianTensorProductSpace | CartesianProductSpace,
        indexed_arrays: list[GlobalArray] | None = None,
        flat_array: Array | None = None,
        tuple_array: tuple[Array, ...] | None = None,
    ) -> None:
        self.data: nnx.List[Array] = nnx.List([])
        self.cartspace = nnx.static(cartspace)
        self.block_sizes: tuple[int, ...] = nnx.static(self.cartspace.block_sizes)
        self.num_dofs: tuple[tuple[int, ...], ...] = nnx.static(self.cartspace.num_dofs)
        for _ in range(cartspace.num_components):
            self.data.append(jnp.zeros(()))
        if indexed_arrays is not None:
            self.accumulate(indexed_arrays)
        if flat_array is not None:
            self.accumulate(self._list_from_flat_array(flat_array))
        if tuple_array is not None:
            self.accumulate(self._list_from_tuple_array(tuple_array))

    def _broadcast_data(self) -> tuple[Array, ...]:
        return tuple(
            d if d.shape != () else jnp.broadcast_to(d, self.num_dofs[i])
            for i, d in enumerate(self.data)
        )

    @property
    def shape(self) -> tuple[int, ...]:
        return (sum(self.block_sizes),)

    @property
    def array(self) -> tuple[Array, ...]:
        return self._broadcast_data()

    def flatten(self) -> Array:
        a = [d.ravel() for d in self._broadcast_data()]
        return jnp.concatenate(tuple(a))

    def _list_from_flat_array(self, x: Array) -> list[GlobalArray]:
        s0: int = 0
        d: list[GlobalArray] = []
        for i, s1 in enumerate(self.block_sizes):
            d.append(GlobalArray(i, x[slice(s0, s0 + s1)].reshape(self.num_dofs[i])))
            s0 += s1
        return d

    def _list_from_tuple_array(self, x: tuple[Array, ...]) -> list[GlobalArray]:
        return [GlobalArray(i, xi) for i, xi in enumerate(x)]

    def accumulate(self, b: GlobalArray | list[GlobalArray]) -> None:
        b_list: list[GlobalArray] = [b] if isinstance(b, GlobalArray) else b
        for bi in b_list:
            self.data[bi.i] += bi.data

    def __len__(self) -> int:
        return self.cartspace.num_components

    def __add__(self, b: BlockArray) -> BlockArray:
        return BlockArray(
            self.cartspace, tuple_array=tuple(x + y for x, y in zip(self, b))
        )

    def __sub__(self, b: BlockArray) -> BlockArray:
        return BlockArray(
            self.cartspace, tuple_array=tuple(x - y for x, y in zip(self, b))
        )

    def __neg__(self) -> BlockArray:
        return BlockArray(self.cartspace, tuple_array=tuple(-x for x in self))

    def __mul__(self, scalar: float | complex | Array) -> BlockArray:
        return BlockArray(self.cartspace, tuple_array=tuple(scalar * x for x in self))

    def __rmul__(self, scalar: float | complex | Array) -> BlockArray:
        return BlockArray(self.cartspace, tuple_array=tuple(scalar * x for x in self))

    def __iter__(self):
        return iter(self._broadcast_data())

    def __getitem__(self, i: int) -> Array:
        return self._broadcast_data()[i]
