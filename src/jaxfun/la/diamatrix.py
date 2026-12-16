from __future__ import annotations

import math
import os
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple, TypedDict, overload

import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from flax import nnx

from jaxfun.la.matrixprotocol import (
    BaseMatrix,
    DiaMatrixSolveMethod,
    _CacheBox,
    _proportionality,
    pin_value_to_scalar,
)

if TYPE_CHECKING:
    from jaxfun.galerkin import JAXFunction
    from jaxfun.la import Matrix
    from jaxfun.la.matrix import LUFactors as DenseLUFactors
    from jaxfun.la.pinned import PinnedDiaMatrix

Array = jax.Array


class _LUCache(TypedDict):
    banded: dict[bool, LUFactors]
    dense: DenseLUFactors | None


def _new_lu_cache() -> _LUCache:
    return {"banded": {}, "dense": None}


class _RCMResult(NamedTuple):
    matrix: DiaMatrix
    perm: Array
    inv_perm: Array


class _RCMSolveEntry(NamedTuple):
    lu: LUFactors
    perm: Array
    inv_perm: Array


type _RCMSolveCache = dict[bool, _RCMSolveEntry]


def _new_rcm_solve_cache() -> _RCMSolveCache:
    return {}


class DenseIndexingWarning(UserWarning):
    """Warning raised when DiaMatrix indexing must materialize dense output."""


def _normalize_index(idx, size: int):
    """Normalize an int/slice/array index into either scalar or 1-D JAX indices."""
    if isinstance(idx, int):
        idx = idx + size if idx < 0 else idx
        return min(max(idx, 0), size - 1)

    if isinstance(idx, slice):
        return jnp.arange(size, dtype=jnp.int32)[idx]

    # Array / traced scalar / advanced index.
    idx = jnp.asarray(idx, dtype=jnp.int32)
    idx = jnp.where(idx < 0, idx + size, idx)
    # jax clips out-of-bounds indices to the edge of the array.
    return jnp.clip(idx, 0, size - 1)


def _is_full_slice(key) -> bool:
    return (
        isinstance(key, slice)
        and key.start is None
        and key.stop is None
        and key.step is None
    )


def _warn_dense_indexing() -> None:
    warnings.warn(
        "DiaMatrix indexing materializes dense output for this key.",
        DenseIndexingWarning,
        stacklevel=3,
    )


def _solve_diagonal(diagonal: Array, b: Array, axis: int) -> Array:
    """Solve a main-diagonal system along one axis."""
    if b.ndim == 1:
        return b / diagonal
    if diagonal.shape == b.shape:
        return b / diagonal
    if diagonal.size == b.size and diagonal.shape[0] != b.shape[axis % b.ndim]:
        return (b.reshape((-1,)) / diagonal.reshape((-1,))).reshape(b.shape)
    axis = axis % b.ndim
    shape = [1] * b.ndim
    shape[axis] = diagonal.shape[0]
    return b / diagonal.reshape(tuple(shape))


@nnx.dataclass
class DiaMatrix(BaseMatrix):
    """Diagonal storage (DIA) sparse matrix, compatible with scipy.sparse.dia.

    Format:
        - ``offsets`` : 1D int array of diagonal offsets (0 = main, +k = k-th
          superdiagonal, -k = k-th subdiagonal).
        - ``data`` : float array of shape ``(n_diags, n_cols)`` with diagonals
          stored column-aligned. For diagonal with offset ``k``, the entry in
          column ``j`` is ``A[j - k, j]``.  Columns where the diagonal falls
          outside the matrix are stored as zero.

    Column-aligned storage rules:
        * ``k >= 0`` : valid columns are ``k .. min(m, n+k)-1``;
          ``data[i, k:k+length] = diag_values``.
        * ``k < 0``  : valid columns are ``0 .. min(m, n+k)-1``;
          ``data[i, 0:length]   = diag_values``.

    Attributes:
        data: Float array of shape ``(n_diags, n_cols)`` holding the stored
            diagonals in column-aligned format.
        offsets: Tuple of diagonal offsets corresponding to rows in ``data``.
        shape: ``(n, m)`` shape of the represented matrix.
        _lu_cache: Private ``dict[bool, LUFactors]`` populated on the first
            call to :meth:`lu_factor`.  Keyed by the ``pivot`` flag so the
            no-pivot and pivoting factorisations are cached independently.
            Stored via ``object.__setattr__`` so it is invisible to JAX's
            pytree machinery and does not affect JIT tracing or compilation.

    Example (tridiagonal 3x3):
    >>> import jax.numpy as jnp
    >>> a = jnp.array([[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]])
    >>> A = DiaMatrix.from_dense(a, offsets=(-1, 0, 1))
    >>> A.matvec(jnp.ones(3))
    Array([1., 0., 1.], dtype=float32)

    Example (non-square 4x6, tridiagonal-like):
    >>> A = diags(
    ...     [jnp.ones(3), -2 * jnp.ones(4), jnp.ones(4)],
    ...     offsets=(-1, 0, 1),
    ...     shape=(4, 6),
    ... )
    >>> A.data.shape
    (3, 6)
    """

    data: Array
    offsets: tuple[int, ...]
    shape: tuple[int, int]
    is_zero = False

    def __post_init__(self) -> None:
        n, m = self.shape
        total = 0
        for k in self.offsets:
            total += min(n - max(0, -k), m - max(0, k))
        self._size = total

    @classmethod
    def from_dense(
        cls,
        a: Array,
        offsets: tuple[int, ...] | None = None,
        tol: int = 100,
    ) -> DiaMatrix:
        """Build a DiaMatrix from a dense 2-D array.

        Args:
            a: Dense matrix of shape ``(n, m)``. A traced ``a`` needs ``offsets``.
            offsets: Which diagonals to store.  Defaults to all diagonals
                with an entry larger than ``tol`` ulps of the largest entry.
            tol: See ``offsets``; 0 keeps every diagonal with a nonzero entry.
        """
        import numpy as np

        # Concrete input is sliced on the host: the device path below compiles
        # anew for every shape, which dominates for the small matrices built
        # once at setup.
        if offsets is None or not isinstance(a, jax.core.Tracer):
            a_np = np.asarray(a)
            n, m = a_np.shape
            if offsets is None:
                max_abs = np.abs(a_np).max()
                atol = (np.nextafter(max_abs, max_abs + 1) - max_abs) * tol
                offsets = tuple(
                    k
                    for k in range(-(n - 1), m)
                    if np.any(np.abs(a_np.diagonal(k)) > atol)
                )

            if not offsets:
                empty = jnp.zeros((0, m), dtype=a_np.dtype)
                return cls(data=empty, offsets=(), shape=(n, m))

            if offsets == (0,) and n == m:
                return DiagonalMatrix(jnp.asarray(np.diag(a_np)))

            data = np.zeros((len(offsets), m), dtype=a_np.dtype)
            for p, k in enumerate(offsets):
                col_start = max(0, k)
                row_start = max(0, -k)
                diag_len = min(m - col_start, n - row_start)
                if diag_len > 0:
                    rows = np.arange(row_start, row_start + diag_len)
                    cols = np.arange(col_start, col_start + diag_len)
                    data[p, col_start : col_start + diag_len] = a_np[rows, cols]
            return cls(data=jnp.asarray(data), offsets=offsets, shape=(n, m))

        n, m = a.shape

        if not offsets:
            empty = jnp.zeros((0, m), dtype=a.dtype)
            return cls(data=empty, offsets=(), shape=(n, m))

        if offsets == (0,) and n == m:
            return DiagonalMatrix(jnp.diag(a))

        offsets_arr = jnp.asarray(offsets, dtype=int)
        j = jnp.arange(m)

        def _extract(k: Array) -> Array:
            row = j - k
            valid = (row >= 0) & (row < n)
            safe_row = jnp.where(valid, row, 0)
            return jnp.where(valid, a[safe_row, j], jnp.zeros((), dtype=a.dtype))

        sdata = jax.vmap(_extract)(offsets_arr)  # (n_diags, m)
        return cls(data=sdata, offsets=offsets, shape=(n, m))

    @jax.jit(static_argnums=(2,))
    def matvec(self, x: Array, axis: int = 0) -> Array:
        """Multiply ``A`` along ``axis`` of ``x``.

        Args:
            x:    Input array.  ``x.shape[axis]`` must equal ``m``.
            axis: The axis of ``x`` along which the matrix acts.  The output
                  has the same shape as ``x`` except ``shape[axis]`` becomes
                  ``n``.

        For a 1-D ``x`` the ``axis`` argument is ignored and the result is
        the plain matrix-vector product ``A @ x`` of shape ``(n,)``.

        Examples::

            A.matvec(x)  # x shape (m,)      → (n,)
            A.matvec(X, axis=0)  # X shape (m, k)    → (n, k)
            A.matvec(X, axis=1)  # X shape (k, m)    → (k, n)
            A.matvec(T, axis=2)  # T shape (a, b, m) → (a, b, n)
        """
        n, m = self.shape
        offsets_arr = jnp.array(self.offsets, dtype=int)

        if x.ndim == 1:
            # v[p, j] = data[p, j] * x[j]  contributes to output row  i = j - k_p,
            # i.e.  y_p[i] = v[p, i + k_p].
            # Pad left and right by (n-1) zeros so that a window starting at
            # index  k + (n-1)  of size n always lands inside the padded array
            # for any valid offset k ∈ [-(n-1), m-1].
            v = self.data * x[None, :]  # (n_diags, m)
            v_pad = jnp.pad(v, ((0, 0), (n - 1, n - 1)))  # (n_diags, m+2n-2)

            def _extract_1d(args: tuple) -> Array:
                v_row, k = args
                return jax.lax.dynamic_slice(v_row, (k + n - 1,), (n,))

            contribs = jax.vmap(_extract_1d)((v_pad, offsets_arr))  # (n_diags, n)
            return contribs.sum(axis=0)

        axis = axis % x.ndim
        x_moved = jnp.moveaxis(x, axis, 0)
        rest_shape = x_moved.shape[1:]
        ncols_rest = x_moved.size // m
        x2d = x_moved.reshape(m, ncols_rest)  # (m, batch)

        # Same idea in 2-D: v[p, j, b] = data[p, j] * x2d[j, b].
        v = self.data[:, :, None] * x2d[None, :, :]  # (n_diags, m, batch)
        v_pad = jnp.pad(v, ((0, 0), (n - 1, n - 1), (0, 0)))  # (n_diags, m+2n-2, batch)

        def _extract_nd(args: tuple) -> Array:
            v_row, k = args  # (m+2n-2, batch), scalar
            return jax.lax.dynamic_slice(v_row, (k + n - 1, 0), (n, ncols_rest))

        contribs = jax.vmap(_extract_nd)((v_pad, offsets_arr))  # (n_diags, n, batch)
        y2d = contribs.sum(axis=0)  # (n, batch)
        y_moved = y2d.reshape((n,) + rest_shape)
        return jnp.moveaxis(y_moved, 0, axis)

    @jax.jit(static_argnums=(2,))
    def rmatvec(self, x: Array, axis: int = -1) -> Array:
        """Multiply ``x @ A`` contracting ``axis`` of ``x`` against rows of ``A``.

        Symmetric dual of :meth:`matvec`: where ``matvec`` maps column indices
        of ``A`` to row indices, ``rmatvec`` maps row indices of ``A`` to
        column indices.

        Args:
            x: Input array.  ``x.shape[axis]`` must equal ``n``
                   (number of rows of ``A``).
            axis:  The axis of ``x`` to contract.  The output has the same
                   shape as ``x`` except ``shape[axis]`` becomes ``m``
                   (number of columns of ``A``).

        For a 1-D ``x`` the ``axis`` argument is ignored.

        Examples::

            A.rmatvec(x)  # x shape (n,)      → (m,)
            A.rmatvec(X, axis=-1)  # X shape (k, n)    → (k, m)
            A.rmatvec(X, axis=0)  # X shape (n, k)    → (m, k)

        Implementation note:
            ``y[j] = Σ_p data[p, j] * x[j - k_p]``.  Pad ``x`` by
            ``(m-1, m-1)`` zeros so that
            ``dynamic_slice(x_pad, (m-1) - k, m)`` always lands in-bounds
            for any offset ``k ∈ [-(n-1), m-1]``.
        """
        n, m = self.shape
        offsets_arr = jnp.array(self.offsets, dtype=int)

        if x.ndim == 1:
            # y[j] = sum_p data[p,j] * x[j - k_p]
            x_pad = jnp.pad(x, (m - 1, m - 1))  # length n + 2(m-1)

            def _extract_1d(args: tuple) -> Array:
                v_row, k = args
                sliced = jax.lax.dynamic_slice(x_pad, ((m - 1) - k,), (m,))
                return v_row * sliced

            contribs = jax.vmap(_extract_1d)((self.data, offsets_arr))  # (n_diags, m)
            return contribs.sum(axis=0)

        axis = axis % x.ndim
        x_moved = jnp.moveaxis(x, axis, -1)  # (..., n)
        rest_shape = x_moved.shape[:-1]
        batch = x_moved.size // n
        x2d = x_moved.reshape(batch, n)  # (batch, n)

        # Pad last axis: (batch, n) → (batch, n + 2(m-1))
        x_pad = jnp.pad(x2d, ((0, 0), (m - 1, m - 1)))

        def _extract_nd(args: tuple) -> Array:
            v_row, k = args  # v_row: (m,), k: scalar
            sliced = jax.lax.dynamic_slice(x_pad, (0, (m - 1) - k), (batch, m))
            return v_row[None, :] * sliced  # (batch, m)

        contribs = jax.vmap(_extract_nd)(
            (self.data, offsets_arr)
        )  # (n_diags, batch, m)
        result2d = contribs.sum(axis=0)  # (batch, m)
        result_moved = result2d.reshape(rest_shape + (m,))
        return jnp.moveaxis(result_moved, -1, axis)

    @jax.jit
    def todense(self) -> Array:
        """Return the equivalent dense ``(n, m)`` array."""
        # return self.matvec(jnp.eye(self.shape[1], dtype=self.data.dtype), axis=0) # expensive  # noqa: E501

        n, m = self.shape
        j = jnp.arange(m)

        def _add_diag(acc: Array, args: tuple) -> tuple:
            d, k = args
            row = j - k
            valid = (row >= 0) & (row < n)
            safe_row = jnp.where(valid, row, 0)
            vals = jnp.where(valid, d, jnp.zeros((), dtype=self.data.dtype))
            return acc.at[safe_row, j].add(vals), None

        A, _ = jax.lax.scan(
            _add_diag,
            jnp.zeros((n, m), dtype=self.data.dtype),
            (self.data, jnp.array(self.offsets, dtype=int)),
        )
        return A

    def proportionality(
        self, other: BaseMatrix, /, *, rtol: float | None = None
    ) -> complex | None:
        """Return ``c`` with ``self == c * other`` up to rounding, else ``None``.

        As `BaseMatrix.proportionality`. Against another `DiaMatrix` it
        compares the stored diagonals, without forming either matrix densely.
        """
        if not isinstance(other, DiaMatrix):
            return super().proportionality(other, rtol=rtol)
        if self.shape != other.shape:
            return None
        offsets = sorted(set(self.offsets) | set(other.offsets))
        return _proportionality(self._band(offsets), other._band(offsets), rtol)

    def _band(self, offsets: Sequence[int]) -> np.ndarray:
        """The diagonals at `offsets`, zero where not stored or outside the matrix.

        Slots outside the matrix are documented as zero, but the matrix kernels
        mask them rather than trust it, and so does this.
        """
        n, m = self.shape
        data = np.asarray(self.data)
        band = np.zeros((len(offsets), m), dtype=data.dtype)
        j = np.arange(m)
        for i, k in enumerate(offsets):
            if k in self.offsets:
                valid = (j - k >= 0) & (j - k < n)
                band[i, valid] = data[self.offsets.index(k), valid]
        return band

    def tosparse(self, *, tol: int = 100) -> DiaMatrix:  # noqa: ARG002
        """Return self. The *tol* parameter is accepted for API uniformity with
        :meth:`~jaxfun.la.Matrix.tosparse` but has no effect."""
        return self

    def to_matrix(self) -> Matrix:
        """Convert this DiaMatrix to a dense Matrix."""
        from .matrix import Matrix

        return Matrix(self.todense())

    def to_scipy(self):
        """Return a ``scipy.sparse.dia_matrix`` equivalent of this matrix."""
        import numpy as np
        from scipy.sparse import dia_matrix

        return dia_matrix(
            (np.asarray(self.data), np.array(self.offsets, dtype=np.int32)),
            shape=self.shape,
        )

    def lu_factor(self, *, pivot: bool = False) -> LUFactors:
        """Compute a banded LU factorisation of this (square) matrix.

        The result is cached on the matrix instance (keyed by ``pivot``) so
        that repeated calls — including from :meth:`solve` — pay the
        factorisation cost only once.  The cache is stored as a plain Python
        attribute (``_lu_cache``) so it is invisible to JAX's pytree machinery.

        Args:
            pivot: If ``False`` (default), no row interchanges are performed.
                This is faster and sufficient for diagonally-dominant or
                positive-definite matrices — the common case.  ``lu.perm`` will
                be ``None``.

                If ``True``, restricted partial pivoting is used, as in
                LAPACK's ``gbtrf``: at each step the row with the largest
                absolute value in the pivot column, among rows ``k … k+p``, is
                swapped into position.  This handles zero diagonals and improves
                stability for general banded matrices.  Fill-in may extend U's
                bandwidth to ``p + q``, while L keeps ``p`` sub-diagonals: each
                step's multipliers stay where they were computed, and
                ``lu.pivots`` records the swaps for the solve to replay.

        The elimination is compiled via ``jax.lax.scan`` and ``jax.jit``, so
        the first call traces and compiles the kernel (cached for the same
        ``(n, p, q, pivot)`` combination); subsequent calls on arrays of the
        same size are fast.  It is an *O(n·(p + q))* operation.

        Returns:
            :class:`LUFactors` containing ``L``, ``U``, ``perm``, ``pivots``
            and the original shape.

        Raises:
            ValueError: if the matrix is not square or the system is singular.
        """
        # --- lazy cache -------------------------------------------------
        _box: _CacheBox[_LUCache] | None = getattr(self, "_lu_cache", None)
        if _box is None:
            _box = _CacheBox(_new_lu_cache())
            object.__setattr__(self, "_lu_cache", _box)
        cache = _box.value["banded"]
        if pivot in cache:
            return cache[pivot]

        n, m = self._check_square("lu_factor")

        offsets = self.offsets
        p = max((-k for k in offsets if k < 0), default=0)  # lower bandwidth
        q = max((k for k in offsets if k > 0), default=0)  # upper bandwidth

        if not pivot:
            # ---- fast path: no row swaps --------------------------------
            # center = p, bw = p + q + 1  (no fill, no extra rows needed)
            center = p
            q_eff = q
            bw = p + q + 1
            band = jnp.zeros((bw, n), dtype=self.data.dtype)
            valid = [
                (d_idx, center + off)
                for d_idx, off in enumerate(offsets)
                if 0 <= center + off < bw
            ]
            if valid:
                src_idx, dst_rows = zip(*valid)
                band = band.at[jnp.array(dst_rows), :].set(
                    self.data[jnp.array(src_idx)]
                )

            band_lu = _lu_banded_no_pivot_kernel(band, p, q, center)

            diag_u = band_lu[center]
            if (
                not bool(jnp.all(jnp.isfinite(diag_u)))
                or float(jnp.min(jnp.abs(diag_u))) == 0.0
            ):
                raise ValueError(
                    "Matrix is singular or has a zero/non-finite pivot in LU "
                    "factorisation without pivoting. Saddle-point systems (e.g. "
                    "Stokes) have zero diagonal entries and require pivoting — "
                    "use pivot=True."
                )

            l_tol, u_tol = _lu_prune_tols(band_lu, center, n)

            l_offsets = tuple(
                off
                for off in range(-p, 1)
                if off == 0 or float(jnp.max(jnp.abs(band_lu[center + off]))) > l_tol
            )
            l_data_rows: list[Array] = []
            for off in l_offsets:
                if off == 0:
                    l_data_rows.append(jnp.ones(n, dtype=self.data.dtype))
                else:
                    l_data_rows.append(band_lu[center + off].astype(self.data.dtype))
            L = DiaMatrix(data=jnp.stack(l_data_rows), offsets=l_offsets, shape=(n, n))

            u_offsets = tuple(
                off
                for off in range(0, q + 1)
                if off == 0 or float(jnp.max(jnp.abs(band_lu[center + off]))) > u_tol
            )
            u_data_rows = [
                band_lu[center + u].astype(self.data.dtype) for u in u_offsets
            ]
            U = DiaMatrix(data=jnp.stack(u_data_rows), offsets=u_offsets, shape=(n, n))

            result = LUFactors(L=L, U=U, shape=(n, n), perm=None)
            cache[pivot] = result
            return result

        # ---- pivoting path ----------------------------------------------
        # Row swaps within the band can introduce fill: U bandwidth ≤ p + q.
        q_eff = q + p
        # Compact band array of shape (bw, n), LAPACK's layout for gbtrf:
        #   band[center + off, j] = A[j - off, j]  (column-aligned DIA)
        #   center = p,  bw = p + q_eff + 1 = 2p + q + 1
        # The p rows below the center hold L's multipliers, the rows from the
        # center up U, whose extra p rows take the fill from swaps.
        center = p
        bw = center + q_eff + 1
        band = jnp.zeros((bw, n), dtype=self.data.dtype)
        valid = [
            (d_idx, center + off)
            for d_idx, off in enumerate(offsets)
            if 0 <= center + off < bw
        ]
        if valid:
            src_idx, dst_rows = zip(*valid)
            band = band.at[jnp.array(dst_rows), :].set(self.data[jnp.array(src_idx)])
        band_lu, pivots = _lu_banded_kernel(band, p, q_eff, center)
        # Singularity check: the main diagonal of U lives at band row `center`.
        diag_u = band_lu[center]
        if (
            not bool(jnp.all(jnp.isfinite(diag_u)))
            or float(jnp.min(jnp.abs(diag_u))) == 0.0
        ):
            raise ValueError(
                "Matrix is singular: zero pivot in LU factorisation. "
                "Consider pinning (:meth:`DiaMatrix.pin`) additional DOFs "
                "for this matrix."
            )
        # ---------- extract L -------------------------------------------
        # band_lu[center - t, k] is the multiplier step k applied to the row t
        # below it, stored as the column-aligned DIA row for offset -t.  Skip
        # near-zero rows using a relative tolerance (floating-point residuals
        # from elimination can leave structurally-zero diagonals with tiny
        # non-zero entries).
        l_tol, u_tol = _lu_prune_tols(band_lu, center, n)

        # The deepest is kept even when zero: a swap can reach p rows down, and
        # the solve replays the swaps in a window as deep as L.
        l_offsets = tuple(
            off
            for off in range(-p, 1)
            if off in (0, -p) or float(jnp.max(jnp.abs(band_lu[center + off]))) > l_tol
        )
        l_data_rows: list[Array] = []
        for off in l_offsets:
            if off == 0:
                l_data_rows.append(jnp.ones(n, dtype=self.data.dtype))
            else:
                l_data_rows.append(band_lu[center + off].astype(self.data.dtype))
        L = DiaMatrix(
            data=jnp.stack(l_data_rows),
            offsets=l_offsets,
            shape=(n, n),
        )

        # ---------- extract U -------------------------------------------
        # band_lu[center + u, :] is the column-aligned DIA row for offset +u.
        u_offsets = tuple(
            off
            for off in range(0, q_eff + 1)
            if off == 0 or float(jnp.max(jnp.abs(band_lu[center + off]))) > u_tol
        )
        u_data_rows = [band_lu[center + u].astype(self.data.dtype) for u in u_offsets]
        U = DiaMatrix(
            data=jnp.stack(u_data_rows),
            offsets=u_offsets,
            shape=(n, n),
        )

        # Use None when no rows were actually swapped: then L U = A as it is.
        swaps = np.asarray(pivots)
        if np.array_equal(swaps, np.arange(n)):
            result = LUFactors(L=L, U=U, shape=(n, n))
        else:
            perm = np.arange(n)
            for k, r in enumerate(swaps):
                perm[[k, r]] = perm[[r, k]]
            result = LUFactors(
                L=L, U=U, shape=(n, n), perm=jnp.asarray(perm), pivots=pivots
            )
        cache[pivot] = result
        return result

    def lu_solve(
        self,
        b: Array,
        axis: int = 0,
        *,
        pivot: bool = False,
        method: DiaMatrixSolveMethod | str = DiaMatrixSolveMethod.AUTO,
        auto_threshold: int = 100,
    ) -> Array:
        """Solve ``A x = b``.

        Three solver paths are available, selected via *method*:

        * ``"banded"`` — banded LU factorisation (:meth:`lu_factor`).  Fast
          when the matrix bandwidth ``p * (q + 1)`` is small, but XLA compile
          time grows with bandwidth.
        * ``"rcm"`` — apply reverse Cuthill-McKee reordering (:meth:`rcm`),
          then banded LU on the permuted system.  Useful when the original
          bandwidth is large but RCM can reduce it.
        * ``"dense"`` — ``jnp.linalg.solve`` on the dense matrix.  Suitable
          for small or nearly full matrices where the banded structure offers
          no advantage.
        * ``"auto"`` (default) — heuristic that checks cached factorisations
          first, then chooses ``"banded"`` when ``p * (q + 1) <= auto_threshold``,
          ``"rcm"`` when RCM reduces the bandwidth to ``<= auto_threshold``, and
          ``"dense"`` otherwise.

        Args:
            b: Right-hand side array.
            axis: Axis of ``b`` along which the system is solved.
            pivot: Passed to :meth:`lu_factor` (banded and RCM paths only).
            method: One of ``"auto"``, ``"banded"``, ``"rcm"``, or
                ``"dense"``.  Default ``"auto"``.
            auto_threshold: Threshold for the ``"auto"`` method, trading off
                banded/RCM solvers against dense.  The banded solver is usually
                faster for small bandwidth, but compile time grows with bandwidth.
                RCM can reduce bandwidth and enable the banded solver, but adds
                overhead and is not guaranteed to help.  Default is 100.

        Returns:
            Solution array with the same shape as ``b``.

        Raises:
            ValueError: If *method* is not one of the recognised values.
        """
        _METHODS = {"auto", "banded", "rcm", "dense"}
        if method not in _METHODS:
            raise ValueError(
                f"method must be one of {sorted(_METHODS)!r}, got {method!r}"
            )
        method = DiaMatrixSolveMethod(method)

        diagonal = self.diagonal_or_none()
        if diagonal is not None:
            return _solve_diagonal(diagonal, b, axis)

        n, m = self.shape
        axis = axis % b.ndim
        if b.ndim > 1 and n == m == b.size and b.shape[axis] != n:
            return self.lu_solve(
                b.reshape((-1,)),
                pivot=pivot,
                method=method,
                auto_threshold=auto_threshold,
            ).reshape(b.shape)

        # ------------------------------------------------------------------
        # "banded" path (and cache hit for banded)
        # ------------------------------------------------------------------
        _box: _CacheBox[_LUCache] | None = getattr(self, "_lu_cache", None)
        if method == DiaMatrixSolveMethod.BANDED:
            if pivot not in (_box.value["banded"] if _box is not None else {}):
                offsets_bw = self.offsets
                p_bw = max((-k for k in offsets_bw if k < 0), default=0)
                q_bw = max((k for k in offsets_bw if k > 0), default=0)
                q_eff_bw = q_bw + p_bw if pivot else q_bw
                bw_metric = p_bw * (q_eff_bw + 1)
                if bw_metric > auto_threshold:
                    warnings.warn(
                        f"DiaMatrix.lu_solve(method='banded'): bandwidth metric "
                        f"p*(q_eff+1)={bw_metric} (p={p_bw}, q_eff={q_eff_bw}) "
                        f"exceeds {auto_threshold}. XLA compile and run time may "
                        f"be very long. Consider method='rcm' or method='dense'.",
                        stacklevel=2,
                    )
            return self.lu_factor(pivot=pivot).solve(b, axis=axis)

        if method == DiaMatrixSolveMethod.AUTO and (
            _box is not None and pivot in _box.value["banded"]
        ):
            return self.lu_factor(pivot=pivot).solve(b, axis=axis)

        # ------------------------------------------------------------------
        # "rcm" path (and cache hit for rcm)
        # ------------------------------------------------------------------
        _rcm_box: _CacheBox[_RCMSolveCache] | None = getattr(
            self, "_rcm_solve_cache", None
        )
        if method == DiaMatrixSolveMethod.RCM or (
            method == DiaMatrixSolveMethod.AUTO
            and _rcm_box is not None
            and pivot in _rcm_box.value
        ):
            if _rcm_box is None or pivot not in _rcm_box.value:
                A_perm, perm, inv_perm = self.rcm()
                lu_perm = A_perm.lu_factor(pivot=pivot)
                if _rcm_box is None:
                    _rcm_box = _CacheBox(_new_rcm_solve_cache())
                    object.__setattr__(self, "_rcm_solve_cache", _rcm_box)
                _rcm_box.value[pivot] = _RCMSolveEntry(lu_perm, perm, inv_perm)
            lu_perm, perm, inv_perm = _rcm_box.value[pivot]
            ax = axis % b.ndim
            return jnp.take(
                lu_perm.solve(jnp.take(b, perm, axis=ax), axis=ax), inv_perm, axis=ax
            )

        # ------------------------------------------------------------------
        # "dense" path (and cache hit for dense)
        # ------------------------------------------------------------------
        if method == DiaMatrixSolveMethod.DENSE:
            if _box is None:
                _box = _CacheBox(_new_lu_cache())
                object.__setattr__(self, "_lu_cache", _box)
            dense_lu = _box.value["dense"]
            if dense_lu is None:
                dense_lu = self.to_matrix().lu_factor()
                _box.value["dense"] = dense_lu
            return dense_lu.solve(b, axis=axis)

        # ------------------------------------------------------------------
        # "auto": choose based on bandwidth
        # ------------------------------------------------------------------
        offsets = self.offsets
        p = max((-k for k in offsets if k < 0), default=0)
        q = max((k for k in offsets if k > 0), default=0)

        if p * (q + 1) <= auto_threshold:
            return self.lu_factor(pivot=pivot).solve(b, axis=axis)

        # Try RCM: may reduce bandwidth enough for banded LU.
        A_perm, perm, inv_perm = self.rcm()
        offsets_p = A_perm.offsets
        p_p = max((-k for k in offsets_p if k < 0), default=0)
        q_p = max((k for k in offsets_p if k > 0), default=0)
        if p_p * (q_p + 1) > p * (q + 1):
            # RCM made it worse: skip it and go straight to dense.
            warnings.warn(
                f"DiaMatrix.lu_solve(method='auto'): RCM reordering increased bandwidth "  # noqa: E501
                f"from p*(q+1)={p * (q + 1)} to p'*(q'+1)={p_p * (q_p + 1)}. ",
                stacklevel=2,
            )

        elif p_p * (q_p + 1) <= auto_threshold:
            lu_perm = A_perm.lu_factor(pivot=pivot)
            if _rcm_box is None:
                _rcm_box = _CacheBox(_new_rcm_solve_cache())
                object.__setattr__(self, "_rcm_solve_cache", _rcm_box)
            _rcm_box.value[pivot] = _RCMSolveEntry(lu_perm, perm, inv_perm)
            ax = axis % b.ndim
            return jnp.take(
                lu_perm.solve(jnp.take(b, perm, axis=ax), axis=ax), inv_perm, axis=ax
            )

        else:
            # RCM reduced bandwidth but it still exceeds the threshold.
            warnings.warn(
                f"DiaMatrix.lu_solve(method='auto'): bandwidth p*(q+1)={p_p * (q_p + 1)} "  # noqa: E501
                f"exceeds threshold {auto_threshold} even after RCM reordering. ",
                stacklevel=2,
            )

        warnings.warn(
            "Falling back to dense solver. Consider using a larger auto_threshold "
            "or method='dense' to suppress this warning.",
            stacklevel=2,
        )
        return self.lu_solve(
            b, axis=axis, pivot=pivot, method=DiaMatrixSolveMethod.DENSE
        )

    solve = lu_solve

    @property
    def T(self) -> DiaMatrix:
        """Return the transpose ``A^T`` as a new :class:`DiaMatrix`.

        Shape becomes ``(m, n)``.  Each diagonal at offset ``k`` maps to
        offset ``-k`` in the transpose.  The data is re-aligned to the new
        column count ``n``.
        """
        n, m = self.shape
        new_offsets = tuple(-k for k in self.offsets)
        new_shape = (m, n)

        def _transpose_row(d: Array, k: Array) -> Array:
            i = jnp.arange(n)
            j = i + k  # original column index
            valid = (j >= 0) & (j < m)
            safe_j = jnp.where(valid, j, 0)
            return jnp.where(valid, d[safe_j], jnp.zeros((), dtype=d.dtype))

        offsets_arr = jnp.asarray(self.offsets, dtype=int)
        new_data = jax.vmap(_transpose_row)(self.data, offsets_arr)
        return DiaMatrix(data=new_data, offsets=new_offsets, shape=new_shape)

    def diagonal(self, k: int = 0) -> Array:
        """Return the ``k``-th diagonal as a 1-D array.

        The length is ``min(n - max(0, -k), m - max(0, k))``.  Returns a
        zero array if ``k`` is not among the stored offsets.

        Args:
            k: Diagonal offset (0 = main, positive = upper, negative = lower).
        """
        n, m = self.shape
        length = min(n - max(0, -k), m - max(0, k))
        if length <= 0:
            return jnp.zeros(0, dtype=self.data.dtype)
        if k not in self.offsets:
            return jnp.zeros(length, dtype=self.data.dtype)

        # The offsets are static, so the row is found in Python and sliced
        # statically: column-aligned storage puts diagonal k in columns
        # max(0, k) to max(0, k) + length, which always fit in the row.
        start = max(0, k)
        return self.data[self.offsets.index(k), start : start + length]

    @property
    def is_diagonal(self) -> bool:
        """Whether this matrix is square and stores only the main diagonal."""
        return self.shape[0] == self.shape[1] and self.offsets == (0,)

    def diagonal_or_none(self) -> Array | None:
        """Return the main diagonal only when this matrix is purely diagonal."""
        return self.diagonal() if self.is_diagonal else None

    def get_row(self, i: int | Array) -> Array:
        """Return row ``i`` of the matrix as a dense 1-D array of length ``m``.

        In DIA format each stored diagonal at offset ``k`` contributes to row
        ``i`` at column ``j = i + k``, provided ``0 <= j < m``.  The value is
        ``data[p, i + k]`` (column-aligned storage).

        Args:
            i: Row index (0-based).  May be a traced JAX scalar so the method
               is usable inside :func:`jax.jit` / :func:`jax.vmap`.

        Returns:
            Dense array of shape ``(m,)`` with the row values; columns not
            covered by any stored diagonal are zero.

        Examples:

            >>> import jax.numpy as jnp
            >>> from jaxfun.la import diags
            >>> A = diags([jnp.ones(4), -2 * jnp.ones(5), jnp.ones(4)], (-1, 0, 1))
            >>> bool(jnp.allclose(A.get_row(0), jnp.array([-2.0, 1.0, 0.0, 0.0, 0.0])))
            True
            >>> bool(jnp.allclose(A.get_row(2), jnp.array([0.0, 1.0, -2.0, 1.0, 0.0])))
            True
        """
        _, m = self.shape

        i = jnp.asarray(i, dtype=jnp.int32)
        offsets = jnp.asarray(self.offsets, dtype=jnp.int32)

        cols = i + offsets
        in_bounds = (cols >= 0) & (cols < m)
        safe_cols = jnp.where(in_bounds, cols, 0)

        diag_ids = jnp.arange(self.data.shape[0])
        vals = self.data[diag_ids, safe_cols]
        vals = jnp.where(in_bounds, vals, jnp.zeros((), dtype=self.data.dtype))

        row = jnp.zeros((m,), dtype=self.data.dtype)
        return row.at[safe_cols].add(vals)

    def get_column(self, j: int | Array) -> Array:
        """Return column ``j`` of the matrix as a dense 1-D array of length ``n``.

        In DIA format each stored diagonal at offset ``k`` contributes to
        column ``j`` at row ``i = j - k``, provided ``0 <= i < n``.  The
        value is ``data[p, j]`` (column-aligned storage, so ``data[p, j] =
        A[j - k, j]``).

        Args:
            j: Column index.  May be a traced JAX scalar so the method is usable inside
            :func:`jax.jit` / :func:`jax.vmap`.

        Returns:
            Dense array of shape ``(n,)`` with the column values; rows not
            covered by any stored diagonal are zero.

        Examples:

            >>> import jax.numpy as jnp
            >>> from jaxfun.la import diags
            >>> A = diags([jnp.ones(4), -2 * jnp.ones(5), jnp.ones(4)], (-1, 0, 1))
            >>> bool(
            ...     jnp.allclose(A.get_column(0), jnp.array([-2.0, 1.0, 0.0, 0.0, 0.0]))
            ... )
            True
            >>> bool(
            ...     jnp.allclose(A.get_column(2), jnp.array([0.0, 1.0, -2.0, 1.0, 0.0]))
            ... )
            True
        """
        n, m = self.shape

        j = jnp.asarray(j, dtype=jnp.int32)
        offsets = jnp.asarray(self.offsets, dtype=jnp.int32)

        rows = j - offsets
        in_bounds = (rows >= 0) & (rows < n) & (j >= 0) & (j < m)
        safe_rows = jnp.where(in_bounds, rows, 0)
        safe_j = jnp.where((j >= 0) & (j < m), j, 0)

        vals = self.data[:, safe_j]
        vals = jnp.where(in_bounds, vals, jnp.zeros((), dtype=self.data.dtype))

        col = jnp.zeros((n,), dtype=self.data.dtype)
        return col.at[safe_rows].add(vals)

    def scale(self, alpha: complex | Array) -> DiaMatrix:
        """Return ``alpha * A`` as a new :class:`DiaMatrix`."""
        return DiaMatrix(data=self.data * alpha, offsets=self.offsets, shape=self.shape)

    def power(self, q: int) -> DiaMatrix:
        """Return ``A**q`` as a new :class:`DiaMatrix`.

        The result is computed via repeated squaring, so the cost is
        logarithmic in *q*.  The bandwidth of the result can grow up to
        ``q * p`` (where ``p`` is the original bandwidth), so this method is
        suitable only for small powers of very narrow matrices.

        Args:
            q: Non-negative integer exponent.
        """
        n, m = self.shape
        if n != m:
            raise ValueError(
                f"Matrix power only supported for square matrices, got shape {self.shape}"  # noqa: E501
            )
        if q < 0:
            raise ValueError(f"Negative exponent not supported: got q={q}")
        if q == 0:
            return diags([jnp.array([1.0])], offsets=(0,), shape=(n, n))

        result: DiaMatrix | None = None
        base: DiaMatrix = self
        remaining = q
        while remaining > 0:
            if remaining % 2 == 1:
                result = base if result is None else result @ base
            remaining //= 2
            if remaining > 0:
                base = base @ base

        assert result is not None
        return result

    def crop(self, n: int, m: int) -> DiaMatrix:
        """Return a new :class:`DiaMatrix` with the same diagonals but shape cropped to
        ``(n, m)``.

        Args:
            n: New row count.
            m: New column count.
        """
        return diags(
            [self.diagonal(k)[: min(n, m)] for k in self.offsets],
            offsets=self.offsets,
            shape=(n, m),
        )

    @property
    def size(self) -> int:
        """Return the total number of entries in the matrix (including zeros)."""
        return self._size

    def __len__(self) -> int:
        return min(self.shape)

    def __getitem__(self, key: int | slice | tuple | Array) -> Array:
        if not isinstance(key, tuple):
            return self._get_single_axis(key)

        key = self._expand_tuple_key(key)
        axis_keys = [item for item in key if item is not None]
        if len(axis_keys) != 2:
            raise TypeError("DiaMatrix indexing expects A[i, j].")

        row_key, col_key = axis_keys
        result, axis_counts = self._get_tuple_axes(row_key, col_key)
        return self._apply_newaxes(result, key, axis_counts)

    def _expand_tuple_key(self, key: tuple) -> tuple:
        items = list(key)
        ellipsis_count = sum(item is Ellipsis for item in items)
        if ellipsis_count > 1:
            raise TypeError("DiaMatrix indexing expects at most one ellipsis.")

        if ellipsis_count:
            ellipsis_pos = next(i for i, item in enumerate(items) if item is Ellipsis)
            used_axes = sum(item is not None and item is not Ellipsis for item in items)
            fill = 2 - used_axes
            if fill < 0:
                raise TypeError("DiaMatrix indexing expects A[i, j].")
            items[ellipsis_pos : ellipsis_pos + 1] = [slice(None)] * fill

        used_axes = sum(item is not None for item in items)
        if used_axes > 2:
            raise TypeError("DiaMatrix indexing expects A[i, j].")

        items.extend([slice(None)] * (2 - used_axes))
        return tuple(items)

    def _axis_indices(self, key, size: int) -> tuple[Array, bool, bool]:
        if isinstance(key, slice):
            return jnp.arange(size, dtype=jnp.int32)[key], False, False

        if isinstance(key, int) and not isinstance(key, bool):
            idx = jnp.asarray(_normalize_index(key, size), dtype=jnp.int32)
            return idx, True, False

        idx = jnp.asarray(key)
        if idx.dtype == jnp.bool_:
            if idx.ndim != 1:
                raise TypeError("DiaMatrix tuple boolean masks must be 1-D.")
            return jnp.nonzero(idx)[0].astype(jnp.int32), False, True

        idx = jnp.asarray(_normalize_index(idx, size), dtype=jnp.int32)
        return idx, idx.ndim == 0, idx.ndim > 0

    def _gather_rows(self, rows: Array) -> Array:
        original_shape = rows.shape
        rows = rows.reshape((-1,))
        selected = self.get_rows(rows)
        return selected.reshape(original_shape + selected.shape[1:])

    def _gather_columns(self, cols: Array) -> Array:
        original_shape = cols.shape
        cols = cols.reshape((-1,))
        selected = self.get_columns(cols)
        return selected.reshape(selected.shape[:1] + original_shape)

    def _get_tuple_axes(self, row_key, col_key) -> tuple[Array, tuple[int, int]]:
        n, m = self.shape
        rows, row_scalar, row_advanced = self._axis_indices(row_key, n)
        cols, col_scalar, col_advanced = self._axis_indices(col_key, m)

        if row_scalar and col_scalar:
            return self._get_scalar(rows, cols), (0, 0)

        if row_scalar:
            return self.get_row(rows)[cols], (0, cols.ndim)

        if col_scalar:
            return self.get_column(cols)[rows], (rows.ndim, 0)

        if row_advanced and col_advanced:
            rows, cols = jnp.broadcast_arrays(rows, cols)
            return self._get_entries(rows, cols), (rows.ndim, 0)

        if _is_full_slice(col_key) and row_advanced:
            return self._gather_rows(rows), (rows.ndim, 1)

        if _is_full_slice(row_key) and col_advanced:
            return self._gather_columns(cols), (1, cols.ndim)

        row_grid = rows.reshape(rows.shape + (1,) * cols.ndim)
        col_grid = cols.reshape((1,) * rows.ndim + cols.shape)
        return self._get_entries(row_grid, col_grid), (rows.ndim, cols.ndim)

    def _apply_newaxes(
        self, result: Array, key: tuple, axis_counts: tuple[int, int]
    ) -> Array:
        if None not in key:
            return result

        final_shape = []
        result_axis = 0
        consumed_axis = 0

        for item in key:
            if item is None:
                final_shape.append(1)
                continue

            count = axis_counts[consumed_axis]
            final_shape.extend(result.shape[result_axis : result_axis + count])
            result_axis += count
            consumed_axis += 1

        return result.reshape(tuple(final_shape))

    def _get_single_axis(self, key: int | slice | Array) -> Array:
        n, m = self.shape

        if isinstance(key, list):
            raise TypeError(
                "Using a non-tuple sequence for multidimensional indexing is "
                "not allowed; use arr[array(seq)] instead of arr[seq]."
            )

        if isinstance(key, slice):
            rows = jnp.arange(n, dtype=jnp.int32)[key]
            return self.get_rows(rows)

        if isinstance(key, int) and not isinstance(key, bool):
            return self.get_row(_normalize_index(key, n))

        if key is Ellipsis or key is None or isinstance(key, bool):
            if key is False:
                return jnp.zeros((0, n, m), dtype=self.data.dtype)
            _warn_dense_indexing()
            A = self.todense()
            if key is Ellipsis:
                return A
            return A[None, ...]

        idx = jnp.asarray(key)

        if idx.dtype == jnp.bool_:
            if idx.ndim == 0:
                if not bool(idx):
                    return jnp.zeros((0, n, m), dtype=self.data.dtype)
                _warn_dense_indexing()
                return self.todense()[None, ...]

            rows = jnp.arange(n, dtype=jnp.int32)
            if idx.ndim == 1:
                return self.get_rows(rows[idx])

            row_idx, col_idx = jnp.nonzero(idx)
            return jax.vmap(self._get_scalar)(row_idx, col_idx)

        rows = _normalize_index(idx, n)
        if rows.ndim == 0:
            return self.get_row(rows)

        original_shape = rows.shape
        rows = rows.reshape((-1,))
        selected = self.get_rows(rows)
        return selected.reshape(original_shape + selected.shape[1:])

    def _get_scalar(self, i: int | Array, j: int | Array) -> Array:
        n, m = self.shape

        i = jnp.asarray(i, dtype=jnp.int32)
        j = jnp.asarray(j, dtype=jnp.int32)

        offsets = jnp.asarray(self.offsets, dtype=jnp.int32)
        k = j - i

        ij_in_bounds = (i >= 0) & (i < n) & (j >= 0) & (j < m)
        safe_j = jnp.where((j >= 0) & (j < m), j, 0)

        vals = self.data[:, safe_j]
        matches = offsets == k

        # We never check for repeated offsets, so sum over all matches just in case.
        val = jnp.sum(jnp.where(matches, vals, jnp.zeros((), dtype=self.data.dtype)))

        return jnp.where(ij_in_bounds, val, jnp.zeros((), dtype=self.data.dtype))

    def _get_entries(self, i: int | Array, j: int | Array) -> Array:
        """Return A[i, j] for broadcast-compatible i and j.

        Supports scalar, vector, and broadcasted matrix-shaped ``i``/``j``.
        """
        n, m = self.shape

        i = jnp.asarray(i, dtype=jnp.int32)
        j = jnp.asarray(j, dtype=jnp.int32)

        offsets = jnp.asarray(self.offsets, dtype=jnp.int32)
        k = j - i

        in_bounds = (i >= 0) & (i < n) & (j >= 0) & (j < m)
        safe_j = jnp.where((j >= 0) & (j < m), j, 0)

        vals = jnp.take(self.data, safe_j, axis=1)
        vals = jnp.moveaxis(vals, 0, -1)
        matches = k[..., None] == offsets

        # Sum as offsets may be repeated
        out = jnp.sum(
            jnp.where(matches, vals, jnp.zeros((), dtype=self.data.dtype)), axis=-1
        )

        return jnp.where(in_bounds, out, jnp.zeros((), dtype=self.data.dtype))

    def _merge(self, other: DiaMatrix, sign: float) -> DiaMatrix:
        self._check_same_shape(other)

        n, m = self.shape

        # ── fast path: identical offsets ────────────────────────────────────
        if self.offsets == other.offsets:
            return DiaMatrix(
                data=self.data + sign * other.data,
                offsets=self.offsets,
                shape=(n, m),
            )

        # ── general path: different offsets ─────────────────────────────────
        all_offsets = tuple(sorted(set(self.offsets) | set(other.offsets)))
        result_data = _merge_jit_kernel(
            self.data,
            other.data,
            self.offsets,
            other.offsets,
            float(sign),
        )
        return DiaMatrix(data=result_data, offsets=all_offsets, shape=(n, m))

    @overload
    def __add__(self, other: DiaMatrix) -> DiaMatrix: ...
    @overload
    def __add__(self, other: Matrix) -> Matrix: ...
    def __add__(self, other: DiaMatrix | Matrix) -> DiaMatrix | Matrix:
        from jaxfun.la import Matrix

        if isinstance(other, DiaMatrix):
            return self._merge(other, +1.0)
        if isinstance(other, Matrix):
            return other + self
        return NotImplemented

    @overload
    def __sub__(self, other: DiaMatrix) -> DiaMatrix: ...
    @overload
    def __sub__(self, other: Matrix) -> Matrix: ...
    def __sub__(self, other: DiaMatrix | Matrix) -> DiaMatrix | Matrix:
        from jaxfun.la import Matrix

        if isinstance(other, DiaMatrix):
            return self._merge(other, -1.0)
        if isinstance(other, Matrix):
            return Matrix(self.todense() - other.data)
        return NotImplemented

    @overload
    def __rsub__(self, other: DiaMatrix) -> DiaMatrix: ...
    @overload
    def __rsub__(self, other: Matrix) -> Matrix: ...
    def __rsub__(self, other: DiaMatrix | Matrix) -> DiaMatrix | Matrix:
        from jaxfun.la import Matrix

        if isinstance(other, DiaMatrix):
            return other._merge(self, -1.0)
        if isinstance(other, Matrix):
            return Matrix(other.data - self.todense())
        return NotImplemented

    @jax.jit
    def _matmul_compute(
        self, other: DiaMatrix
    ) -> tuple[Array, tuple[int, ...], tuple[int, int]]:
        n, m = self._check_matmul_shape(other)
        _, l = other.shape

        p_offs = self.offsets
        q_offs = other.offsets

        # Build all (Q, l) column-index arrays in one shot.
        # a_cols[q, j] = j - q_off[q]  — the A-column (= B-row) needed at output col j
        j = jnp.arange(l)
        p_offs_arr = jnp.array(p_offs)  # (P,)
        a_cols = j[None, :] - jnp.array(q_offs)[:, None]  # (Q, l)
        col_valid = (a_cols >= 0) & (a_cols < m)  # (Q, l): B-row / A-column in bounds
        safe_a_cols = jnp.where(col_valid, a_cols, 0)  # (Q, l)

        # Row-validity: self.data[p, a_col] represents A[a_col - p_off, a_col].
        # That row must also be in [0, n) — padding values outside the band must not
        # contribute even if they are non-zero.
        # a_rows[p, q, j] = a_cols[q, j] - p_off[p]  — row index of A accessed
        a_rows = a_cols[None, :, :] - p_offs_arr[:, None, None]  # (P, Q, l)
        row_valid = (a_rows >= 0) & (a_rows < n)  # (P, Q, l)

        # Gather: contribs[p, q, j] = self.data[p, safe_a_cols[q, j]] * other.data[q, j]
        # self.data[:, safe_a_cols] has shape (P, Q, l) via advanced indexing.
        contribs = jnp.where(
            col_valid[None] & row_valid,
            self.data[:, safe_a_cols] * other.data[None],
            jnp.zeros((), dtype=self.data.dtype),
        )  # (P, Q, l)

        # Group output-diagonal offsets in Python (static, no JAX graph nodes).
        # Only include offsets within the valid range for an (n, l) matrix.
        from collections import defaultdict

        groups: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for pi, po in enumerate(p_offs):
            for qi, qo in enumerate(q_offs):
                out_off = po + qo
                if -(n - 1) <= out_off <= l - 1:
                    groups[out_off].append((pi, qi))

        if not groups:
            return jnp.zeros((1, l), dtype=self.data.dtype), (0,), (n, l)

        offsets_list = tuple(sorted(groups.keys()))
        data_out = jnp.stack(
            [
                jnp.sum(jnp.stack([contribs[pi, qi] for pi, qi in groups[r]]), axis=0)
                for r in offsets_list
            ]
        )
        return data_out, offsets_list, (n, l)

    @overload
    def __matmul__(self, other: Array) -> Array: ...
    @overload
    def __matmul__(self, other: JAXFunction) -> Array: ...
    @overload
    def __matmul__(self, other: DiaMatrix) -> DiaMatrix: ...
    @overload
    def __matmul__(self, other: Matrix) -> Matrix: ...
    def __matmul__(
        self, other: Array | JAXFunction | Matrix | DiaMatrix
    ) -> Array | DiaMatrix | Matrix:
        """Support ``A @ x`` (vector/matrix) and ``A @ B`` (DiaMatrix).

        DiaMatrix x DiaMatrix is computed purely in DIA format without
        materialising either operand as a dense array.

        """
        from jaxfun.galerkin import JAXFunction
        from jaxfun.la import Matrix

        if isinstance(other, JAXFunction):
            return self.matvec(other.array)

        if isinstance(other, Array):
            return self.matvec(other)

        if isinstance(other, Matrix):
            return Matrix(self.matvec(other.data))

        assert isinstance(other, DiaMatrix)

        data_out, offsets_out, shape_out = self._matmul_compute(other)
        return DiaMatrix(
            data=data_out,
            offsets=tuple(int(k) for k in offsets_out),
            shape=(int(shape_out[0]), int(shape_out[1])),
        )

    @overload
    def __rmatmul__(self, other: Array) -> Array: ...
    @overload
    def __rmatmul__(self, other: JAXFunction) -> Array: ...
    @overload
    def __rmatmul__(self, other: DiaMatrix) -> DiaMatrix: ...
    @overload
    def __rmatmul__(self, other: Matrix) -> Matrix: ...
    def __rmatmul__(
        self, other: Array | JAXFunction | Matrix | DiaMatrix
    ) -> Array | DiaMatrix | Matrix:
        """Support ``x @ A`` (row-vector or matrix on the left).

        Delegates to :meth:`rmatvec` which contracts the last axis of ``other``
        against the rows of ``A`` using the same sparse ``dynamic_slice + vmap``
        technique as :meth:`matvec`, without materialising a dense matrix or
        computing the transpose.
        """
        from jaxfun.galerkin import JAXFunction
        from jaxfun.la import Matrix

        if isinstance(other, JAXFunction):
            return self.rmatvec(other.array, axis=-1)

        if isinstance(other, Array):
            return self.rmatvec(other, axis=-1)

        # NOTE: unreachable via @ when both operands are concrete DiaMatrix/Matrix
        # instances — Matrix.__matmul__ and DiaMatrix.__matmul__ both handle those
        # cases first. These branches act as fallbacks for subclasses that do not
        # override __matmul__.
        if isinstance(other, Matrix):
            return Matrix(other.data @ self)

        assert isinstance(other, DiaMatrix)
        data_out, offsets_out, shape_out = other._matmul_compute(self)
        return DiaMatrix(
            data=data_out,
            offsets=tuple(int(k) for k in offsets_out),
            shape=(int(shape_out[0]), int(shape_out[1])),
        )

    def astype(self, dtype: jnp.dtype) -> DiaMatrix:
        """Return a copy with data cast to ``dtype``."""
        return DiaMatrix(
            data=self.data.astype(dtype), offsets=self.offsets, shape=self.shape
        )

    @property
    def nnz(self) -> int:
        """Number of explicitly stored (structurally non-zero) entries."""
        return self._size

    @property
    def ndim(self) -> int:
        return 2

    @property
    def dtype(self) -> jnp.dtype:
        return self.data.dtype

    def pin(
        self, constraints: dict[int, complex] | tuple[tuple[int, complex], ...]
    ) -> PinnedDiaMatrix:
        """Return a :class:`PinnedSystem` with the given DOFs fixed.

        Args:
            constraints: Mapping from DOF index to pinned value (real or
                complex), e.g. ``{0: 0.0}`` or ``{0: 0.0, -1: 1.0 + 2.0j}``.
                Negative indices are supported (Python-style, relative to
                ``n``).  Positive indices must be in ``[0, n)``, otherwise
                :exc:`IndexError` is raised.  Alternatively, a tuple of
                ``(row_index, value)`` pairs can be provided.

        Returns:
            :class:`PinnedDiaMatrix` whose :meth:`~PinnedDiaMatrix.solve` method
            modifies the RHS and solves in one call.
        """
        from jaxfun.la.pinned import PinnedDiaMatrix

        if isinstance(constraints, dict):
            constraints = tuple(sorted(constraints.items()))
        norm_constraints, new_offsets, data = self._pin(constraints)
        pinned_matrix = DiaMatrix(
            data=data, offsets=tuple(int(i) for i in new_offsets), shape=self.shape
        )
        return PinnedDiaMatrix(
            pinned_matrix,
            tuple((int(i), pin_value_to_scalar(j)) for i, j in norm_constraints),
        )

    @jax.jit(static_argnums=(1,))
    def _pin(
        self, constraints: tuple[tuple[int, complex], ...]
    ) -> tuple[list[tuple[int, complex]], list[int], Array]:
        """Return a :class:`PinnedSystem` with the given DOFs fixed.

        For each ``(row_index, value)`` pair in *constraints* the corresponding
        row of the matrix is replaced by the identity row ``e_{row_index}``.
        The original sparsity pattern is preserved; if the main diagonal
        (offset 0) is not already stored it is added automatically.

        The LU factorisation of the modified matrix is cached on the returned
        :class:`PinnedSystem` so that repeated :meth:`~PinnedSystem.solve`
        calls are cheap.

        Args:
            constraints: Mapping from DOF index to pinned value (real or
                complex), e.g. ``{0: 0.0}`` or ``{0: 0.0, -1: 1.0 + 2.0j}``.
                Negative indices are supported (Python-style, relative to
                ``n``).  Positive indices must be in ``[0, n)``, otherwise
                :exc:`IndexError` is raised.

        Returns:
            :class:`PinnedDiaMatrix` whose :meth:`~PinnedDiaMatrix.solve` method
            modifies the RHS and solves in one call.

        Example::

            A_sys = A.pin({0: 0.0})  # singular Fourier system
            x = A_sys.solve(b)
        """
        n, m = self.shape
        data = self.data  # keep as JAX array — no device→host transfer
        offsets: list[int] = list(self.offsets)

        # Ensure the main diagonal is present so we can write A[i,i] = 1.
        # The structural decision (whether to insert) uses only static ints.
        if 0 not in offsets:
            insert_pos = next(
                (k for k, off in enumerate(offsets) if off > 0), len(offsets)
            )
            offsets.insert(insert_pos, 0)
            zero_row = jnp.zeros((1, m), dtype=data.dtype)
            data = jnp.concatenate(
                [data[:insert_pos], zero_row, data[insert_pos:]], axis=0
            )

        main_idx = offsets.index(0)

        # Normalise negative indices (Python-style); reject out-of-range positives.
        # Preserve the value's own type: floats stay floats (unaffected repr),
        # complex values are kept as complex rather than truncated.
        norm_constraints: list[tuple[int, complex]] = []
        for idx, val in constraints:
            if idx < -n or idx >= n:
                raise IndexError(
                    f"Constraint index {idx} is out of range for matrix of size {n}"
                )
            norm_constraints.append((idx % n, val))

        # Zero every stored entry in each pinned row, then set diagonal to 1.
        # All indices (di, j) are Python ints — static at trace time — so
        # .at[...].set() is fully traceable under jax.jit / jax.vmap.
        for row_idx, _val in norm_constraints:
            for di, k in enumerate(offsets):
                j = row_idx + k
                if 0 <= j < m:
                    data = data.at[di, j].set(0.0)
            data = data.at[main_idx, row_idx].set(1.0)

        return norm_constraints, offsets, data

    def __repr__(self) -> str:
        n, m = self.shape
        nd = len(self.offsets)
        return (
            f"{self.__class__.__name__}(shape=({n}, {m}), dtype={self.dtype}, "
            f"n_diags={nd}, nnz={self.nnz}, offsets={self.offsets})"
        )

    def rcm(self) -> tuple[DiaMatrix, Array, Array]:
        """Apply the reverse Cuthill-McKee algorithm to reduce bandwidth.

        Computes a symmetric row/column permutation ``perm`` using the
        Scipy :func:`_rcm_scipy` implementation and returns the permuted
        matrix ``A[perm][:, perm]`` together with the forward and inverse
        permutation arrays.

        The result is a setup-time host operation (not JIT'd) and is cached
        on the instance via :class:`_CacheBox`.

        Returns:
            ``(A_perm, perm, inv_perm)`` where

            * ``A_perm`` — :class:`DiaMatrix` with reduced bandwidth.
            * ``perm`` — 1-D int array: ``A_perm[i, j] = A[perm[i], perm[j]]``.
            * ``inv_perm`` — 1-D int array satisfying
              ``inv_perm[perm[i]] == i``, used to un-permute the solution.

        Example::

            A_perm, perm, inv_perm = A.rcm()
            x_perm = A_perm.solve(b[perm])
            x = x_perm[inv_perm]
        """
        _box: _CacheBox[_RCMResult] | None = getattr(self, "_rcm_cache", None)
        if _box is not None:
            return _box.value

        n, m = self.shape
        if n != m:
            raise ValueError("RCM permutation is only defined for square matrices.")
        perm = _rcm_scipy(self.data, self.offsets, self.shape)
        new_data, new_offsets = _permute_dia(self.data, self.offsets, (n, m), perm)

        A_perm = DiaMatrix(
            data=new_data,
            offsets=new_offsets,
            shape=(n, n),
        )
        inv_perm = jnp.argsort(perm).astype(jnp.int32)
        result = _RCMResult(A_perm, perm, inv_perm)
        object.__setattr__(self, "_rcm_cache", _CacheBox(result))
        return result


class DiagonalMatrix(DiaMatrix):
    """Square main-diagonal matrix with coefficient-shaped fast paths."""

    def __init__(self, diagonal: Array, dtype: jnp.dtype | None = None) -> None:
        diagonal = jnp.asarray(diagonal, dtype=dtype)
        if diagonal.ndim != 1:
            raise ValueError(
                f"DiagonalMatrix requires a 1-D diagonal, got shape {diagonal.shape}"
            )
        n = int(diagonal.shape[0])
        super().__init__(data=diagonal[None, :], offsets=(0,), shape=(n, n))

    @property
    def is_diagonal(self) -> bool:
        return True

    def diagonal(self, k: int = 0) -> Array:
        if k == 0:
            return self.data[0]
        n = max(self.shape[0] - abs(k), 0)
        return jnp.zeros(n, dtype=self.data.dtype)

    def diagonal_or_none(self) -> Array:
        return self.data[0]

    def matvec(self, x: Array, axis: int = 0) -> Array:  # ty: ignore[invalid-attribute-override]
        diagonal = self.diagonal()
        if x.ndim == 1:
            return diagonal * x
        if diagonal.shape == x.shape:
            return diagonal * x
        axis = axis % x.ndim
        if diagonal.size == x.size and diagonal.shape[0] != x.shape[axis]:
            return (diagonal * x.reshape((-1,))).reshape(x.shape)
        shape = [1] * x.ndim
        shape[axis] = diagonal.shape[0]
        return diagonal.reshape(tuple(shape)) * x

    def rmatvec(self, x: Array, axis: int = -1) -> Array:  # ty: ignore[invalid-attribute-override]
        """Multiply ``x @ A`` contracting ``axis`` of ``x``.

        A diagonal matrix is its own transpose, so this is the elementwise
        product :meth:`matvec` performs, and delegates to it. Overridden so a
        single diagonal does not take the banded path, which pads ``x`` by
        ``m - 1`` on each side of the contracted axis.
        """
        return self.matvec(x, axis=axis)

    def lu_solve(
        self,
        b: Array,
        axis: int = 0,
        *,
        pivot: bool = False,
        method: DiaMatrixSolveMethod | str = DiaMatrixSolveMethod.AUTO,
        auto_threshold: int = 100,
    ) -> Array:
        return _solve_diagonal(self.diagonal(), b, axis)

    solve = lu_solve

    def lu_factor(self, *, pivot: bool = False) -> LUFactors:
        return LUFactors(
            L=DiagonalMatrix(jnp.ones_like(self.diagonal())),
            U=self,
            shape=self.shape,
        )

    def pin(
        self, constraints: dict[int, complex] | tuple[tuple[int, complex], ...]
    ) -> PinnedDiaMatrix:
        """Return a :class:`PinnedDiaMatrix` with the given DOFs fixed.

        Args:
            constraints: Mapping from DOF index to pinned value (real or
                complex), e.g. ``{0: 0.0}`` or ``{0: 0.0, -1: 1.0 + 2.0j}``.
                Negative indices are supported (Python-style, relative to
                ``n``).  Positive indices must be in ``[0, n)``, otherwise
                :exc:`IndexError` is raised.  Alternatively, a tuple of
                ``(row_index, value)`` pairs can be provided.

        Returns:
            :class:`PinnedDiaMatrix` whose :meth:`~PinnedDiaMatrix.solve` method
            modifies the RHS and solves in one call.
        """
        from jaxfun.la.pinned import PinnedDiaMatrix

        if isinstance(constraints, dict):
            constraints = tuple(sorted(constraints.items()))
        norm_constraints, _, data = self._pin(constraints)
        return PinnedDiaMatrix(
            DiagonalMatrix(data[0]),
            tuple((int(i), pin_value_to_scalar(j)) for i, j in norm_constraints),
        )

    @property
    def T(self) -> DiagonalMatrix:
        return self

    def scale(self, alpha: complex | Array) -> DiagonalMatrix:
        return DiagonalMatrix(self.diagonal() * alpha)

    def power(self, q: int) -> DiagonalMatrix:
        return DiagonalMatrix(self.diagonal() ** q)

    def crop(self, n: int, m: int) -> DiagonalMatrix | DiaMatrix:
        if n != m:
            return super().crop(n, m)
        return DiagonalMatrix(self.diagonal()[:n])

    def astype(self, dtype: jnp.dtype) -> DiagonalMatrix:
        return DiagonalMatrix(self.diagonal().astype(dtype))

    @overload
    def __add__(self, other: DiaMatrix) -> DiaMatrix: ...
    @overload
    def __add__(self, other: Matrix) -> Matrix: ...
    def __add__(self, other: DiaMatrix | Matrix) -> DiaMatrix | Matrix:
        from jaxfun.la import Matrix

        if isinstance(other, DiaMatrix):
            self._check_same_shape(other)
            if other.is_diagonal:
                return DiagonalMatrix(self.diagonal() + other.diagonal())
            return DiaMatrix.__add__(self, other)
        if isinstance(other, Matrix):
            self._check_same_shape(other)
            return other + self
        return NotImplemented

    @overload
    def __sub__(self, other: DiaMatrix) -> DiaMatrix: ...
    @overload
    def __sub__(self, other: Matrix) -> Matrix: ...
    def __sub__(self, other: DiaMatrix | Matrix) -> DiaMatrix | Matrix:
        from jaxfun.la import Matrix

        if isinstance(other, DiaMatrix):
            self._check_same_shape(other)
            if other.is_diagonal:
                return DiagonalMatrix(self.diagonal() - other.diagonal())
            return DiaMatrix.__sub__(self, other)
        if isinstance(other, Matrix):
            self._check_same_shape(other)
            return Matrix(self.todense() - other.data)
        return NotImplemented

    @overload
    def __rsub__(self, other: DiaMatrix) -> DiaMatrix: ...
    @overload
    def __rsub__(self, other: Matrix) -> Matrix: ...
    def __rsub__(self, other: DiaMatrix | Matrix) -> DiaMatrix | Matrix:
        from jaxfun.la import Matrix

        if isinstance(other, DiaMatrix):
            self._check_same_shape(other)
            if other.is_diagonal:
                return DiagonalMatrix(other.diagonal() - self.diagonal())
            return DiaMatrix.__rsub__(self, other)
        if isinstance(other, Matrix):
            self._check_same_shape(other)
            return Matrix(other.data - self.todense())
        return NotImplemented


@jax.jit(static_argnums=(1, 2, 3))
def _permute_dia_kernel(
    data: Array,
    offsets: tuple[int, ...],
    shape: tuple[int, int],
    new_offsets: tuple[int, ...],
    perm: Array,
) -> Array:
    """JIT-compiled scatter kernel for :func:`_permute_dia`.

    Takes the output offset set as a static argument so the output shape
    ``(len(new_offsets), m)`` is known at compile time.  An extra scratch
    row (index ``len(new_offsets)``) absorbs writes for structural zeros
    whose new diagonal is not in *new_offsets*.

    Args:
        data: Column-aligned DIA data of shape ``(n_diags, n_cols)``.
        offsets: Static diagonal offsets of *data*.
        shape: Static ``(n, m)`` matrix shape.
        new_offsets: Static sorted diagonal offsets of the output matrix.
        perm: Permutation array of length ``n``.

    Returns:
        New DIA data array of shape ``(len(new_offsets), m)``.
    """
    n, m = shape
    n_new = len(new_offsets)
    inv_perm = jnp.argsort(perm).astype(jnp.int32)

    # Build lookup: offset value → row index in new_data.
    # Offsets range from -(n-1) to (n-1); shift so index 0 = offset -(n-1).
    # Entries absent from new_offsets map to n_new (scratch row).
    shift = n - 1
    lookup = jnp.full(2 * n - 1, jnp.int32(n_new), dtype=jnp.int32)
    for ri, nk in enumerate(new_offsets):
        lookup = lookup.at[nk + shift].set(jnp.int32(ri))

    # Allocate output with one extra scratch row.
    new_data = jnp.zeros((n_new + 1, m), dtype=data.dtype)

    for ki, k in enumerate(offsets):
        col_start = max(0, k)
        length = min(m - col_start, n - max(0, -k))
        if length <= 0:
            continue
        col_idx = jnp.arange(col_start, col_start + length, dtype=jnp.int32)
        new_cs = inv_perm[col_idx]
        new_rs = inv_perm[col_idx - jnp.int32(k)]
        row_indices = lookup[new_cs - new_rs + shift]
        new_data = new_data.at[row_indices, new_cs].set(
            data[ki, col_start : col_start + length]
        )

    return new_data[:n_new]


def _permute_dia(
    data: Array,
    offsets: tuple[int, ...],
    shape: tuple[int, int],
    perm: Array,
) -> tuple[Array, tuple[int, ...]]:
    """Symmetrically permute a DIA matrix.

    Computes ``A_perm[i, j] = A[perm[i], perm[j]]`` and returns the result in
    column-aligned DIA format.

    The output diagonal set is determined at Python level using NumPy on the
    concrete arrays (since ``perm`` is always materialised at setup time), then
    passed as a static argument to the JIT-compiled :func:`_permute_dia_kernel`
    which performs the actual gather/scatter.

    Args:
        data: Column-aligned DIA data array of shape ``(n_diags, n_cols)``.
        offsets: Diagonal offsets corresponding to rows of *data*.
        shape: ``(n_rows, n_cols)`` of the original matrix.
        perm: Permutation array of length ``n``.

    Returns:
        ``(new_data, new_offsets)`` in column-aligned DIA format with the same
        dtype as *data*.
    """
    import numpy as np

    n, m = shape
    perm_np = np.asarray(perm)
    inv_perm_np = np.argsort(perm_np)
    data_np = np.asarray(data)

    # Determine new_offsets from concrete values — pure NumPy, no JIT needed.
    new_ks: set[int] = set()
    for ki, k in enumerate(offsets):
        col_start = max(0, k)
        length = min(m - col_start, n - max(0, -k))
        if length <= 0:
            continue
        col_idx = np.arange(col_start, col_start + length)
        row_idx = col_idx - k
        nz = data_np[ki, col_start : col_start + length] != 0
        if not nz.any():
            continue
        new_cs = inv_perm_np[col_idx[nz]]
        new_rs = inv_perm_np[row_idx[nz]]
        new_ks.update(map(int, new_cs - new_rs))

    if not new_ks:
        return jnp.zeros((0, m), dtype=data.dtype), ()

    new_offsets = tuple(sorted(new_ks))
    new_data = _permute_dia_kernel(data, offsets, shape, new_offsets, perm)
    return new_data, new_offsets


def _rcm_scipy(
    data: Array,
    offsets: tuple[int, ...],
    shape: tuple[int, int],
) -> Array:
    """Compute the RCM permutation via :func:`scipy.sparse.csgraph.reverse_cuthill_mckee`.

    Args:
        data: Column-aligned DIA data array.
        offsets: Diagonal offsets.
        shape: ``(n, m)`` matrix shape.

    Returns:
        1-D ``int32`` JAX array ``perm`` of length ``n``.
    """  # noqa: E501
    import numpy as np
    import scipy.sparse as sp_sparse
    from scipy.sparse.csgraph import reverse_cuthill_mckee

    n, m = shape
    sp_dia = sp_sparse.dia_matrix(
        (np.asarray(data), list(offsets)), shape=(n, m)
    ).tocsr()
    perm_np = reverse_cuthill_mckee(sp_dia, symmetric_mode=False).astype(np.int32)
    return jnp.array(perm_np)


@jax.jit(static_argnums=(2, 3, 4))
def _merge_jit_kernel(
    data_a: Array,
    data_b: Array,
    self_offsets: tuple[int, ...],
    other_offsets: tuple[int, ...],
    sign: float,
) -> Array:
    """JIT-compiled core of :meth:`DiaMatrix._merge`.

    Keyed on the static offset tuples and sign so that repeated additions of
    matrices with the same sparsity pattern hit the JIT cache and run with
    zero Python overhead and zero host↔device transfers.

    Returns a ``(len(all_offsets), m)`` array of the merged diagonal data,
    where ``all_offsets = sorted(self_offsets | other_offsets)``.
    """
    all_offsets: tuple[int, ...] = tuple(sorted(set(self_offsets) | set(other_offsets)))
    self_map = {off: i for i, off in enumerate(self_offsets)}
    other_map = {off: i for i, off in enumerate(other_offsets)}

    # The loop is over static offsets so it unrolls completely at trace time.
    rows: list[Array] = []
    for k in all_offsets:
        in_self = k in self_map
        in_other = k in other_map
        if in_self and in_other:
            row = data_a[self_map[k]] + sign * data_b[other_map[k]]
        elif in_self:
            row = data_a[self_map[k]]
        else:
            row = sign * data_b[other_map[k]]
        rows.append(row)

    return jnp.stack(rows)  # (n_out, m)


class LUFactors(nnx.Pytree):
    """Result of :meth:`DiaMatrix.lu_factor`.

    Holds the unit-lower-triangular factor ``L`` and the upper-triangular
    factor ``U`` as :class:`DiaMatrix` objects so that ``A ≈ L @ U``.

    With pivoting, as in LAPACK's ``gbtrf``, step ``k`` swaps row ``k`` with
    row ``pivots[k]`` and then eliminates below it; ``L`` holds each step's
    multipliers where that step computed them. ``perm`` is the permutation all
    the swaps compose to, ``P A = L' U``, where ``L'`` is ``L`` with the
    multipliers moved along by later swaps -- which a band cannot hold, since a
    row swapped down repeatedly carries its multipliers ever further from the
    diagonal. The solve replays the swaps one step at a time instead.

    Example::

        A = diags([jnp.ones(4), -2 * jnp.ones(5), jnp.ones(4)], (-1, 0, 1))
        lu = A.lu_factor()
        x = lu.solve(jnp.ones(5))
    """

    def __init__(
        self,
        L: DiaMatrix,
        U: DiaMatrix,
        shape: tuple[int, int],
        perm: Array | None = None,
        pivots: Array | None = None,
    ):
        self.L = nnx.data(L)
        self.U = nnx.data(U)
        self.shape = shape
        self.perm = perm
        self.pivots = pivots

    @jax.jit(static_argnums=(2,))
    def solve(self, b: Array, axis: int = 0) -> Array:
        """Solve ``A x = b`` using forward then backward substitution.

        The row permutation recorded during factorisation is applied to ``b``
        before forward elimination (i.e. solves ``L U x = P b``).

        Args:
            b:    Right-hand side array.  ``b.shape[axis]`` must equal ``n``.
            axis: The axis of ``b`` along which the system is solved.  All
                  other axes are treated as independent batch dimensions.
                  The output has the same shape as ``b``.

        Examples::

            lu.solve(b)  # b shape (n,)        → (n,)
            lu.solve(B, axis=0)  # B shape (n, k)      → (n, k)
            lu.solve(B, axis=1)  # B shape (k, n)      → (k, n)
            lu.solve(T, axis=2)  # T shape (a, b, n)   → (a, b, n)

        Returns:
            Solution array with the same shape as ``b``.
        """
        if self.pivots is None and self.L.is_diagonal and self.U.is_diagonal:
            # Nothing to substitute: L is the unit diagonal and U carries the
            # matrix itself, so the solve is a division. Worth taking here rather
            # than leaving it to `_backward_substitution`, which reaches the same
            # divide only after moving the solved axis to the front and reversing
            # it twice -- for a divide that shuffling is the whole cost.
            return _solve_diagonal(self.U.diagonal(), b, axis)

        n = self.shape[0]

        if b.ndim == 1:
            if self.pivots is not None:
                y = _forward_elimination_pivoted(self.L, self.pivots, b)
            else:
                y = _forward_elimination(self.L, b)
            return _backward_substitution(self.U, y)

        # N-D case: normalise the solved axis to position 0.
        axis = axis % b.ndim
        b_moved = jnp.moveaxis(b, axis, 0)  # (n, *rest)
        rest_shape = b_moved.shape[1:]
        batch = b_moved.size // n
        b2d = b_moved.reshape(n, batch)  # (n, batch)

        if self.pivots is not None:
            y2d = _forward_elimination_pivoted(self.L, self.pivots, b2d)
        else:
            y2d = _forward_elimination(self.L, b2d)
        x2d = _backward_substitution(self.U, y2d)  # (n, batch)

        x_moved = x2d.reshape((n,) + rest_shape)
        return jnp.moveaxis(x_moved, 0, axis)

    def get_pivots(self) -> Array | None:
        """Return the composed row permutation, or None if no rows were swapped."""
        return self.perm

    def __repr__(self) -> str:
        n, m = self.shape
        return f"LUFactors(shape=({n}, {m}), L_offsets={self.L.offsets}, U_offsets={self.U.offsets})"  # noqa: E501


@jax.jit(static_argnums=(1, 2, 3))
def _lu_banded_no_pivot_kernel(band: Array, p: int, q: int, center: int) -> Array:
    """JIT-compiled banded LU *without* pivoting.

    Suitable for diagonally-dominant or positive-definite matrices.  Skips
    all pivot-search and row-swap operations, making each scan step cheaper
    than :func:`_lu_banded_kernel` by a factor of roughly ``bw``.

    Band convention: ``band[center + off, j] = A[j - off, j]``, ``center = p``,
    ``bw = p + q + 1``.

    Returns the in-place factored band (same shape as input).
    """
    n = band.shape[1]

    def elim_step(band: Array, k: Array) -> tuple[Array, None]:
        k = k.astype(int)
        pivot = band[center, k]

        def s_step(s: Array, band: Array) -> Array:
            in_i = (k + s) < n
            f = jnp.where(in_i, band[center - s, k] / pivot, 0.0)
            band = band.at[center - s, k].set(jnp.where(in_i, f, band[center - s, k]))

            def u_step(u: Array, band: Array) -> Array:
                j = k + u
                in_j = j < n
                safe_j = jnp.where(in_j, j, 0)
                return band.at[center + u - s, safe_j].add(
                    jnp.where(in_i & in_j, -f * band[center + u, safe_j], 0.0)
                )

            return jax.lax.fori_loop(1, q + 1, u_step, band)

        return jax.lax.fori_loop(1, p + 1, s_step, band), None

    band_lu, _ = jax.lax.scan(elim_step, band, jnp.arange(n, dtype=int))
    return band_lu


@jax.jit(static_argnums=(1, 2, 3))
def _lu_banded_kernel(
    band: Array, p: int, q_eff: int, center: int
) -> tuple[Array, Array]:
    """Banded LU with partial pivoting, as LAPACK's ``gbtrf``.

    Operates on the compact ``(bw, n)`` band array described in
    :meth:`DiaMatrix.lu_factor` rather than a dense ``(n, n)`` matrix,
    reducing both memory and compute from O(n²) to O(n·bw).

    Band convention:  ``band[center + off, j] = A[j - off, j]``
    (column-aligned DIA for diagonal offset ``off``), with ``center = p``: the
    ``p`` rows below the center take L's multipliers, and the ``q_eff + 1`` from
    the center up U, widened by ``p`` for the fill from row swaps.

    Step ``k`` swaps row ``k`` with the row of largest magnitude among
    ``k … k+p`` in column ``k`` -- in columns ``k`` and up only, so that the
    multipliers of earlier steps stay where they were computed -- then stores
    the new multipliers in column ``k`` and updates the rows below.

    Args:
        band:    ``(bw, n)`` band array with ``bw = center + q_eff + 1``.
        p:       Lower bandwidth (static).
        q_eff:   Effective upper bandwidth ``= q + p`` (static).
        center:  Band index of the main diagonal ``= p`` (static).

    Returns:
        ``(band_lu, pivots)`` -- the factored band, and for each step ``k``
        the row ``pivots[k]`` it swapped with row ``k``.
    """
    bw, n = band.shape
    width = q_eff + 1  # step k touches columns k .. k + q_eff
    padded = jnp.pad(band, ((0, 0), (0, q_eff)))
    cols = jnp.arange(width)
    rows_k = center + cols  # where row k sits in each of those columns
    below = jnp.arange(1, p + 1)
    t, dj = (a.ravel() for a in jnp.meshgrid(below, cols[1:], indexing="ij"))
    in_range = jnp.arange(p + 1)

    def step(padded: Array, k: Array) -> tuple[Array, Array]:
        W = jax.lax.dynamic_slice(padded, (0, k), (bw, width))
        # A[k + s, k] for s = 0..p lives at W[center - s, 0].
        candidates = jnp.where(k + in_range < n, jnp.abs(W[center - in_range, 0]), -1)
        r = jnp.argmax(candidates)
        rows_r = rows_k - r
        row_k, row_r = W[rows_k, cols], W[rows_r, cols]
        W = W.at[rows_k, cols].set(row_r).at[rows_r, cols].set(row_k)
        multipliers = W[center - below, 0] / W[center, 0]
        W = W.at[center - below, 0].set(multipliers)
        # A[k + t, k + dj] -= l_t A[k, k + dj]
        W = W.at[center + dj - t, dj].add(-multipliers[t - 1] * W[center + dj, dj])
        return jax.lax.dynamic_update_slice(padded, W, (0, k)), k + r

    padded, pivots = jax.lax.scan(step, padded, jnp.arange(n))
    return padded[:, :n], pivots


def _pivoted_forward(multipliers: Array, pivots: Array, b: Array) -> Array:
    """Apply LAPACK-style row swaps and multipliers to ``b``, as ``gbtrs`` does.

    Args:
        multipliers: ``(n, p)``; ``multipliers[k, t - 1]`` is what step ``k``
            subtracted from the row ``t`` below it.
        pivots: ``(n,)``; step ``k`` swapped row ``k`` with row ``pivots[k]``.
        b: ``(n, m)`` right-hand sides.

    Returns:
        ``y`` with ``L y = P b`` in the step-by-step sense of `LUFactors`.

    The carry is the window of rows ``k … k+p`` still to be finished, so the
    swap partner of every step is in it.
    """
    n, p = multipliers.shape
    window0 = b[: p + 1]
    incoming = jnp.concatenate([b[p + 1 :], jnp.zeros((p + 1, b.shape[1]), b.dtype)])

    def step(
        window: Array, xs: tuple[Array, Array, Array, Array]
    ) -> tuple[Array, Array]:
        k, r, l_k, nxt = xs
        s = r - k
        top, partner = window[0], window[s]
        window = window.at[s].set(top).at[0].set(partner)
        y_k = window[0]
        rest = window[1:] - l_k[:, None] * y_k[None, :]
        return jnp.concatenate([rest, nxt[None]]), y_k

    _, y = jax.lax.scan(
        step, window0, (jnp.arange(n), pivots, multipliers, incoming[:n])
    )
    return y


def _multiplier_columns(L: DiaMatrix, p: int | None = None) -> Array:
    """Return ``(n, p)`` with column ``t - 1`` the multipliers at offset ``-t``."""
    n = L.shape[0]
    strides = [-o for o in L.offsets if o < 0]
    p = max(strides, default=0) if p is None else p
    out = jnp.zeros((n, p), dtype=L.data.dtype)
    for stride in strides:
        out = out.at[:, stride - 1].set(L.data[L.offsets.index(-stride)])
    return out


@jax.jit
def _forward_elimination_pivoted(L: DiaMatrix, pivots: Array, b: Array) -> Array:
    """Solve the forward half of a pivoted `LUFactors`, for ``b`` of 1 or 2 dims."""
    multipliers = _multiplier_columns(L)
    if multipliers.shape[1] == 0:
        return b  # nothing below the diagonal, so nothing was swapped either
    b2d = b[:, None] if b.ndim == 1 else b
    y = _pivoted_forward(multipliers.astype(b2d.dtype), pivots, b2d)
    return y[:, 0] if b.ndim == 1 else y


def _lu_prune_tols(band_lu: Array, center: int, n: int) -> tuple[float, float]:
    """Return the tolerances below which a diagonal of L, and of U, is dropped.

    Elimination can leave structurally-zero diagonals with tiny residuals.
    L holds dimensionless multipliers while U carries the scale of the matrix,
    so each is measured against its own largest entry: against U's, the whole
    of L is dropped once the entries of the matrix are large enough.
    """
    eps = float(jnp.finfo(band_lu.dtype).eps) * n
    l_max = float(jnp.max(jnp.abs(band_lu[:center]), initial=0.0))
    u_max = float(jnp.max(jnp.abs(band_lu[center:])))
    return eps * l_max, eps * u_max


def _prefix_pays(p: int, q: int, n_stored: int, n: int) -> bool:
    """Whether log depth is worth its extra arithmetic for this band.

    Two quantities, both dimensionless. The prefix form multiplies the traffic
    by roughly ``r**2 / n_stored``, carrying an ``(n, r, r)`` companion stack
    where the factors carry ``n_stored`` diagonals. It divides the depth by
    roughly ``n / (2 log2 n)``, turning ``n`` sequential steps into that many
    levels. Take it when the depth it buys exceeds the traffic it costs.

    Written as a ratio rather than a fixed bound on ``r`` because the two cases
    are not alike. A per-wavenumber solve is thousands of systems wide, so its
    companion stack is real memory and a wide band is ruinous. A lone 1-D solve
    carries kilobytes whatever ``r`` is, and only depth is left to pay for --
    a fixed ``r`` cutoff cannot tell those apart, and rejected the mean-flow
    substitution for a band that costs it nothing.
    """
    r = max(p, q)
    if r == 0:
        return False
    traffic = (r * r) / max(n_stored, 1)
    depth = n / max(2.0 * math.log2(max(n, 2)), 1.0)
    return traffic <= depth


def _use_prefix_substitution(p: int, q: int, n_stored: int, n: int) -> bool:
    """Whether to resolve the substitutions in log depth rather than in order.

    The sequential scan is ``n`` steps of a few multiply-adds; the prefix form
    is ``O(log n)`` steps of ``r x r`` matmuls. Which wins is a property of the
    backend as well as the band: a step costs a kernel launch on an
    accelerator, so depth is what is paid for there, while on CPU a step is a
    loop iteration and the extra arithmetic is the whole cost -- measured at
    10-60x slower across every size tried. `_prefix_pays` weighs the band.

    `JAXFUN_LU_SUBSTITUTION_ALGORITHM` (``scan`` | ``prefix`` | ``auto``)
    overrides it, which is how the two get compared on new hardware. The one
    setting covers both callers -- the plain `DiaMatrix` solve here and the
    per-wavenumber solve in `la/tpmatrix.py` -- because they resolve the same
    recurrence. That an LU substitution happens is not in question; the name
    refers to the algorithm that resolves it.
    """
    choice = os.environ.get("JAXFUN_LU_SUBSTITUTION_ALGORITHM", "auto").lower()
    if choice == "prefix":
        return True
    if choice == "scan":
        return False
    if choice != "auto":
        raise ValueError(
            f"JAXFUN_LU_SUBSTITUTION_ALGORITHM must be 'scan', 'prefix' or 'auto', "
            f"got {choice!r}."
        )
    return jax.default_backend() != "cpu" and _prefix_pays(p, q, n_stored, n)


def _affine_prefix(coef: Array, rhs: Array, r: int, stride: int = 1) -> Array:
    """``v_i = rhs_i - coef[i] . (v_{i-1}, ..., v_{i-r})``, in log depth.

    The state ``Y_i = (v_i, ..., v_{i-r+1})`` obeys an affine map
    ``Y_i = A_i Y_{i-1} + c_i`` with ``A_i`` a companion matrix, and affine maps
    compose associatively::

        (A_2, c_2) . (A_1, c_1) = (A_2 A_1, A_2 c_1 + c_2)

    So the recurrence is a prefix scan rather than a loop: `associative_scan`
    resolves it in ``O(log n)`` sequential steps instead of ``n``. ``Y_{-1}`` is
    zero, so the composed translation *is* the answer and the composed matrix is
    only scaffolding.

    Costs more arithmetic than the sequential form -- ``r x r`` matmuls at every
    level against ``r`` multiply-adds per step -- and trades it for depth. See
    `_use_prefix_substitution` for who chooses.

    ``stride`` is the greatest common divisor of the couplings the band actually
    has: when every present diagonal sits at a multiple of it, index ``i`` only
    ever reaches ``i - stride``, ``i - 2*stride``, ... and the recurrence falls
    apart into ``stride`` chains that never meet. Solving them as a batch of
    length ``n/stride`` shrinks the companion from ``r`` to ``r/stride``, so the
    stack holds ``r/stride`` squared per element instead of ``r`` squared and
    each composition is a cube of that. Splitting along ``n`` costs nothing to
    set up: the chains fall out of a reshape, not a gather.

    Where that saving actually shows up is not where the flop count suggests.
    On an accelerator the scan is launch-bound until ``n*k`` is large, so a
    wider band whose companion merely shrinks tends to come out level; the gain
    concentrates in the ``r == stride`` case, where the companion collapses to a
    scalar and the matmuls leave the graph entirely, and at the large end where
    there is enough work to escape the floor. On CPU the ranking is different
    again -- the scalar case is the one that can lose there -- so do not carry a
    threshold tuned on one backend over to the other.

    Args:
        coef: ``(n, r)``; ``coef[i, j]`` multiplies ``v_{i-1-j}``.
        rhs: ``(n, k)``, one column per right-hand side.
        r: Order of the recurrence. Must be a multiple of ``stride``.
        stride: Spacing of the couplings; 1 leaves the recurrence undivided.

    Returns:
        ``(n, k)``.
    """
    n, k = rhs.shape
    dt = rhs.dtype
    rr = r // stride
    m = -(-n // stride)  # ceil; the tail is padded away below

    # Pad at the end only. `v_i` reads strictly earlier indices, so no real
    # entry can see a padded one, and the padded rows carry zero coefficients
    # and zero right-hand side, hence contribute nothing to keep.
    pad = m * stride - n
    if pad:
        coef = jnp.pad(coef, ((0, pad), (0, 0)))
        rhs = jnp.pad(rhs, ((0, pad), (0, 0)))

    # Within a chain only the couplings at multiples of `stride` survive, which
    # are columns ``stride-1, 2*stride-1, ...``; drop the rest first so the
    # reshape moves as little as possible. Row-major reshape then puts index
    # ``i`` at ``(i // stride, i % stride)``, making axis 1 the chain index.
    cf = coef[:, stride - 1 :: stride].reshape(m, stride, rr)
    rh = rhs.reshape(m, stride, k)

    if rr == 1:
        # One coupling per chain leaves a scalar recurrence: the companion is
        # 1x1 and composing two of them is a multiply, so there is nothing for
        # the matmul path to do.
        a = -cf[:, :, 0].astype(dt)  # (m, stride)

        def combine_scalar(
            left: tuple[Array, Array], right: tuple[Array, Array]
        ) -> tuple[Array, Array]:
            a_l, c_l = left
            a_r, c_r = right
            return (a_r * a_l, a_r[..., None] * c_l + c_r)

        _, c_out = jax.lax.associative_scan(combine_scalar, (a, rh))
        return c_out.reshape(m * stride, k)[:n]

    A = jnp.zeros((m, stride, rr, rr), dtype=dt).at[:, :, 0, :].set(-cf.astype(dt))
    j = jnp.arange(rr - 1)
    A = A.at[:, :, j + 1, j].set(jnp.ones(rr - 1, dtype=dt))
    c = jnp.zeros((m, stride, rr, k), dtype=dt).at[:, :, 0, :].set(rh)

    def combine(
        left: tuple[Array, Array], right: tuple[Array, Array]
    ) -> tuple[Array, Array]:
        A_l, c_l = left
        A_r, c_r = right
        # Full precision: a GPU's default lets float32 matmuls run in TF32, and
        # products of many companions do not survive that.
        full = jax.lax.Precision.HIGHEST
        return (
            jnp.matmul(A_r, A_l, precision=full),
            jnp.matmul(A_r, c_l, precision=full) + c_r,
        )

    # The scan runs down axis 0; the chain axis rides along as a batch dimension
    # that matmul broadcasts over.
    _, c_out = jax.lax.associative_scan(combine, (A, c))
    return c_out[:, :, 0, :].reshape(m * stride, k)[:n]


@jax.jit
def _forward_elimination(L: DiaMatrix, b: Array) -> Array:
    """Solve ``L y = b`` where ``L`` is unit-lower-triangular (DiaMatrix).

    The scan carry is a sliding window of the last ``p`` computed values
    (bandwidth ``p``), so carry shape is ``(p, k)`` rather than ``(n, k)``.
    Each computed ``y[i]`` is emitted as the scan output and stacked into the
    full solution array automatically by ``jax.lax.scan``.

    Column-aligned DIA: for sub-diagonal at offset ``-s``,
    ``data[idx][i-s] = L[i, i-s]``.  Pre-shifting the data row by ``s``
    positions gives ``l_s[i] = L[i, i-s]`` directly.
    """
    n = L.shape[0]
    offsets = L.offsets

    scalar = b.ndim == 1
    b2d = b[:, None] if scalar else b  # (n, k)
    k = b2d.shape[1]

    # Build l_mat only for sub-diagonals that actually exist (skip zero rows).
    # The window still has size p (= max stride), but win_indices selects the
    # correct slots for each present diagonal — avoiding wasted dot-product
    # work on zero diagonals (e.g. only s∈{2,4} for offsets (-4,-2,0,2,4)).
    sub_strides: list[int] = sorted(-o for o in offsets if o < 0)
    if not sub_strides:
        return b  # L is identity

    p = sub_strides[-1]  # max lookback
    win_indices = jnp.array([s - 1 for s in sub_strides])  # static window slots

    l_rows: list[Array] = []
    for s in sub_strides:
        idx = offsets.index(-s)
        d = L.data[idx]
        # d[j] = L[j+s, j]; shift right by s → row[i] = L[i, i-s]
        l_rows.append(jnp.concatenate([jnp.zeros(s, dtype=d.dtype), d[: n - s]]))

    l_mat = jnp.stack(l_rows)  # (d, n);  d = number of present sub-diagonals

    # carry: window[:, :] where window[j] = y[i-1-j] — the last p y-values.
    # Only the d present diagonals contribute; their window slots are win_indices.

    # Couplings all at multiples of `g` mean `g` chains that never interact, so
    # the prefix form solves them as a batch of length n/g with an order-p/g
    # companion. Both are what it actually costs, hence what the heuristic is
    # asked about.
    g = math.gcd(*sub_strides)
    if _use_prefix_substitution(p // g, 0, len(offsets), n // g):
        # Same recurrence, resolved by composing affine maps. The window slots
        # an absent sub-diagonal would occupy are simply zero here, which the
        # companion matrix carries for free.
        coef = jnp.zeros((n, p), dtype=b.dtype)
        for row, stride in enumerate(sub_strides):
            coef = coef.at[:, stride - 1].set(l_mat[row].astype(b.dtype))
        ys = _affine_prefix(coef, b2d, p, g)
        return ys[:, 0] if scalar else ys

    def step(window: Array, xs: tuple) -> tuple[Array, Array]:
        bi, l_i = xs  # (k,), (d,)
        yi = bi - jnp.einsum("d,dk->k", l_i, window[win_indices])
        new_window = jnp.concatenate([yi[None, :], window[:-1, :]], axis=0)
        return new_window, yi  # carry (p, k);  output (k,)

    window0 = jnp.zeros((p, k), dtype=b.dtype)
    _, ys = jax.lax.scan(step, window0, (b2d, l_mat.T))  # ys: (n, k)
    return ys[:, 0] if scalar else ys


@jax.jit
def _backward_substitution(U: DiaMatrix, b: Array) -> Array:
    """Solve ``U x = b`` where ``U`` is upper-triangular (DiaMatrix).

    The scan carry is a sliding window of the ``q`` most-recently computed
    values (upper bandwidth ``q``); the scan runs in reverse order
    ``i = n-1, n-2, ..., 0``.

    Column-aligned DIA: for super-diagonal at offset ``+s``,
    ``data[idx][i+s] = U[i, i+s]``.  Shifting the data row left by ``s``
    gives ``u_s[i] = U[i, i+s]`` directly.
    """
    n = U.shape[0]
    offsets = U.offsets

    scalar = b.ndim == 1
    b2d = b[:, None] if scalar else b  # (n, k)
    k = b2d.shape[1]

    main_idx = offsets.index(0)
    diag_d = U.data[main_idx]  # diag_d[i] = U[i, i]

    # Build u_mat only for super-diagonals that actually exist (skip zero rows).
    # The window still has size q (= max stride), but win_indices selects the
    # correct slots for each present diagonal.
    super_strides: list[int] = sorted(o for o in offsets if o > 0)

    # Reverse all xs so the scan runs from i = n-1 down to 0.
    rev = jnp.arange(n - 1, -1, -1)
    b_rev = b2d[rev]  # (n, k)
    diag_rev = diag_d[rev]  # (n,)

    if not super_strides:
        # Pure diagonal: no coupling, no window needed.
        xs_rev = b_rev / diag_rev[:, None]  # (n, k)
        x = xs_rev[rev]  # un-reverse
        return x[:, 0] if scalar else x

    q = super_strides[-1]  # max lookahead
    win_indices = jnp.array([s - 1 for s in super_strides])  # static window slots

    u_rows: list[Array] = []
    for s in super_strides:
        idx = offsets.index(s)
        d = U.data[idx]
        # d[i+s] = U[i, i+s]; shift left by s: d[s:n] ++ zeros(s)
        u_rows.append(jnp.concatenate([d[s:n], jnp.zeros(s, dtype=d.dtype)]))

    u_mat = jnp.stack(u_rows)  # (d, n)
    u_mat_rev = u_mat[:, rev].T  # (n, d)

    # carry: window[j] = x[i+1+j] — next q solution values.
    # Only the d present diagonals contribute; their slots are win_indices.
    # See `_forward_elimination`: couplings at multiples of `g` split the
    # recurrence into `g` independent chains. Reversing the index does not
    # disturb that -- it only relabels which chain an index belongs to.
    g = math.gcd(*super_strides)
    if _use_prefix_substitution(0, q // g, len(offsets), n // g):
        # Reversed, this is the same forward recurrence; dividing by the main
        # diagonal on both sides puts it in the `rhs - coef . window` form the
        # prefix scan wants.
        coef = jnp.zeros((n, q), dtype=b.dtype)
        for row, stride in enumerate(super_strides):
            coef = coef.at[:, stride - 1].set(
                (u_mat_rev[:, row] / diag_rev).astype(b.dtype)
            )
        xs_pref = _affine_prefix(coef, b_rev / diag_rev[:, None], q, g)
        x = xs_pref[rev]
        return x[:, 0] if scalar else x

    def step(window: Array, xs: tuple) -> tuple[Array, Array]:
        bi, u_i, dii = xs  # (k,), (d,), ()
        xi = (bi - jnp.einsum("d,dk->k", u_i, window[win_indices])) / dii
        new_window = jnp.concatenate([xi[None, :], window[:-1, :]], axis=0)
        return new_window, xi  # carry (q, k);  output (k,)

    window0 = jnp.zeros((q, k), dtype=b.dtype)
    _, xs_out = jax.lax.scan(step, window0, (b_rev, u_mat_rev, diag_rev))
    # xs_out[t] = x[n-1-t]; un-reverse to get x[0..n-1].
    x = xs_out[rev]  # (n, k)
    return x[:, 0] if scalar else x


def diags(
    diagonals: list[Array],
    offsets: tuple[int, ...],
    shape: tuple[int, int] | None = None,
    dtype: jnp.dtype | None = None,
) -> DiaMatrix:
    """Construct a :class:`DiaMatrix` from diagonal arrays.

    Mirrors ``scipy.sparse.diags``.

    Args:
        diagonals: Sequence of 1-D arrays, one per diagonal.
        offsets: Diagonal offset(s) matching ``diagonals``.
        shape: ``(n, m)`` shape of the output matrix.  Inferred from diagonal
            lengths when omitted (produces a square matrix).
        dtype: Optional dtype.  Defaults to the common dtype of ``diagonals``.

    Returns:
        :class:`DiaMatrix` instance.

    Example:
        >>> A = diags(
        ...     [jnp.ones(4), -2 * jnp.ones(5), jnp.ones(4)], offsets=(-1, 0, 1)
        ... )  # 5x5 tridiagonal
        >>> A = diags(
        ...     [jnp.ones(3), -2 * jnp.ones(4), jnp.ones(4)],
        ...     offsets=(-1, 0, 1),
        ...     shape=(4, 6),
        ... )
    """
    diagonals = [jnp.asarray(d) for d in diagonals]

    if len(offsets) != len(diagonals):
        raise ValueError("offsets and diagonals must have the same length.")

    if shape is None:
        # Infer square shape: each diagonal of length L at offset k fits in
        # an (L + |k|) × (L + |k|) matrix.
        inferred = max(len(d) + abs(k) for d, k in zip(diagonals, offsets))
        n = m = inferred
    else:
        n, m = shape

    common_dtype = jnp.result_type(*diagonals) if dtype is None else dtype

    if offsets == (0,) and n == m:
        diagonal = diagonals[0].astype(common_dtype)
        if len(diagonal) == 1 and n > 1:
            diagonal = jnp.broadcast_to(diagonal, (n,))
        if len(diagonal) < n:
            diagonal = jnp.pad(diagonal, (0, n - len(diagonal)))
        return DiagonalMatrix(diagonal[:n])

    data_rows: list[Array] = []
    for d, k in zip(diagonals, offsets):
        d = d.astype(common_dtype)
        row = jnp.zeros(m, dtype=common_dtype)
        col_start = max(0, k)
        row_start = max(0, -k)
        diag_len = min(m - col_start, n - row_start)
        if len(d) == 1 and diag_len > 1:
            d = jnp.broadcast_to(d, (diag_len,))
        length = min(len(d), diag_len)
        if length > 0:
            # d[0] maps to A[row_start, col_start], i.e., column col_start
            row = row.at[col_start : col_start + length].set(d[:length])
        data_rows.append(row)

    data = jnp.stack(data_rows)  # (n_diags, m)
    return DiaMatrix(data=data, offsets=offsets, shape=(n, m))


def diakron(A: DiaMatrix, B: DiaMatrix) -> DiaMatrix:
    """Kronecker (tensor) product ``A ⊗ B`` of two DIA sparse matrices.

    When ``B`` is square (``p == q``), each pair of diagonals ``(k_a, k_b)``
    produces a single diagonal at offset ``k_a * p + k_b`` in the result, and
    the column-aligned data is the ravel of the outer product of the two
    row buffers.  When ``B`` is not square the method falls back to dense
    intermediates via :func:`jnp.kron`.

    Args:
        A: First DIA matrix of shape ``(m, n)``.
        B: Second DIA matrix of shape ``(p, q)``.

    Returns:
        A new :class:`DiaMatrix` of shape ``(m * p, n * q)`` representing the
        Kronecker product.

    Example:
        >>> import jax.numpy as jnp
        >>> I2 = diags([jnp.ones(2)], offsets=(0,), shape=(2, 2))
        >>> T3 = diags(
        ...     [-jnp.ones(2), 2 * jnp.ones(3), -jnp.ones(2)],
        ...     offsets=(-1, 0, 1),
        ... )
        >>> K = diakron(I2, T3)
        >>> K.shape
        (6, 6)
    """
    m, n = A.shape
    p, q = B.shape

    if p != q:
        # Non-square B: construct via dense intermediates.
        return DiaMatrix.from_dense(jnp.kron(A.todense(), B.todense()))

    # Fast DIA path — B is square (p == q).
    # For offset k_a in A and k_b in B the Kronecker product has a single
    # diagonal at K = k_a*p + k_b (result shape m*p × n*p).
    # Column j of the result splits as j = j0*p + j1 (j0 ∈ [0,n), j1 ∈ [0,p)),
    # and result.data[K_idx, j] = A.data[ka_idx, j0] * B.data[kb_idx, j1],
    # i.e. the ravel of the outer product A.data[ka, :] ⊗ B.data[kb, :].
    result_shape = (m * p, n * p)
    result_rows = m * p  # valid negative-offset bound: -(result_rows - 1)
    result_cols = n * p  # valid positive-offset bound:  (result_cols - 1)
    accumulated: dict[int, Array] = {}

    for ka_idx, k_a in enumerate(A.offsets):
        a_row = A.data[ka_idx]  # shape (n,)
        for kb_idx, k_b in enumerate(B.offsets):
            b_row = B.data[kb_idx]  # shape (p,)
            K = int(k_a) * p + int(k_b)
            # Skip diagonals entirely outside the result matrix.
            # The result has shape (result_rows, result_cols), so valid
            # offsets are [-(result_rows - 1), result_cols - 1].
            if result_cols <= K or -result_rows >= K:
                continue
            col_data: Array = (a_row[:, None] * b_row[None, :]).ravel()
            if K in accumulated:
                accumulated[K] = accumulated[K] + col_data
            else:
                accumulated[K] = col_data

    sorted_offsets = tuple(sorted(accumulated))
    result_data = jnp.stack([accumulated[k] for k in sorted_offsets])
    return DiaMatrix(data=result_data, offsets=sorted_offsets, shape=result_shape)


def _tridiag(n: int) -> tuple[Matrix, DiaMatrix]:
    """Return a symmetric tridiagonal nxn matrix as (dense_numpy, DiaMatrix)."""
    import numpy as np

    from .matrix import Matrix

    a = Matrix(
        np.diag(2 * np.ones(n))
        + np.diag(-np.ones(n - 1), 1)
        + np.diag(-np.ones(n - 1), -1)
    )
    A = DiaMatrix.from_dense(a.data, offsets=(-1, 0, 1))
    return a, A
