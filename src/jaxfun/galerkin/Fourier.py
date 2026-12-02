from typing import Self

import jax
import jax.numpy as jnp
import sympy as sp
from jax import Array

from jaxfun.coordinates import CoordSys
from jaxfun.la import DiaMatrix, diags
from jaxfun.typing import MeshKind
from jaxfun.utils.common import Domain, cache_static, jit_method, jit_vmap, ulp

from .orthogonal import OrthogonalSpace


class Fourier(OrthogonalSpace):
    """Complex exponential Fourier basis on a periodic 1D interval.

    Basis functions:
        E_k(x) = exp(i k x),  k = -N/2, ..., N/2-1   (N even)

    Coefficient ordering follows numpy / JAX fftfreq. The physical domain
    defaults to [0, 2π] unless provided.

    Args:
        N: Even number of modes (must satisfy N % 2 == 0).
        domain: Physical domain (defaults to [0, 2π]).
        system: Optional coordinate system.
        name: Space name (default "Fourier").
        fun_str: Symbol stem for basis functions (default "E").

    """

    # `backward` is an FFT/DCT, so derivatives stay in coefficient space.
    has_fast_transform = True

    def __init__(
        self,
        N: int,
        domain: Domain | None = None,
        system: CoordSys | None = None,
        name: str = "Fourier",
        fun_str: str = "E",
    ) -> None:
        assert N % 2 == 0, "Fourier must use an even number of modes"
        domain = Domain(0, 2 * sp.pi) if domain is None else domain
        OrthogonalSpace.__init__(
            self, N, domain=domain, system=system, name=name, fun_str=fun_str
        )

    @jit_vmap(in_axes=(0, None))
    def _evaluate2(self, X: float | Array, c: Array) -> Array:
        r"""Evaluate Fourier series at arbitrary (not necessarily uniform) X.

        Uses an explicit loop (fori_loop) accumulating:
            p(X) = sum_{j} c_j exp(i k_j X)

        Args:
            X: Evaluation point(s) in physical domain.
            c: Expansion coefficients (length N).

        Returns:
            Array of p(X) with shape matching X.
        """
        k: Array = self.wavenumbers()

        def body_fun(i: int, c1: Array) -> Array:
            return c1 + c[i] * jax.lax.exp(1j * k[i] * X)

        c0 = jnp.ones_like(X, dtype=complex) * c[0]
        return jax.lax.fori_loop(1, len(c), body_fun, c0)

    @cache_static
    def quad_points_and_weights(self, N: int | None = None) -> tuple[Array, Array]:
        """Return equispaced quadrature points and uniform weights.

        Args:
            N: Number of points (defaults to self.num_quad_points if None).

        Returns:
            (points, weights) where points.shape == (N,) and weights == 2π/N.
        """
        N = self.num_quad_points if N is None else N
        points = jnp.arange(N, dtype=float) * 2 * jnp.pi / N
        return points, jnp.full(N, 2 * jnp.pi / N)

    def integration_points_and_weights(
        self, N: int | None = None
    ) -> tuple[Array, Array]:
        """Return the equispaced points and weights 2π/N; the weight function is 1."""
        return self.quad_points_and_weights(N)

    @jit_vmap(in_axes=(0, None), static_argnums=2)
    def eval_basis_function(self, X: float | Array, i: int) -> Array:
        """Evaluate single basis function exp(i k_i X).

        Args:
            X: Points in domain.
            i: Basis index (0 <= i < N).

        Returns:
            exp( i * k_i * X ).
        """
        X = jnp.asarray(X)
        return jax.lax.exp(1j * self.wavenumbers()[i] * X)

    @jit_vmap(in_axes=0)
    def eval_basis_functions(self, X: float | Array) -> Array:
        """Evaluate all basis functions at points X.

        Args:
            X: Points in domain.

        Returns:
            Array shape (N,) for each X containing exp(i k_j X).
        """
        X = jnp.asarray(X)
        return jax.lax.exp(1j * self.wavenumbers() * X)

    @jit_method(static_argnums=2)
    def evaluate_basis_derivative(self, X: Array, k: int = 0) -> Array:
        """Return k-th derivative Vandermonde."""
        # `wavenumbers` decides for itself whether there is a Nyquist mode to
        # eliminate, which is not the same test in every Fourier layout.
        v = self.wavenumbers(eliminate_highest_freq=bool(k % 2))
        y = self.eval_basis_functions(X)
        z = (1j * v) ** k * y
        return z

    @jit_method(static_argnums=2)
    def backward(self, c: Array, N: int | None = None) -> Array:
        """Inverse FFT (possible padding) to physical space.

        Args:
            c: Coefficient array.
            N: Transform length. If N > len(c), pads coefficients with zeros in the
                middle (high wavenumbers).

        Returns:
            Inverse FFT samples (complex), norm="forward".
        """
        n: int = self.N if N is None else N
        assert n >= len(c), "Backward transform only supports padding, not truncation"
        if n > len(c):
            c = jnp.hstack(
                (
                    c[: len(c) // 2],
                    jnp.zeros(n - len(c), dtype=c.dtype),
                    c[len(c) // 2 :],
                )
            )
        return jnp.fft.ifft(c, norm="forward")

    def _scalar_product_ref(self, u: Array) -> Array:
        """Return inner products <u, E_k> via forward FFT, without the measure.

        `OrthogonalSpace.scalar_product` applies `sg` on top of this.

        Args:
            u: Physical samples (length N).

        Returns:
            Coefficients scaled by 2π / domain_factor.
        """
        out = jnp.fft.fft(u, norm="forward") * 2 * jnp.pi / float(self.domain_factor)
        if len(u) > self.N:
            return out[self.wavenumbers()]
        return out

    @jit_method
    def forward(self, u: Array) -> Array:
        """Forward FFT (physical -> spectral coefficients).

        Args:
            u: Physical array.
            N: Target number of modes for transform length. If N < len(u) then
                the output is truncated.
        """
        assert len(u) >= self.N, (
            "Forward transform only supports truncation, not padding"
        )
        out = jnp.fft.fft(u, norm="forward")
        if len(u) > self.N:
            return out[self.wavenumbers()]
        return out

    def resize_coefficients(self, c: Array, N: int) -> Array:
        """Return the coefficients `c` padded with zeros, or truncated, at the
        high wavenumbers to length N (even)."""
        n = len(c)
        if n <= N:
            return jnp.hstack(
                (c[: n // 2], jnp.zeros(N - n, dtype=c.dtype), c[n // 2 :])
            )
        return jnp.hstack((c[: N // 2], c[n - N // 2 :]))

    def projection_roundoff(self) -> float:
        """Return the roundoff of `forward`, relative to the largest coefficient.

        The fast transform keeps it close to machine precision for any N.
        """
        return float(ulp(10))

    def trimmed_dim(self, c: Array, tol: float) -> int:
        """Return the smallest even length that `resize_coefficients` can cut
        `c` to while dropping only modes with |c_k| <= tol."""
        k = jnp.abs(jnp.fft.fftfreq(len(c), 1 / len(c)))[jnp.abs(c) > tol]
        kmax = int(k.max()) if k.size else 0
        return min(len(c), 2 * kmax + 2)

    def product_dim(self, M: int, N: int) -> int:
        """Return the number of modes that hold exactly the product of two series
        of M and N (even) modes."""
        return M + N

    @property
    def reference_domain(self) -> Domain:
        """Return canonical reference domain [0, 2π]."""
        return Domain(0, 2 * sp.pi)

    @cache_static
    def wavenumbers(
        self, N: int | None = None, eliminate_highest_freq: bool = False
    ) -> Array:
        """Return ordered integer wavenumbers matching FFT layout.

        Args:
            N: Number of modes (None -> self.N).

        Returns:
            Integer array of length N with ordering from fftfreq.
        """
        N = self.N if N is None else N
        indices = jnp.arange(N)
        k = jnp.where(indices < (N + 1) // 2, indices, indices - N)
        if eliminate_highest_freq and N % 2 == 0:
            k = k.at[N // 2].set(0)
        return k

    def norm_squared(self) -> Array:
        """Return L2 norm squared of each basis function over [0, 2π]."""
        return jnp.ones(self.N) * 2 * jnp.pi

    def derivative_coeffs(self, c: Array, k: int = 0) -> Array:
        """
        Args:
            c: Coefficients of orthogonal series.
            k: Order of derivative to compute.

        Returns:
            Array (N,) of coefficients for the k'th derivative of the series.
        """
        if k == 0:
            return c

        m = self.wavenumbers(eliminate_highest_freq=k % 2 == 1)
        return (1j * m) ** k * c

    @cache_static
    def mesh(
        self, kind: MeshKind | str = MeshKind.QUADRATURE, N: int | None = None
    ) -> Array:
        """Return (periodic) sampling mesh in true domain.

        Args:
            kind: Mesh type for backward evaluation (MeshKind.QUADRATURE or
                MeshKind.UNIFORM).
            N: Number of points (defaults to self.num_quad_points).
        """
        # Both quadrature and uniform meshes are equispaced for Fourier, so ignore kind.
        a, b = self.domain
        N = self.num_quad_points if N is None else N
        return jnp.linspace(float(a), float(b), N, endpoint=False)

    def _matrices(
        self, i: int, trial: tuple[OrthogonalSpace, int], q: int = 0
    ) -> DiaMatrix | None:
        """Return sparse operator matrix for Fourier test/trial derivatives.

        Builds diagonal matrix with entries:
            (i k)^{j} * (-i k)^{i} * norm_squared
        where i, j are derivative orders for test/trial functions.

        Args:
            i: Derivative order for test function.
            trial: Tuple (u, j) with space u and trial derivative order j.
            q: polynomial degree of coefficient.

        Returns:
            DiaMatrix diagonal matrix or None if combination unsupported.
        """
        if q != 0:
            return None
        u, j = trial
        assert (
            isinstance(u, Fourier)
            and u.is_hermitian_half is self.is_hermitian_half
            and u.N == self.N
        ), (
            "Trial spaces must be Fourier spaces of the same kind and size as the "
            "test space (both full spectrum or both half) for Fourier matrices"
        )
        k = (1j * self.wavenumbers()) ** j * (-1j * u.wavenumbers()) ** i
        if (i + j) % 2 == 0:
            k = k.real
        diagonal = k * 2 * jnp.pi
        return diags([diagonal], offsets=(0,), shape=(self.N, u.N))


class RFourier(Fourier):
    r"""Real-to-complex Fourier basis: the non-negative half of the spectrum.

    A real periodic field has a Hermitian spectrum, ``c_{-k} = conj(c_k)``, so
    the negative wavenumbers carry no information. This space stores only
    ``k = 0, 1, ..., N/2`` -- ``N/2 + 1`` coefficients for ``N`` quadrature
    points -- and transforms with `rfft`/`irfft`. The coefficients are exactly
    the ones `Fourier` holds at those wavenumbers, so every operator matrix is
    `Fourier`'s restricted to them: the equations for ``-k`` are the conjugates
    of the ones for ``+k`` and are dropped as redundant, not approximated away.

    Halving the spectrum halves the linear algebra and the wall-normal
    transforms of a Fourier x polynomial solver, which is the point.

    Args:
        N: Even number of quadrature points. The number of coefficients is
            ``N // 2 + 1``, so `RFourier(N)` and `Fourier(N)` resolve the same
            physical field -- pass the same `N` when swapping one for the other.
        domain: Physical domain (defaults to [0, 2π]).
        system: Optional coordinate system.
        name: Space name (default "RFourier").
        fun_str: Symbol stem for basis functions (default "E").

    Two consequences of storing half a spectrum are worth knowing:

    The reconstruction is real-linear, not complex-linear: it adds the conjugate
    half back, so it is ``Re(sum_k w_k c_k E_k(x))`` with ``w_0 = w_{N/2} = 1``
    and ``w_k = 2`` in between, and *no* matrix ``V`` satisfies
    ``backward(c) == V @ c``. `vandermonde` therefore holds the basis functions
    used to assemble matrices and to take scalar products, and is not what
    `backward` inverts; `eval_reconstruction` carries the weights instead.

    The Nyquist coefficient ``k = N/2`` of a real field is real. On the mesh the
    mode is ``cos(N x / 2)``; an imaginary part would add ``sin(N x / 2)``, which
    vanishes at every mesh point. Its derivative is that sine, so it cannot be
    represented, and `derivative_coeffs` zeroes it, as `Fourier` does. The
    field is ``c cos(N x / 2)`` also between mesh points: in `evaluate`, in a
    padded `backward` and in `forward` from a finer mesh. `Fourier` instead
    reads its Nyquist coefficient as ``c exp(-i N x / 2)``, which is not real
    between mesh points, so the two spaces agree there only when it vanishes.

    The odd-looking ``N/2 + 1`` is what the multi-device transform has to split,
    and it is odd exactly when ``N`` is a power of two -- so the FFT-friendly
    sizes and the shardable ones would be almost disjoint. `n_extra` closes that
    gap: the axis stores ``N/2 + 1 + n_extra`` coefficients, the last `n_extra`
    of which are structurally zero, and it is the padded count that has to
    divide. It defaults to whatever the current device count needs, which is
    nothing at all on one device.
    """

    is_hermitian_half = True

    def __init__(
        self,
        N: int,
        domain: Domain | None = None,
        system: CoordSys | None = None,
        name: str = "RFourier",
        fun_str: str = "E",
        n_extra: int | None = None,
    ) -> None:
        assert N % 2 == 0, "RFourier must use an even number of quadrature points"
        domain = Domain(0, 2 * sp.pi) if domain is None else domain
        self.n_real = N // 2 + 1
        if n_extra is None:
            n_extra = -self.n_real % len(jax.devices())
        assert n_extra >= 0, "n_extra pads the axis, it cannot truncate it"
        OrthogonalSpace.__init__(
            self,
            self.n_real + n_extra,
            domain=domain,
            system=system,
            name=name,
            fun_str=fun_str,
        )
        # Set after the base constructor, which sizes the quadrature by the
        # number of coefficients -- the one place where the two differ here.
        self._num_quad_points = N

    @property
    def n_extra(self) -> int:
        """How many stored coefficients are padding rather than wavenumbers."""
        return self.N - self.n_real

    @cache_static
    def wavenumbers(
        self, N: int | None = None, eliminate_highest_freq: bool = False
    ) -> Array:
        """Return the non-negative wavenumbers 0, 1, ..., N/2, then the padding.

        Padding rows repeat the Nyquist wavenumber rather than taking 0. Any
        value is mathematically harmless -- their coefficients are zero, so
        every derivative of them is zero whatever the wavenumber says -- but the
        choice decides whether the operator *block* for a padding row is
        invertible. At 0 it is the k=0 block, which is singular for a pure
        Laplacian on a fully periodic space, and the padding rows would come
        back NaN from a solve that the real rows survive. At the Nyquist they
        are ordinary interior blocks and solve to zero.

        Args:
            N: Number of modes (None -> self.N).
            eliminate_highest_freq: Zero the Nyquist wavenumber, which is the
                last real one -- but only when the full spectrum is asked for,
                since a truncated one does not reach it.

        Returns:
            Integer array of length N.
        """
        N = self.N if N is None else N
        k = jnp.arange(N)
        if N == self.N:
            k = k.at[self.n_real :].set(self.n_real - 1)
            if eliminate_highest_freq:
                # The Nyquist row only. The padding keeps its wavenumber for the
                # same reason it was given a nonzero one at all: zeroing it here
                # would make an odd-derivative operator singular on those rows.
                k = k.at[self.n_real - 1].set(0)
        return k

    @cache_static
    def hermitian_weights(self) -> Array:
        """Return how many times each stored mode appears in the real field.

        Twice for every wavenumber whose conjugate partner was dropped, once for
        the two that are their own partners: k = 0 and the Nyquist. Zero for the
        padding, which makes those rows the zero function rather than a second
        copy of a wavenumber the space already carries -- so a padding
        coefficient could not perturb a reconstruction even if one were somehow
        nonzero.
        """
        w = jnp.full(self.N, 2.0).at[0].set(1.0).at[self.n_real - 1].set(1.0)
        return w.at[self.n_real :].set(0.0)

    def eval_reconstruction(self, X: float | Array) -> Array:
        """Return the weighted basis values whose real part rebuilds the field."""
        return self.eval_basis_functions(X) * self.hermitian_weights()

    def _to_stored(self, out: Array) -> Array:
        """Truncate an `rfft` result to the wavenumbers, then zero the padding.

        Truncating to `self.N` directly would be wrong whenever the input was
        dealiased: an `rfft` of a finer mesh returns more than `n_real`
        coefficients, and the surplus would land in the padding slots as real
        content instead of being discarded.
        """
        return jnp.pad(out[: self.n_real], (0, self.n_extra))

    @jit_method(static_argnums=2)
    def backward(self, c: Array, N: int | None = None) -> Array:
        """Inverse real FFT (possibly padded) to physical space.

        Args:
            c: Coefficients of the wavenumbers 0, 1, ..., len(c) - 1. A vector
                shorter than the space stops below its Nyquist mode.
            N: Number of physical points. If it exceeds the transform length of
                `c`, the high wavenumbers are zero-padded.

        Returns:
            Real samples on the quadrature mesh, norm="forward".
        """
        n: int = self.num_quad_points if N is None else N
        assert n // 2 + 1 >= self.n_real, (
            "Backward transform only supports padding, not truncation"
        )
        # The padding rows are not wavenumbers -- `irfft` would read them as
        # ones -- so they come off before the transform, not after it.
        c = c[: self.n_real]
        if n > self.num_quad_points and len(c) == self.n_real:
            # On the finer mesh the Nyquist mode becomes an interior mode, which
            # `irfft` counts twice (with its conjugate); c cos(N x / 2) needs half.
            # A shorter `c` has no Nyquist mode, and its last entry is interior.
            c = c.at[-1].multiply(0.5)
        return jnp.fft.irfft(c, n=n, norm="forward")

    def _scalar_product_ref(self, u: Array) -> Array:
        """Return <u, E_k> for k >= 0 via forward real FFT, without the measure.

        Args:
            u: Real physical samples, at least self.num_quad_points of them.

        Returns:
            Coefficients scaled by 2π / domain_factor, truncated to self.N.
        """
        assert not jnp.iscomplexobj(u), (
            "RFourier represents real fields; pass real samples (a complex array "
            "whose imaginary part is zero still has to be taken .real explicitly)"
        )
        out = jnp.fft.rfft(u, norm="forward") * 2 * jnp.pi / float(self.domain_factor)
        return self._to_stored(out)

    @jit_method
    def forward(self, u: Array) -> Array:
        """Forward real FFT (physical -> spectral), truncated to self.N modes.

        Args:
            u: Real physical samples, at least self.num_quad_points of them.
        """
        assert len(u) >= self.num_quad_points, (
            "Forward transform only supports truncation, not padding"
        )
        assert not jnp.iscomplexobj(u), (
            "RFourier represents real fields; pass real samples (a complex array "
            "whose imaginary part is zero still has to be taken .real explicitly)"
        )
        out = jnp.fft.rfft(u, norm="forward")
        if len(u) > self.num_quad_points:
            # c cos(N x / 2) on a finer mesh puts c / 2 at k = N/2 and the same at
            # its conjugate; the Nyquist coefficient here holds both halves. An
            # imaginary part is sin(N x / 2), which this mesh cannot represent.
            out = out.at[self.n_real - 1].set(2 * out[self.n_real - 1].real)
        return self._to_stored(out)

    def resized(self, N: int) -> Self:
        """Return the same basis with the N wavenumbers 0, ..., N - 1 and no
        padding, i.e., ``RFourier(2 * (N - 1), n_extra=0)``."""
        if N == self.N and self.n_extra == 0:
            return self
        assert N >= 2, "RFourier holds at least the wavenumbers 0 and 1"
        return type(self)(
            2 * (N - 1),
            domain=self.domain,
            system=self.system,
            name=self.name,
            fun_str=self.fun_str,
            n_extra=0,
        )

    def resize_coefficients(self, c: Array, N: int) -> Array:
        """Return the series `c` with N wavenumbers, padded with zeros or
        truncated.

        `c` holds the wavenumbers 0, ..., len(c) - 1, without padding rows, and
        the last one is its Nyquist mode ``c cos(K x)``. With N equal to
        ``self.N`` the result has the layout of this space, padding included.
        The field is kept: a Nyquist coefficient that becomes an interior mode
        is halved, and an interior mode that becomes the Nyquist mode keeps
        twice its real part.
        """
        n_real = self.n_real if N == self.N else N
        n = len(c)
        if n_real > n:
            c = jnp.pad(c.at[-1].multiply(0.5), (0, n_real - n))
        elif n_real < n:
            c = c[:n_real]
            c = c.at[-1].set(2 * c[-1].real)
        return jnp.pad(c, (0, N - n_real))

    def trimmed_dim(self, c: Array, tol: float) -> int:
        """Return the smallest length that `resize_coefficients` can cut `c` to
        while dropping only modes with |c_k| <= tol.

        The last mode kept above `tol` stays an interior mode, since as the
        Nyquist mode it would lose its sine part.
        """
        big = jnp.flatnonzero(jnp.abs(c) > tol)
        return min(len(c), int(big[-1]) + 2 if big.size else 2)

    def product_dim(self, M: int, N: int) -> int:
        """Return the number of wavenumbers that hold exactly the product of two
        series of M and N wavenumbers.

        The highest product mode comes from the two Nyquist modes alone, a
        cosine, which the Nyquist mode of the product holds exactly.
        """
        return M + N - 1
