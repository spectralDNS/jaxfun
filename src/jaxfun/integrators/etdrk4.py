"""Exponential time differencing Runge-Kutta integrators."""

import math

import jax.numpy as jnp
import numpy as np
import sympy as sp
from flax import nnx

from jaxfun.la import DiagonalMatrix, Matrix
from jaxfun.typing import Array, ScalarPadding

from .base import BaseIntegrator

type _Phis = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
type ETDCoefficients = tuple[DiagonalMatrix, ...] | tuple[Matrix, ...]


def _phi(z: Array, k: int) -> Array:
    """Return ``phi_k(z)``, elementwise, for k = 1, 2 or 3.

    ``phi_k(z) = (exp(z) - sum_{j<k} z^j / j!) / z^k = sum_j z^j / (j + k)!``.
    The numerator of the closed form cancels to order ``z^k``, which costs about
    ``eps / |z|^k`` in accuracy, so the series is used until ``|z| = 1``, where
    18 terms give double precision.
    """
    small = jnp.abs(z) < 1
    series = jnp.zeros_like(z)
    for j in reversed(range(18)):
        series = series * z + 1 / math.factorial(j + k)
    w = jnp.where(small, 1, z)
    closed = jnp.expm1(w)
    for j in range(1, k):
        closed = closed - w**j / math.factorial(j)
    return jnp.where(small, series, closed / w**k)


def _phi1(z: Array) -> Array:
    """Return ``phi_1(z) = (exp(z) - 1) / z``."""
    return _phi(z, 1)


def _phi2(z: Array) -> Array:
    """Return ``phi_2(z) = (exp(z) - 1 - z) / z^2``."""
    return _phi(z, 2)


def _phi3(z: Array) -> Array:
    """Return ``phi_3(z) = (exp(z) - 1 - z - z^2 / 2) / z^3``."""
    return _phi(z, 3)


def _etdrk4_nonlinear_weights[T: (Array, np.ndarray)](
    phi1: T, phi2: T, phi3: T
) -> tuple[T, T, T]:
    """Return ETDRK4 nonlinear combination weights.

    Coeffs for N(u_n), N(a_n), N(b_n), N(c_n) in Kassam & Trefethen.
    """
    f1 = phi1 - 3 * phi2 + 4 * phi3
    f2 = phi2 - 2 * phi3
    f3 = 4 * phi3 - phi2
    return f1, f2, f3


def _phi_matrices(z: np.ndarray) -> tuple[_Phis, _Phis]:
    """Return ``(exp, phi_1, phi_2, phi_3)`` of the matrices ``z / 2`` and ``z``.

    By scaling and doubling: the Taylor series of ``z / 2^s``, of norm at most
    1/2, followed by s steps of

    ``phi_k(2 z) = 2^-k (exp(z) phi_k(z) + sum_{j=1..k} phi_j(z) / (k - j)!)``.

    Nothing is divided by ``z``, which is singular whenever the linear operator
    has a null space, such as the mean mode of a diffusion operator with Neumann
    conditions. There ``phi_k`` is ``1 / k!``, not 0 as a pseudo-inverse gives.
    """
    I = np.eye(z.shape[0], dtype=z.dtype)
    norm = np.linalg.norm(z, 1)
    s = max(1, math.ceil(math.log2(2 * norm))) if norm > 0 else 1
    a = z / 2.0**s
    p3 = I / math.factorial(16)
    for j in reversed(range(3, 16)):
        p3 = a @ p3 + I / math.factorial(j)
    p2 = a @ p3 + I / 2
    p1 = a @ p2 + I
    phis: _Phis = (a @ p1 + I, p1, p2, p3)
    half = phis
    for _ in range(s):
        half = e, p1, p2, p3 = phis
        phis = (
            e @ e,
            (e @ p1 + p1) / 2,
            (e @ p2 + p1 + p2) / 4,
            (e @ p3 + p1 / 2 + p2 + p3) / 8,
        )
    return half, phis


# Note: The ETDRK4 integrator is only valid for a constant forcing term. The
# phi-propagators fold the forcing into the matrix exponential at setup,
# which is only valid for a forcing that does not move. Carrying a moving
# one properly needs phi-weights against divided differences of it at the
# stage times; evaluating it once per step and reusing the constant-forcing
# weights would silently drop the forcing to first order.


class ETDRK4(BaseIntegrator):
    """Fourth-order exponential time differencing for semilinear systems."""

    supports_transient_forcing = False

    def __init__(
        self,
        equation: sp.Expr,
        *,
        initial: sp.Expr | Array,
        time: tuple[float, float] | None = None,
        **params,
    ):
        """Construct an ETDRK4 integrator for a semilinear weak form."""
        super().__init__(equation, initial=initial, time=time, **params)
        zero = jnp.zeros(self.trialspace.num_dofs)
        forcing_rhs = (
            self.apply_mass_inverse(jnp.asarray(self.linear_forcing))
            if self.linear_forcing is not None
            else zero
        )
        self._forcing_rhs = nnx.data(forcing_rhs)

    def _setup_impl(self, dt: float) -> None:
        """Precompute ETD propagators and nonlinear stage coefficients."""
        mass_diag = self.mass_operator.diagonal_or_none()
        linear_diag = self.linear_operator.diagonal_or_none()
        if mass_diag is not None and linear_diag is not None:
            self.is_diag = nnx.static(True)
            coeffs = self._setup_diagonal_etd(dt, linear_diag / mass_diag)
        else:
            self.is_diag = nnx.static(False)
            coeffs = self._setup_dense_etd(dt, mass_diag)

        E, E2, Q, f1, f2, f3 = coeffs
        self.E = nnx.data(E)
        self.E2 = nnx.data(E2)
        self.Q = nnx.data(Q)
        self.f1 = nnx.data(f1)
        self.f2 = nnx.data(f2)
        self.f3 = nnx.data(f3)

    @staticmethod
    def _setup_diagonal_etd(dt: float, Ldiag: Array) -> tuple[DiagonalMatrix, ...]:
        """Return ETD coefficients for the diagonal operator path."""
        z = dt * Ldiag
        E = jnp.exp(z)
        E2 = jnp.exp(z / 2)
        # Stage coefficient:
        #   L^{-1}(exp(hL/2)-I) = (h/2) * phi1(hL/2)
        # and step uses h*Q, hence Q = 0.5 * phi1(hL/2).
        Q = 0.5 * _phi1(z / 2)
        phi1 = _phi1(z)
        phi2 = _phi2(z)
        phi3 = _phi3(z)
        f1, f2, f3 = _etdrk4_nonlinear_weights(phi1, phi2, phi3)
        return tuple(DiagonalMatrix(c.reshape((-1,))) for c in (E, E2, Q, f1, f2, f3))

    def _setup_dense_etd(
        self, dt: float, mass_diag: Array | None
    ) -> tuple[Matrix, ...]:
        """Return ETD coefficients for the dense matrix-function path."""
        # On the host in double precision, whatever the precision of the
        # coefficients: the doubling amplifies round-off, and it is done once.
        A = np.asarray(self.linear_operator.todense())
        A = A.astype(np.result_type(A.dtype, np.float64))
        if mass_diag is not None:
            Lmat = A / np.asarray(mass_diag).reshape((-1,))[:, None]
        else:
            Lmat = np.linalg.solve(np.asarray(self.mass_operator.todense()), A)

        (E2, phi1_half, _, _), (E, phi1, phi2, phi3) = _phi_matrices(dt * Lmat)
        Q = 0.5 * phi1_half
        f1, f2, f3 = _etdrk4_nonlinear_weights(phi1, phi2, phi3)
        dtype = jnp.result_type(complex if np.iscomplexobj(E) else float)
        return tuple(Matrix(jnp.asarray(c, dtype)) for c in (E, E2, Q, f1, f2, f3))

    def _N(self, u_hat: Array, N: ScalarPadding = None) -> Array:
        """Return the nonlinear-plus-forcing contribution used in ETDRK4 stages."""
        nval = (
            self.nonlinear_rhs(u_hat, N)
            if self.has_nonlinear
            else jnp.zeros_like(u_hat)
        )
        return nval + self._forcing_rhs

    def _step_impl(
        self,
        u_hat: Array,
        dt: float,
        N: ScalarPadding = None,
        t: Array | float = 0.0,
        /,
    ) -> Array:
        """Advance one ETDRK4 step in coefficient space.

        `t` is accepted for the common step signature and unused: the
        exponential propagators fold a *constant* forcing into themselves at
        setup, so transient boundary data is rejected at construction.
        """
        dtQ = dt * self.Q
        n1 = self._N(u_hat, N)
        a = self.E2 @ u_hat + dtQ @ n1
        n2 = self._N(a, N)
        b = self.E2 @ u_hat + dtQ @ n2
        n3 = self._N(b, N)
        c = self.E2 @ a + dtQ @ (2 * n3 - n1)
        n4 = self._N(c, N)

        return self.E @ u_hat + dt * (
            (self.f1 @ n1) + 2 * (self.f2 @ (n2 + n3)) + (self.f3 @ n4)
        )
