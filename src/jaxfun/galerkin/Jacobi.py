from __future__ import annotations

from collections.abc import Callable
from functools import cache, partial
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import sympy as sp
from jax import Array
from scipy.special import roots_jacobi
from sympy import Expr, Number, Symbol

from jaxfun.coordinates import CoordSys
from jaxfun.la import DiaMatrix, Matrix, diags
from jaxfun.typing import RecombinedKind, TauBasis, TestSpaceKind, TriDiagMatrixFun
from jaxfun.utils.common import Domain, cache_static, jit_method, jit_vmap, n

from .orthogonal import OrthogonalSpace

if TYPE_CHECKING:
    from .composite import GalerkinRecombined, Integrated

alf, bet = sp.symbols("a,b", real=True)
delta = sp.KroneckerDelta


class Jacobi(OrthogonalSpace):
    """Jacobi polynomial space P_n^{(α,β)} for orders 0..N-1.

    Provides:
      * Series evaluation via recursion.
      * Single / all basis function evaluation
      * Quadrature nodes/weights (Gauss-Jacobi)
      * Norm / derivative normalization factors

    Args:
        N: Number of modes (max degree N-1).
        domain: Physical interval (default [-1, 1]).
        system: Coordinate system (optional).
        name: Space name.
        fun_str: Symbol stem for basis functions.
        alpha: Jacobi α parameter (>-1 for orthogonality).
        beta: Jacobi β parameter (>-1 for orthogonality).

    Attributes:
        alpha: Jacobi α.
        beta: Jacobi β.
    """

    def __init__(
        self,
        N: int,
        domain: Domain | None = None,
        system: CoordSys | None = None,
        name: str = "J",
        fun_str: str = "J",
        alpha: Number | float = 0,
        beta: Number | float = 0,
    ) -> None:
        domain = Domain(-1, 1) if domain is None else domain
        OrthogonalSpace.__init__(
            self, N, domain=domain, system=system, name=name, fun_str=fun_str
        )
        self.alpha: Number | float = alpha
        self.beta: Number | float = beta

    @property
    def parameters(self) -> dict[str, Any]:
        """Return the keyword arguments, besides N, domain and system, that
        rebuild this basis, e.g. at another N."""
        return {"alpha": self.alpha, "beta": self.beta}

    def pg_stencil(self, k: int) -> dict[int, Expr]:
        r"""Return the stencil of the Petrov-Galerkin test functions of order k.

        The test functions are

        .. math::
            \psi_j = \frac{(1-x^2)^k}{h^{(k)}_{j+k}} \partial^k Q_{j+k},
            \quad j = 0, 1, \ldots

        so that :math:`(\psi_j, \partial^k Q_l)_{\omega} = \delta_{j, l-k}`, and
        :math:`\psi_j` combines :math:`Q_j, Q_{j+2}, \ldots, Q_{j+2k}`.

        Args:
            k: Order, the number of derivatives.

        Returns:
            Dictionary shift -> coefficient, an expression in `n`.

        Raises:
            NotImplementedError: if alpha != beta.
        """
        if self.alpha != self.beta:
            raise NotImplementedError("Petrov-Galerkin needs alpha = beta")
        return _pg_stencil(type(self), tuple(self.parameters.items()), k)

    def get_testspace(
        self,
        kind: TestSpaceKind | str = TestSpaceKind.GALERKIN,
        name: str | None = None,
        fun_str: str | None = None,
        scaling: sp.Expr | None = None,
        tau_basis: TauBasis | None = None,
    ) -> OrthogonalSpace | GalerkinRecombined:
        """Return the test space of `kind` for this space as trial space.

        Galerkin is this space itself, or a copy carrying `name` or `fun_str`
        when given; it takes no `scaling`. The other kinds are all the same
        space, the 'GR' basis of `get_recombined`: the order-1 Petrov-Galerkin
        test functions, one per mode, which keep operators of up to first
        derivatives banded. Truncated to N modes the last two are
        :math:`Q_{N-2}` and :math:`Q_{N-1}`, so they span this space, and
        recombining them changes nothing. With no boundary conditions there are
        no tau polynomials, and the 'tau' test space is this span too, so
        `tau_basis` is not used. Jacobi spaces with alpha != beta have only the
        Galerkin test space.
        """
        from .composite import PGComposite

        kind = TestSpaceKind.coerce(kind)
        if kind == TestSpaceKind.GALERKIN or self.alpha != self.beta:
            return super().get_testspace(kind, name, fun_str, scaling)
        P = PGComposite(
            self.N,
            type(self),
            order=0,
            domain=self.domain,
            system=self.system,
            scaling=scaling,
            **self.parameters,
        )
        return P.recombine(self, name=name, fun_str=fun_str)

    def get_recombined(
        self,
        kind: RecombinedKind | str,
        name: str | None = None,
        fun_str: str | None = None,
    ) -> Integrated | GalerkinRecombined:
        r"""Return another basis of this space, recombined for sparse matrices.

        The returned space spans exactly this one, :math:`\{Q_0, \ldots,
        Q_{N-1}\}`, with no boundary conditions: only the basis differs. It is a
        trial space like this one, and its Galerkin test space is itself.

        - 'integrated' (`Integrated`): :math:`Q_0`, then antiderivatives of
          :math:`Q_0, \ldots, Q_{N-2}`. The stencil is lower triangular. The
          Galerkin matrices of forms with up to first derivatives on both the
          test and the trial functions are banded, as in weak forms with
          natural boundary conditions.
        - 'GR' (`GalerkinRecombined`): the order-1 Petrov-Galerkin functions
          :math:`(1-x^2) Q'_{j+1}`, scaled, for j < N-2, then :math:`Q_{N-2}`
          and :math:`Q_{N-1}`. The stencil is upper triangular. It is the
          space `get_testspace` returns for 'PG', 'GR' and 'tau', and keeps
          matrices with up to first derivatives on the trial functions banded.

        Args:
            kind: The basis, 'integrated' or 'GR'.
            name: Space name, by default "I" or "GR".
            fun_str: Symbol stem for basis functions.

        Raises:
            NotImplementedError: for 'GR' if alpha != beta.
        """
        from .composite import Integrated

        kind = RecombinedKind.coerce(kind)
        if kind == RecombinedKind.GALERKIN_RECOMBINED:
            if self.alpha != self.beta:
                raise NotImplementedError("The 'GR' basis needs alpha = beta")
            return cast(
                "GalerkinRecombined",
                self.get_testspace(TestSpaceKind.GR, name=name, fun_str=fun_str),
            )
        return Integrated(
            self.N,
            type(self),
            {},
            domain=self.domain,
            name=name if name is not None else "I",
            fun_str=fun_str if fun_str is not None else "phi",
            system=self.system,
            **self.parameters,
        )

    def _evaluate(self, X: float | Array, c: Array) -> Array:
        """Evaluate Jacobi series sum_k c_k P_k^{(α,β)}(X)

        Uses a regular forward recursion. Handles small len(c)
        explicitly for speed.

        Args:
            X: Points in reference domain [-1, 1].
            c: Coefficient array (length >= 1).

        Returns:
            Array of series values p(X) with shape like X.
        """
        N: int = c.shape[0]

        am = sp.lambdify(n, self.a(n + 1, n), modules="jax")(jnp.arange(N))
        ap = sp.lambdify(n, self.a(n, n + 1), modules="jax")(jnp.arange(N))
        if isinstance(ap, float | int):
            ap = jnp.full(N, ap)
        if isinstance(am, float | int):
            am = jnp.full(N, am)
        aa = jnp.zeros_like(am)
        if self.alpha != self.beta:
            aa = sp.lambdify(n, self.a(n, n), modules="jax")(jnp.arange(N))

        x0 = jnp.ones_like(X)

        if N == 1:
            return c[0] * x0

        x1 = (X - aa[0]) / am[0] * x0

        if N == 2:
            return c[0] * x0 + c[1] * x1

        def inner_loop(
            carry: tuple[Array, Array], i: int | Array
        ) -> tuple[tuple[Array, Array], Array]:
            x0, x1 = carry
            x2 = ((X - aa[i - 1]) * x1 - ap[i - 2] * x0) / am[i - 1]
            return (x1, x2), x2 * c[i]

        _, xs = jax.lax.scan(inner_loop, (x0, x1), jnp.arange(2, N))

        return jnp.sum(xs, axis=0) + c[0] + c[1] * x1

    @cache_static
    def quad_points_and_weights(self, N: int | None = None) -> tuple[Array, Array]:
        """Return Gauss-Jacobi quadrature nodes/weights.

        Args:
            N: Number of points (None -> self.num_quad_points).

        Returns:
            Tuple (x, w) of nodes and weights.
        """
        N = self.num_quad_points if N is None else N
        x, w = roots_jacobi(N, float(self.alpha), float(self.beta))
        return jnp.array(x), jnp.array(w)

    @jit_vmap(in_axes=(0, None), static_argnums=2)
    def eval_basis_function(self, X: float | Array, i: int) -> Array:
        """Evaluate single (possibly scaled) Jacobi polynomial

        .. math::
            Q_i(X) = g_i^{(α,β)} * P_i^{(α,β)}(X)

        The scale defaults to 1 for regular Jacobi polynomials
        but can be overridden by defining gn(i) for the space.

        Args:
            X: Points in [-1, 1].
            i: Basis index.

        Returns:
            Array of Q_i(X) = g_i^{(α,β)} * P_i^{(α,β)}(X).
        """
        X = jnp.asarray(X)
        x0 = X * 0 + 1
        if i == 0:
            return x0

        am = sp.lambdify(n, self.a(n + 1, n), modules="jax")(jnp.arange(i))
        ap = sp.lambdify(n, self.a(n, n + 1), modules="jax")(jnp.arange(i))
        if isinstance(ap, float | int):
            ap = jnp.full(i, ap)
        if isinstance(am, float | int):
            am = jnp.full(i, am)
        aa = jnp.zeros_like(am)
        if self.alpha != self.beta:
            aa = sp.lambdify(n, self.a(n, n), modules="jax")(jnp.arange(i))

        x1 = (X - aa[0]) / am[0] * x0

        def body_fun(n: int, val: tuple[Array, Array]) -> tuple[Array, Array]:
            x0, x1 = val
            x2 = ((X - aa[n - 1]) * x1 - ap[n - 2] * x0) / am[n - 1]
            return x1, x2

        return jax.lax.fori_loop(2, i + 1, body_fun, (x0, x1))[-1]

    @jit_vmap(in_axes=0)
    def eval_basis_functions(self, X: float | Array) -> Array:
        """Evaluate all (possibly scaled) Jacobi polynomials P_0..P_{N-1} at X.

        Args:
            X: Points in [-1, 1].

        Returns:
            Array (N,) per X containing stacked basis values.
        """
        X = jnp.asarray(X)
        x0 = X * 0 + 1

        am = sp.lambdify(n, self.a(n + 1, n), modules="jax")(jnp.arange(self.N))
        ap = sp.lambdify(n, self.a(n, n + 1), modules="jax")(jnp.arange(self.N))
        if isinstance(ap, float | int):
            ap = jnp.full(self.N, ap)
        if isinstance(am, float | int):
            am = jnp.full(self.N, am)
        aa = jnp.zeros_like(am)
        if self.alpha != self.beta:
            aa = sp.lambdify(n, self.a(n, n), modules="jax")(jnp.arange(self.N))

        x1 = (X - aa[0]) / am[0] * x0

        def inner_loop(
            carry: tuple[Array, Array], n: int | Array
        ) -> tuple[tuple[Array, Array], Array]:
            x0, x1 = carry
            x2 = ((X - aa[n - 1]) * x1 - ap[n - 2] * x0) / am[n - 1]
            return (x1, x2), x1

        _, xs = jax.lax.scan(
            inner_loop,
            (x0, x1),
            jnp.arange(2, self.N + 1),
        )
        return jnp.concatenate((jnp.expand_dims(x0, axis=0), xs))

    @jit_method(static_argnums=2)
    def derivative_coeffs(self, c: Array, k: int = 0) -> Array:
        """
        Args:
            c: Coefficients of Jacobi series.
            k: Order of derivative to compute.

        Returns:
            Array (N,) of coefficients for the k'th derivative of the series.
        """
        if k == 0:
            return c

        if k > 1:
            return self.derivative_coeffs(self.derivative_coeffs(c, k - 1), 1)

        N: int = c.shape[0] - 1
        if N == 0:
            # The derivative of a constant
            return jnp.zeros_like(c)

        bm = sp.lambdify(n, self.b(n + 1, n), modules="jax")(jnp.arange(N))
        bp = sp.lambdify(n, self.b(n + 1, n + 2), modules="jax")(jnp.arange(N))
        if isinstance(bp, float | int):
            bp = jnp.full(N, bp)
        if isinstance(bm, float | int):
            bm = jnp.full(N, bm)
        bb = jnp.zeros_like(bm)
        if self.alpha != self.beta:
            bb = sp.lambdify(n, self.b(n + 1, n + 1), modules="jax")(jnp.arange(N))

        x0: Array = jnp.zeros((), dtype=c.dtype)
        x1: Array = c[-1] / bm[-1]
        if N == 1:
            return jnp.array([x1, x0])

        def inner_loop(
            carry: tuple[Array, Array], n: int | Array
        ) -> tuple[tuple[Array, Array], Array]:
            x0, x1 = carry
            x2 = (c[n + 1] - bb[n] * x1 - bp[n] * x0) / bm[n]
            return (x1, x2), x2

        _, xs = jax.lax.scan(inner_loop, (x0, x1), jnp.arange(N - 2, -1, -1))
        return jnp.concatenate((xs[::-1], jnp.array([x1, x0])))

    def norm_squared(self) -> Array:
        """Return L2 norms squared h_n^{(0)} for n=0..N-1."""
        h = sp.lambdify(n, self.h(n, 0), modules="jax")(jnp.arange(self.N))
        return jnp.broadcast_to(h, (self.N,))  # h may not depend on n

    @property
    def reference_domain(self) -> Domain:
        return Domain(-1, 1)

    def bnd_values(
        self, k: int = 0
    ) -> tuple[
        Callable[[int | sp.Symbol], Expr],
        Callable[[int | sp.Symbol], Expr],
    ]:
        """Return callables evaluating k-th derivative boundary traces.

        Returned tuple (left_fun, right_fun) where each maps index i to
        ∂^k P_i^{(α,β)} evaluated at x=-1 (left) or x=1 (right) including
        normalizing factors g_n and derivative scaling gam(i).

        Args:
            k: Derivative order (0 => function values).

        Returns:
            (left, right) callable pair.
        """
        alpha, beta = self.alpha, self.beta

        def gam(i: int | sp.Symbol) -> Expr | int:
            if k > 0:
                return self.psi(i, k)
            return 1

        def left_fn(i: int | sp.Symbol) -> Expr:
            return self.gn(i) * (-1) ** (k + i) * gam(i) * sp.binomial(i + beta, i - k)

        def right_fn(i: int | sp.Symbol) -> Expr:
            return self.gn(i) * gam(i) * sp.binomial(i + alpha, i - k)

        return left_fn, right_fn

    def psi(self, n: Symbol | int, k: int) -> Expr:
        r"""Return derivative normalization ψ^{(k,α,β)}_n.

        Relates k-th derivative to shifted-parameter Jacobi poly:

            ∂^k P_n^{(α,β)} = ψ^{(k,α,β)}_n P_{n-k}^{(α+k,β+k)},  n ≥ k.

        Args:
            n: Polynomial degree.
            k: Derivative order (0 ≤ k ≤ n).

        Returns:
            SymPy expression ψ^{(k,α,β)}_n.
        """
        return sp.rf(n + self.alpha + self.beta + 1, k) * sp.Rational(1, 2**k)

    @staticmethod
    def h0(alpha: Expr | float, beta: Expr | float, n: int) -> Expr:
        r"""Return h_n (norm squared) for P_n^{(α,β)} under weight ω^{(α,β)}.

        h_n = (P_n^{(α,β)}, P_n^{(α,β)})_{ω^{(α,β)}}.

        Args:
            alpha: Jacobi α parameter.
            beta: Jacobi β parameter.
            n: Degree.

        Returns:
            SymPy expression h_n.
        """
        f = (
            sp.rf(n + 1, alf)
            / sp.rf(n + bet + 1, alf)
            * 2 ** (alf + bet + 1)
            / (2 * n + alf + bet + 1)
        )
        return sp.simplify(f.subs([(alf, alpha), (bet, beta)]))

    def h(self, n: Symbol | int, k: int) -> Expr:
        r"""Return h_n^{(k)} norm for k-th derivative of normalized polynomials.

        Using Q_n = g_n P_n^{(α,β)}:
            h_n^{(k)} = (∂^k Q_n, ∂^k Q_n)_{ω^{(α+k,β+k)}}.

        Args:
            n: Degree.
            k: Derivative order.

        Returns:
            SymPy expression h_n^{(k,α,β)}.
        """
        f = self.h0(self.alpha + k, self.beta + k, n - k) * (self.psi(n, k)) ** 2
        return sp.simplify(self.gn(n) ** 2 * f)

    def gn(self, n: Symbol | int) -> Expr:
        """Return scaling g_n used for normalized Jacobi polynomials.

        The scaling is used for polynomials defined as

        .. math::
            Q_n^{(α,β)}(X) = g_n^{(α,β)} P_n^{(α,β)}(X)

        where P^{(α,β)}_n is the standard Jacobi polynomial.

        Args:
            n: Polynomial index symbol.
        """
        return sp.S.One

    def _a(self, i: Symbol | int, j: Symbol | int) -> Expr | float:
        """Symbolic matrix A for non-normalized Jacobi polynomials"""
        a, b = self.alpha, self.beta
        return (
            2
            * (j + a)
            * (j + b)
            / ((2 * j + a + b + 1) * (2 * j + a + b))
            * delta(i + 1, j)
            - (a**2 - b**2) / ((2 * j + a + b + 2) * (2 * j + a + b)) * delta(i, j)
            + 2
            * (j + 1)
            * (j + a + b + 1)
            / ((2 * j + a + b + 2) * (2 * j + a + b + 1))
            * delta(i - 1, j)
        )

    def _b(self, i: Symbol | int, j: Symbol | int) -> Expr | float:
        """Symbolic matrix B for non-normalized Jacobi polynomials"""
        a, b = self.alpha, self.beta
        delta = lambda m, n: int(m == n)

        f = (2 * (i + a + b) / ((2 * i + a + b) * (2 * i + a + b - 1))) * delta(
            i, j + 1
        ) - (
            (2 * (i + a + 1) * (i + b + 1))
            / ((2 * i + a + b + 3) * (2 * i + a + b + 2) * (i + a + b + 1))
        ) * delta(i, j - 1)
        if a != b:
            f += (
                (2 * (a**2 - b**2)) / ((a + b) * (2 * i + a + b + 2) * (2 * i + a + b))
            ) * delta(i, j)
        return f

    def b(self, i: Symbol | int, j: Symbol | int) -> Expr | float:
        r"""Symbolic recursion matrix :math:`B` for normalized Jacobi polynomials

        The recursion is

        .. math::

            \boldsymbol{Q} = {B}^T \partial \boldsymbol{Q}

        where :math:`\partial` represents the derivative and

        .. math::

            Q_n(x) = g_n^{(\alpha,\beta)} P^{(\alpha,\beta)}_n(x) \\
            \boldsymbol{Q} = (Q_0, Q_1, \ldots, Q_{N})^T

        Parameters
        ----------
        i, j : int
            Indices for row and column

        """
        f = self._b(i, j)
        factor = self.gn(j) / self.gn(i)
        if isinstance(i, sp.Basic) or isinstance(j, sp.Basic):
            return sp.simplify(factor * f)
        return factor * f

    def a(self, i: Symbol | int, j: Symbol | int) -> Expr | float:
        r"""Symbolic recursion matrix :math:`A` for normalized Jacobi polynomials

        The recursion is

        .. math::

            x \boldsymbol{Q} = {A}^T \boldsymbol{Q}

        where

        .. math::

            Q_n(x) = g_n^{(\alpha,\beta)} P^{(\alpha,\beta)}_n(x) \\
            \boldsymbol{Q} = (Q_0, Q_1, \ldots, Q_{N})^T

        Parameters
        ----------
        i, j : int
            Indices for row and column
        """

        f = self._a(i, j)
        factor = self.gn(j) / self.gn(i)
        if isinstance(i, sp.Basic) or isinstance(j, sp.Basic):
            return sp.simplify(factor * f)
        return factor * f

    def a_(self, i: Symbol | int, j: Symbol | int, k: int = 0) -> Expr | float:
        r"""Symbolic recursion matrix for k-th derivative of normalized Jacobi
        polynomials.

        Scaled according to Eq. (2.18) and (2.28) of
        https://www.duo.uio.no/bitstream/handle/10852/99687/1/PGpaper.pdf.

        The recursion is

        .. math::

            x  ∂^k \boldsymbol{Q} = \underline{A}^T  ∂^k \boldsymbol{Q}

        where

        .. math::

            Q_n(x) = g_n^{(\alpha,\beta)} P^{(\alpha,\beta)}_n(x) \\
            \boldsymbol{Q} = (Q_0, Q_1, \ldots, Q_{N})^T

        The derivative is related to shifted-parameter Jacobi by
        ∂^k P_n^{(α,β)} = ψ^{(k,α,β)}_n P_{n-k}^{(α+k,β+k)}.

        Args:
            i, j: Row and column indices.
            k: Derivative order.
        """

        J = Jacobi(
            0,  # insignificant
            domain=self.domain,
            system=self.system,
            alpha=cast(Number, self.alpha + k),
            beta=cast(Number, self.beta + k),
        )

        return (
            J._a(i, j)
            * self.psi(j + k, k)
            / self.psi(i + k, k)
            * self.gn(j + k)
            / self.gn(i + k)
        )

    def A(self, N: int | None = None) -> DiaMatrix:
        """Return recursion matrix A for normalized Jacobi polynomials.

        The recursion is x Q = A^T Q where Q_n = g_n P_n^{(α,β)}.

        Args:
            N: Number of modes.
        Returns:
            DiaMatrix for A.
        """
        return self._get_tridiagonal(self.a, N=N)

    def B(self, N: int | None = None) -> DiaMatrix:
        """Return recursion matrix B for normalized Jacobi polynomials.

        The recursion is Q = B^T ∂Q where Q_n = g_n P_n^{(α,β)}.

        Args:
            N: Number of modes.

        Returns:
            DiaMatrix for B.
        """
        return self._get_tridiagonal(self.b, N=N)

    def A_(self, N: int | None = None, k: int = 0) -> DiaMatrix:
        """Return recursion matrix A_ for k-th derivative of normalized Jacobi polynomials.

        The recursion is x ∂^k Q = A^T ∂^k Q where Q_n = g_n P_n^{(α,β)}.

        Args:
            N: Number of modes.
            k: Derivative order.

        Returns:
            DiaMatrix for A_.
        """  # noqa: E501
        return self._get_tridiagonal(partial(self.a_, k=k), N=N)

    def _get_tridiagonal(
        self, mat: TriDiagMatrixFun, N: int | None = None
    ) -> DiaMatrix:
        N = self.num_quad_points if N is None else N
        sub, main, sup = _tridiagonal_functions(self, mat)
        # The diagonals depend only on N and the parameters, so they are
        # constants also when called under jax.jit
        with jax.ensure_compile_time_eval():
            d: list[Array | complex] = [
                sub(jnp.arange(1, N)),
                main(jnp.arange(0, N)),
                sup(jnp.arange(0, N - 1)),
            ]
            if bool(jnp.all(jnp.atleast_1d(d[1]) == 0)):
                d = [d[0], d[2]]
            diagonals: list[Array] = [jnp.atleast_1d(di) for di in d]
            return diags(
                diagonals,
                offsets=(-1, 0, 1) if len(d) == 3 else (-1, 1),
                shape=(N, N),
            )

    def _matrices(
        self, i: int, trial: tuple[OrthogonalSpace, int], q: int = 0
    ) -> Matrix | DiaMatrix | None:
        """Return square sparse mass matrix for (i,j)=(0,0) else None.

        Args:
            i: Derivative order for test function.
            trial: (space, derivative order) for trial function.
            q: polynomial degree of coefficient. Reference domain.

        Returns:
            DiaMatrix diagonal mass matrix or None if derivative combo unsupported.
        """
        u, j = trial
        assert isinstance(u, Jacobi), "Trial space must be Jacobi for Jacobi matrices"
        A = None
        if q != 0:
            if self.N != trial[0].N:
                # x**q couples modes across the two ranges, and a recursion
                # matrix truncated to either range drops that coupling, so
                # fall back to quadrature for rectangular matrices.
                return None
            # Size by N rather than num_quad_points: a space may hold more
            # quadrature points than modes (a boundary space does), and A
            # has to match the shape of the matrices it multiplies below.
            # The power needs q modes to spare, since x**q links two modes
            # below N also through modes above it.
            A = self.A(self.N + q).power(q).crop(self.N, self.N)
        if i == 0 and j == 0:
            M = diags([self.norm_squared()], offsets=(0,), shape=(self.N, u.N))
            return M if A is None else A.T @ M
        return None


# Sub-, main and superdiagonal of a recurrence matrix as functions of n, keyed by
# what they depend on: the family and its parameters, and the recurrence with
# its keyword arguments (the derivative order of `a_`). Not on N, nor on any
# other state of the space.
_tridiagonals: dict[tuple[Any, ...], tuple[Callable[[Array], Array], ...]] = {}


def _tridiagonal_functions(
    space: Jacobi, mat: TriDiagMatrixFun
) -> tuple[Callable[[Array], Array], ...]:
    """Return the three diagonals of `mat` lambdified in n, built once per process."""
    func, keywords = (mat.func, mat.keywords) if isinstance(mat, partial) else (mat, {})
    key = (
        type(space),
        tuple(space.parameters.items()),
        getattr(func, "__func__", func),  # the function behind a bound method
        tuple(sorted(keywords.items())),
    )
    if key not in _tridiagonals:
        # The normalization g_n brings in ratios of gamma functions or rising
        # factorials, which gammasimp reduces to rational functions of n much
        # faster than simplify does.
        _tridiagonals[key] = tuple(
            sp.lambdify(n, sp.gammasimp(sp.sympify(mat(n, n + o))), modules=["jax"])
            for o in (-1, 0, 1)
        )
    return _tridiagonals[key]


@cache
def _pg_stencil(
    family: type[Jacobi], parameters: tuple[tuple[str, Any], ...], k: int
) -> dict[int, Expr]:
    """Return `family(**parameters).pg_stencil(k)`, computed once per process."""
    Q = family(0, **dict(parameters))
    j = Symbol("j", integer=True, nonnegative=True)  # settles Piecewise for j < 0
    # Write d^k Q_{j+k} = g_{j+k} psi^{(k)}_{j+k} P^{(a+k,a+k)}_j and expand
    # (1-x^2)^k P^{(a+k,a+k)}_j in P^{(a,a)}_{j+2m}, one factor at a time, with
    #   (1-x^2) P^{(c+1,c+1)}_p = 2(p+c+1) / (2p+2c+3) P^{(c,c)}_p
    #                             - 4(p+1)(p+2) / ((2p+2c+3)(2p+2c+4)) P^{(c,c)}_{p+2}
    # for c = a+k-1, ..., a. It has no singularity, unlike the Gegenbauer form,
    # which degenerates for Chebyshev (a = -1/2). Then P^{(a,a)}_p = Q_p / g_p.
    e: dict[int, Expr] = {0: sp.S.One}
    for c in (Q.alpha + i for i in reversed(range(k))):
        f: dict[int, Expr] = {}
        for m, v in e.items():
            p = j + 2 * m
            f[m] = f.get(m, 0) + v * 2 * (p + c + 1) / (2 * p + 2 * c + 3)
            f[m + 1] = f.get(m + 1, 0) - v * 4 * (p + 1) * (p + 2) / (
                (2 * p + 2 * c + 3) * (2 * p + 2 * c + 4)
            )
        e = f
    s = Q.gn(j + k) * Q.psi(j + k, k) / Q.h(j + k, k)
    return {
        2 * m: sp.factor(sp.gammasimp(s * v / Q.gn(j + 2 * m))).subs(j, n)
        for m, v in e.items()
    }
