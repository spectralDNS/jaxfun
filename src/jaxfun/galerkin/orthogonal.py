"""Base class for 1D orthogonal (or orthogonal-like) polynomial spaces.

Provides a unified API for:
- Basis / series evaluation (and derivatives via automatic jacobians)
- Quadrature based scalar products and forward/backward transforms
- Optional stencil interface (overridden in Composite subclasses)
- Mapping between true domain [a, b] and reference domain (usually [-1, 1])

Subclasses must implement:
    quad_points_and_weights
    eval_basis_function
    eval_basis_functions
    derivative_coeffs
    norm_squared
    reference_domain
"""

from __future__ import annotations

import copy
import operator
from abc import abstractmethod
from typing import TYPE_CHECKING, Any, Self, cast, overload

import jax
import jax.numpy as jnp
import sympy as sp

from jaxfun.basespace import BaseSpace
from jaxfun.coordinates import CoordSys
from jaxfun.la import BaseMatrix, DiaMatrix, Matrix, diags
from jaxfun.typing import Array, MeshKind, RankTag, TauBasis, TestSpaceKind
from jaxfun.utils.common import (
    Domain,
    cache_static,
    jacn,
    jit_method,
    jit_vmap,
    lambdify,
    ulp,
)

if TYPE_CHECKING:
    from jaxfun.galerkin.cartesianproductspace import CartesianProductSpace
    from jaxfun.galerkin.composite import BoundaryConditions


class OrthogonalSpace(BaseSpace):
    """Abstract 1D orthogonal function space (polynomials / Fourier etc.).

    Args:
        N: Number of (orthogonal) basis functions.
        domain: Physical domain (tuple (a, b)); if None reference used.
        system: Coordinate system (metric / symbols). Required for forms.
        name: Space name identifier.
        fun_str: Symbol stem for basis functions (for SymPy printing).

    Attributes:
        N: Number of modes.
        domain: Physical Domain (None -> reference).
        num_quad_points: Default quadrature resolution (== N).
        bcs: dictionary describing boundary conditions.
        S: Stencil matrix (identity here; overridden in Composite).
        P: DiaMatrix representing S @ S.T.
        stencil: Dict describing diagonal shifts (0:1 for identity).
        orthogonal: Self alias (Composite replaces with underlying).
        leaf: If not None the CartesianProductSpace this space
            belongs to.
        global_index: Global index into CartesianProductSpace.
    """

    is_orthogonal = True
    is_homogeneous = True
    has_fast_transform = False
    is_hermitian_half = False

    def __init__(
        self,
        N: int,
        *,
        domain: Domain | None = None,
        system: CoordSys | None = None,
        name: str = "O",
        fun_str: str = "psi",
        **kw,
    ) -> None:
        N = operator.index(N)  # must be static Python int
        self.N: int = N
        self._num_quad_points: int = N
        if domain is None:
            domain = self.reference_domain
        self._domain: Domain = Domain(*domain)
        self.bcs: BoundaryConditions | None = None
        self.orthogonal: Self = self
        self.stencil = {0: 1}
        self.S: DiaMatrix = diags([jnp.ones(N)], offsets=(0,), shape=(N, N))
        self.leaf: CartesianProductSpace | None = None
        self.global_index: int = 0
        super().__init__(system, name, fun_str)

    @property
    def P(self) -> DiaMatrix:
        """Return S S^T, which for an orthogonal space is S itself."""
        return self.S

    @abstractmethod
    def norm_squared(self) -> Array:
        """Return norms squared"""
        pass

    @abstractmethod
    def quad_points_and_weights(self, N: int | None = None) -> tuple[Array, Array]:
        """Return (points, weights) for orthogonality measure (abstract)."""
        pass

    def integration_points_and_weights(
        self, N: int | None = None
    ) -> tuple[Array, Array]:
        """Return (points, weights) for the unweighted integral.

        The points are those of `quad_points_and_weights`, but its weights carry
        the weight function of the family and these do not: with X_k the N
        points in the reference domain, int f(X) dX ~ sum_k q_k f(X_k), the
        integral of the function that interpolates f on the points.

        Args:
            N: Number of quadrature points (None -> self.num_quad_points).

        Returns:
            Tuple (x, q) of nodes and weights.
        """
        raise NotImplementedError(
            f"No unweighted quadrature implemented for {type(self).__name__}"
        )

    @property
    def num_quad_points(self) -> int:
        """Return default number of quadrature points."""
        return self._num_quad_points

    @property
    def _cache_key(self) -> tuple[int, ...]:
        """Return the state that `cache_static` results depend on."""
        return (self.N, self.num_quad_points)

    @jit_vmap(in_axes=(0, None))
    def evaluate(self, x: float | Array, c: Array) -> Array:
        """Evaluate series sum_k c_k psi_k(x).

        Args:
            x: Evaluation point(s) in true coordinates.
            c: Coefficient vector ( <= self.N).

        Returns:
            Array of shape like x containing series evaluation.
        """
        assert len(c) <= self.N, f"Coefficient length {len(c)} exceeds N={self.N}"
        X = self.map_reference_domain(x)
        return self._evaluate(X, c)

    def _evaluate(self, X: float | Array, c: Array) -> Array:
        """Evaluate series sum_k c_k psi_k(X).

        Args:
            X: Evaluation point(s) in reference coordinates.
            c: Coefficient vector ( <= self.N).

        Returns:
            Array of shape like X containing series evaluation.
        """
        assert len(c) <= self.N, f"Coefficient length {len(c)} exceeds N={self.N}"
        z = self.eval_reconstruction(X)[..., : len(c)] @ c
        return z.real if self.is_hermitian_half else z

    def eval_reconstruction(self, X: float | Array) -> Array:
        """Return the values a coefficient vector is contracted against at X.

        Equal to `eval_basis_functions` for every space whose expansion is
        complex-linear in its coefficients, which is all of them except one
        storing half a Hermitian spectrum (`is_hermitian_half`). There the
        conjugate half is folded in as a per-mode weight and the contraction's
        real part is the field -- see `RFourier`. Slicing the result to a
        truncated coefficient vector stays correct, so callers may do that.

        Args:
            X: Evaluation point(s) in reference coordinates.

        Returns:
            Array of shape (..., N) to contract with the coefficients.
        """
        return self.eval_basis_functions(X)

    @cache_static
    def vandermonde(self, N: int | None) -> Array:
        r"""Return pseudo-Vandermonde matrix V_{m,k}=psi_k(X_m)

        X_m are quadrature points in the reference domain

        Args:
            N: Number of quadrature points (defaults to self.num_quad_points).

        Returns:
            Array shape (N, self.N) with basis values.
        """
        X = self.quad_points_and_weights(N)[0]
        return self.eval_basis_functions(X)

    @abstractmethod
    def eval_basis_function(self, X: float | Array, i: int) -> Array:
        """Evaluate single basis function psi_i at point X.

        Args:
            X: Evaluation point(s) in reference coordinates.
            i: Basis index (0 <= i < N).

        Returns:
            Array of shape like X containing basis function values.
        """
        pass

    @abstractmethod
    def eval_basis_functions(self, X: float | Array) -> Array:
        """Evaluate all basis functions psi_0..psi_{N-1} at X.

        Args:
            X: Evaluation point(s) in reference coordinates.

        Returns:
            Array of shape (len(X), N) containing basis function values.
        """
        pass

    @jit_method(static_argnums=2)
    def evaluate_basis_derivative(self, X: Array, k: int = 0) -> Array:
        """Return k-th derivative Vandermonde.

        Args:
            X: 1D array of sample points (reference domain).
            k: Derivative order (default 0 -> function values).
        Returns:
            Array shape (len(X), N) with k-th derivatives of basis functions.
        """
        return jacn(self.eval_basis_functions, k)(X)

    @jit_method(static_argnums=(2, 3))
    def evaluate_mesh(
        self, c: Array, kind: MeshKind | str = MeshKind.QUADRATURE, N: int | None = None
    ) -> Array:
        """Evaluate series at mesh points of given kind.

        Args:
            c: Coefficients of orthogonal series (length <= self.N).
            kind: Type of mesh to use (QUADRATURE or UNIFORM).
            N: Number of points. Must be >= self.num_quad_points.

        Returns:
            Array of shape (N,) containing series evaluation at mesh points.
        """
        kind = MeshKind(kind)
        if kind is MeshKind.QUADRATURE:
            return self.backward(c, N)
        assert kind is MeshKind.UNIFORM, f"Unsupported mesh kind: {kind}"
        xj = self.mesh(kind=kind, N=N)
        return self.evaluate(xj, c)

    @abstractmethod
    def derivative_coeffs(self, c: Array, k: int = 0) -> Array:
        """Return coefficients of k-th derivative series given c for original series.

        Args:
            c: Coefficients of orthogonal series.
            k: Order of derivative to compute.

        Returns:
            Array (N,) of coefficients for the k'th derivative of the series.
        """
        pass

    @jit_method(static_argnums=2)
    def backward(self, c: Array, N: int | None = None) -> Array:
        """Return series evaluation at quadrature points (possibly with padding).

        Args:
            c: Coefficients of orthogonal series (length <= self.N).
            N: Number of points. Must be >= self.num_quad_points. Defaults to
                self.num_quad_points.

        Returns:
            Array of shape (N,) containing series evaluation at quadrature points.
        """
        P = self.vandermonde(N)
        return P @ c

    @cache_static
    def vandermonde_derivative(self, k: int, N: int | None) -> Array:
        r"""Return the pseudo-Vandermonde matrix of the k'th derivative.

        ``V^{(k)}_{m,j} = d^k psi_j(x_m) / dx^k`` at the quadrature points
        ``x_m``, in true (not reference) coordinates.

        Args:
            k: Derivative order.
            N: Number of quadrature points (defaults to self.num_quad_points).

        Returns:
            Array of shape (N, self.N) with the k'th derivatives of the basis.

        Note:
            The derivative is accounting for the domain scaling factor.
        """
        if k == 0:
            return self.vandermonde(N)
        D = jax.vmap(lambda e: self.derivative_coeffs(e, k))(jnp.eye(self.N))
        return float(self.domain_factor**k) * (self.vandermonde(N) @ D.T)

    @jit_method(static_argnums=(2, 3))
    def backward_primitive(
        self,
        c: Array,
        k: int = 0,
        N: int | None = None,
    ) -> Array:
        r"""Evaluate ``u(x_i)`` or ``\frac{d^k u(x_i)}{dx^k}`` in physical space
        for quadrature points x_i.

        Args:
            c: Coefficients of orthogonal series (length <= self.N).
            k: Derivative order (default 0 -> function value).
            N: Number of points. Must be >= self.num_quad_points, defaults to
                self.num_quad_points.

        Note:
            The derivative is accounting for the domain scaling factor.
        """
        if self.has_fast_transform:
            df = float(self.domain_factor**k)
            return df * self.backward(self.derivative_coeffs(c, k), N=N)
        return self.vandermonde_derivative(k, N) @ c

    def mass_matrix(self) -> DiaMatrix:
        """Return diagonal mass matrix (orthogonality) in sparse format.

        The *orthogonality* mass, equal to ``inner(v * u)`` only when
        ``sg == 1``. On a curvilinear system the true mass carries the measure
        and is generally dense, so ask `inner` for it there.
        """
        return diags(
            [self.norm_squared() / float(self.domain_factor)],
            offsets=(0,),
            shape=(self.N, self.N),
        )

    @jit_method
    def forward(self, u: Array) -> Array:
        """Forward transform (physical -> spectral) using orthogonality.

        Note:
            This represents a forward discrete transform, not an L2 projection.
            The transform is metric-free, also on a curvilinear system.
            The input may be a padded array of length >= self.N, but the
                output is always of length self.N.
        """
        L = self._scalar_product_ref(u)
        A = self.norm_squared() / float(self.domain_factor)
        return L / A

    def _metric_weights(self, N: int) -> Array | float:
        """Return `sg` sampled on the `N`-point quadrature mesh, or a scalar.

        Kept apart from the (cached) basis values because `sg` reads
        `self.system`, which TensorProduct replaces after construction.
        """
        sg = self.system.sg
        if sp.sympify(sg).is_number:
            return float(sg)
        x = self.system.base_scalars()[0]
        return lambdify(x, sg)(self.mesh(kind=MeshKind.QUADRATURE, N=N))

    @jit_method
    def scalar_product(self, u: Array) -> Array:
        """Return the scalar product, carrying the curvilinear measure.

        Note:
            Identical to ``inner(u * v)``.
        """
        return self._scalar_product_ref(u * self._metric_weights(u.shape[0]))

    def _scalar_product_ref(self, u: Array) -> Array:
        """Return the scalar product without the curvilinear measure.

        What `forward` is built on; `scalar_product` applies `sg` on top.
        """
        N: int = u.shape[0]
        assert N >= self.N, "Only truncation supported for forward transform"
        _, wj = self.quad_points_and_weights(N)
        Pi = self.vandermonde(N)  # == self.eval_basis_functions(Xj)
        wj = wj / float(self.domain_factor)
        return (u * wj) @ jnp.conj(Pi)  # Truncated to (self.N,)

    @overload
    def apply_stencil_galerkin(self, b: Matrix) -> Matrix: ...
    @overload
    def apply_stencil_galerkin(self, b: DiaMatrix) -> DiaMatrix: ...
    def apply_stencil_galerkin(self, b: Matrix | DiaMatrix) -> Matrix | DiaMatrix:
        """Apply (left,right) stencil in Galerkin case (identity here)."""
        return b

    @overload
    def apply_stencils_petrovgalerkin(self, b: Matrix, PT: DiaMatrix) -> Matrix: ...
    @overload
    def apply_stencils_petrovgalerkin(
        self, b: DiaMatrix, PT: DiaMatrix
    ) -> DiaMatrix: ...
    def apply_stencils_petrovgalerkin(
        self, b: Matrix | DiaMatrix, PT: DiaMatrix
    ) -> Matrix | DiaMatrix:
        """Apply trial stencil only (identity left) for Petrov–Galerkin."""
        return b @ PT

    def apply_stencil_left(self, b: Array) -> Array:
        """Apply test-side stencil (identity in pure orthogonal space)."""
        return b

    def apply_stencil_right(self, a: Array) -> Array:
        """Apply trial-side stencil (identity in pure orthogonal space)."""
        return a

    @property
    def shape(self) -> tuple[int, ...]:
        """Return physical-space shape (number of quadrature points)."""
        return (self.num_quad_points,)

    @property
    def dim(self) -> int:
        """Return the dimension of the space, the number of basis functions."""
        return self.N

    @property
    def ndim(self) -> int:
        """Return spatial dimensionality (always 1)."""
        return 1

    @property
    def num_dofs(self) -> int:
        """Return the number of unknown coefficients."""
        return self.dim

    @property
    def rank(self) -> RankTag:
        """Return tensor rank (0 for scalar spaces)."""
        return RankTag.SCALAR

    @property
    def domain(self) -> Domain:
        """Return physical domain."""
        return self._domain

    @property
    @abstractmethod
    def reference_domain(self) -> Domain:
        """Return canonical reference domain (implemented in subclass)."""
        pass

    @property
    def domain_factor(self) -> float | sp.Expr:
        """Return scaling factor mapping true -> reference length.

        Value = (reference_length / true_length). If lengths are equal
        (within tolerance) returns 1 for numerical stability.
        """
        a, b = self.domain
        c, d = self.reference_domain
        L = b - a
        R = d - c
        return R / L if abs(L - R) > 1e-12 else 1

    @overload
    def map_expr_reference_domain(self, u: sp.Expr) -> sp.Expr: ...
    @overload
    def map_expr_reference_domain(self, u: sp.Basic) -> sp.Basic: ...
    def map_expr_reference_domain(self, u: sp.Expr | sp.Basic) -> sp.Expr | sp.Basic:
        """Return expression u(x) rewritten with reference coord X.

        Maps physical x into reference X so u can be evaluated in
        reference space routines.
        """
        x = u.free_symbols
        if len(x) == 0:
            return u
        a = self.domain.lower
        c = self.reference_domain.lower
        d = self.domain_factor
        x = self.system.base_scalars()[0]
        return u.xreplace({x: c + (x - a) * d})

    @overload
    def map_expr_true_domain(self, u: sp.Expr) -> sp.Expr: ...
    @overload
    def map_expr_true_domain(self, u: sp.Basic) -> sp.Basic: ...
    def map_expr_true_domain(self, u: sp.Expr | sp.Basic) -> sp.Expr | sp.Basic:
        """Return expression u(X) rewritten with true coordinate x."""
        x = u.free_symbols
        if len(x) == 0:
            return u
        a = self.domain.lower
        c = self.reference_domain.lower
        d = self.domain_factor
        x = self.system.base_scalars()[0]
        return u.xreplace({x: a + (x - c) / d})

    @overload
    def map_reference_domain(self, x: Array) -> Array: ...
    @overload
    def map_reference_domain(self, x: sp.Symbol) -> sp.Expr: ...
    @overload
    def map_reference_domain(self, x: float) -> float: ...
    def map_reference_domain(
        self, x: sp.Symbol | Array | float
    ) -> sp.Expr | Array | float:
        """Map true domain point x to reference coordinate X."""
        X = x
        if self.domain != self.reference_domain:
            a = self.domain.lower
            c = self.reference_domain.lower
            if isinstance(x, Array | float):
                X = float(c) + (x - float(a)) * float(self.domain_factor)
            else:
                X = c + (x - a) * self.domain_factor
        return X

    @overload
    def map_true_domain(self, X: Array) -> Array: ...
    @overload
    def map_true_domain(self, X: sp.Symbol) -> sp.Expr: ...
    @overload
    def map_true_domain(self, X: float) -> float: ...
    def map_true_domain(self, X: sp.Symbol | Array | float) -> sp.Expr | Array | float:
        """Map reference coordinate X to true domain point x."""
        x = X
        if self.domain != self.reference_domain:
            a = self.domain.lower
            c = self.reference_domain.lower
            if isinstance(X, Array | float):
                x = float(a) + (X - float(c)) / float(self.domain_factor)
            else:
                x = a + (X - c) / self.domain_factor
        return x

    @cache_static
    def mesh(
        self, kind: MeshKind | str = MeshKind.QUADRATURE, N: int | None = None
    ) -> Array:
        """Return sampling mesh in true domain.

        Args:
            kind: Mesh type for backward evaluation (MeshKind.QUADRATURE or
                MeshKind.UNIFORM).
            N: Number of points (defaults to self.num_quad_points).
        """
        N = self.num_quad_points if N is None else N
        kind = MeshKind(kind)
        if kind is MeshKind.QUADRATURE:
            return self.map_true_domain(self.quad_points_and_weights(N)[0])
        a, b = self.domain
        return jnp.linspace(float(a), float(b), N)

    def cartesian_mesh(
        self, kind: MeshKind | str = MeshKind.QUADRATURE, N: int | None = None
    ) -> tuple[Array, ...]:
        """Return physical Cartesian mesh (tuple) for current coordinate system."""
        rv = self.system._position_vector
        t = self.system.base_scalars()[0]
        xj = self.mesh(kind, N)
        mesh = []
        for r in rv:
            mesh.append(lambdify(t, r.doit(), modules="jax")(xj))
        return tuple(mesh)

    def __len__(self) -> int:
        """Return number of spatial dimensions (always 1)."""
        return 1

    def get_orthogonal(self) -> OrthogonalSpace:
        """Return self (orthogonal space is self; overridden in Composite)."""
        return self

    @property
    def parameters(self) -> dict[str, Any]:
        """Return the keyword arguments, besides N, domain and system, that
        rebuild this basis, e.g. at another N."""
        return {}

    def resized(self, N: int) -> Self:
        """Return the same orthogonal basis with N basis functions.

        The domain, coordinate system, name and parameters are kept.
        """
        if self.orthogonal is not self:
            raise TypeError(f"{type(self).__name__} is not an orthogonal space")
        if N == self.N:
            return self
        return type(self)(
            N,
            domain=self.domain,
            system=self.system,
            name=self.name,
            fun_str=self.fun_str,
            **self.parameters,
        )

    def resize_coefficients(self, c: Array, N: int) -> Array:
        """Return the coefficients `c` of this basis padded with zeros, or
        truncated, to length N."""
        if len(c) <= N:
            return jnp.pad(c, (0, N - len(c)))
        return c[:N]

    def projection_roundoff(self) -> float:
        """Return the roundoff of `forward`, relative to the largest coefficient.

        Coefficients below this level are noise. The dense quadrature sums of
        the default transform accumulate roundoff that grows with N.
        """
        return float(ulp(10 * self.N))

    def trimmed_dim(self, c: Array, tol: float) -> int:
        """Return the smallest length, at least 1, that `resize_coefficients`
        can cut `c` to while dropping only coefficients with |c_k| <= tol."""
        big = jnp.flatnonzero(jnp.abs(c) > tol)
        return int(big[-1]) + 1 if big.size else 1

    def product_dim(self, M: int, N: int) -> int:
        """Return the number of basis functions that hold exactly the product of
        two series of M and N basis functions."""
        return M + N - 1

    def product_coeffs(self, a: Array, b: Array) -> Array:
        """Return the coefficients of the product of the series `a` and `b`.

        Both are series in this basis, of any lengths, and so is the result, of
        length `self.product_dim(len(a), len(b))`. The product is exact: both
        series are evaluated on as many quadrature points as the product has
        basis functions, multiplied and transformed back.
        """
        P = self.resized(self.product_dim(len(a), len(b)))
        ua = P.backward(P.resize_coefficients(a, P.N))
        ub = P.backward(P.resize_coefficients(b, P.N))
        return P.forward(ua * ub)

    def get_testspace(
        self,
        kind: TestSpaceKind | str = TestSpaceKind.GALERKIN,
        name: str | None = None,
        fun_str: str | None = None,
        scaling: sp.Expr | None = None,
        tau_basis: TauBasis | None = None,
        order: int | None = None,
    ) -> OrthogonalSpace:
        """Return the test space of `kind` for this space as trial space.

        The same basis whatever the kind, so every kind is the Galerkin method
        here. Jacobi spaces, which have Petrov-Galerkin test spaces, override
        this; for the rest, Fourier among them, there is no other test space to
        give. It is this space itself unless `name` or `fun_str` is
        given, and then a copy carrying them. `tau_basis` and `order` are
        ignored, like `kind`, so that a tensor product can pass them to every
        axis.

        Raises:
            NotImplementedError: if `scaling` is given; an orthogonal space has
                no scaled counterpart.
        """
        TestSpaceKind.coerce(kind)
        if scaling is not None:
            raise NotImplementedError(
                f"{type(self).__name__} has no scaled test space; scaling={scaling}"
            )
        if name is None and fun_str is None:
            return self
        space = copy.copy(self)
        space.orthogonal = space
        space.name = self.name if name is None else name
        space.fun_str = self.fun_str if fun_str is None else fun_str
        return space

    def to_orthogonal(self, c: Array) -> Array:
        """Return coefficients unchanged (already in the orthogonal basis)."""
        return c

    def from_orthogonal(self, c: Array) -> Array:
        """Return coefficients unchanged (already in the orthogonal basis)."""
        return c

    def _matrices(
        self, i: int, trial: tuple[OrthogonalSpace, int], q: int = 0
    ) -> Matrix | DiaMatrix | None:
        return None

    def matrices(
        self, i: int, trial: tuple[OrthogonalSpace, int], q: int = 0, scale: complex = 1
    ) -> Matrix | DiaMatrix | None:
        """Return (sparse) predefined matrix.

        Args:
            i: Derivative order for test function.
            trial: (space, derivative order) for trial function.
            q: polynomial degree of coefficient. Physical domain.
            scale: scaling factor for the matrix.

        Returns:
            DiaMatrix or Matrix; None if not implemented.
        """

        u, j = trial
        z: Matrix | DiaMatrix | None = None

        if q == 0:
            z = self._matrices(i, trial, q=0)

        else:
            # The precomputed matrices are given in the reference domain, so the
            # physical x**q must be expanded in the reference coordinate first.
            # Note that domain_factor == 1 does not imply an identity map, since
            # a domain of unchanged length may still be shifted. A domain that
            # is the reference domain simply expands to x**q itself.
            x = self.system.base_scalars()[0]
            poly_scale = self.map_expr_true_domain(x**q)
            poly_ref = sp.expand(poly_scale)
            coeffs = sp.Poly(poly_ref, x).all_coeffs()[::-1]
            z_poly: list[Matrix | DiaMatrix] = []
            _all_found = True
            for _k, _ck in enumerate(coeffs):
                if not _ck.is_number:  # symbolic domain: fall back to quadrature
                    _all_found = False
                    break
                ck_f = float(_ck)
                if ck_f == 0.0:
                    continue
                Mq = self._matrices(i, (u, j), q=_k)
                if Mq is None:
                    _all_found = False
                    break
                z_poly.append(Mq if ck_f == 1.0 else ck_f * Mq)
            if _all_found and z_poly:
                z = _addmats(cast(list[BaseMatrix], z_poly))

        if z is not None:
            df = float(self.domain_factor)
            factor = scale * df ** (i + j - 1)
            if isinstance(factor, jax.Array) or factor != 1:
                z = z * factor

        return z


def _addmats(matrices: list[BaseMatrix]) -> Matrix | DiaMatrix:
    if any(isinstance(m, Matrix) for m in matrices):
        return Matrix(jnp.sum(jnp.array([a.todense() for a in matrices]), axis=0))
    diamats: list[DiaMatrix] = cast(list[DiaMatrix], matrices)
    return sum(diamats[1:], diamats[0])
