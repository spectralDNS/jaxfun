from __future__ import annotations

import copy
import functools
import itertools
from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING, Any, Literal, NoReturn, cast, overload

import jax
import jax.numpy as jnp
import numpy as np
import sympy as sp
from jax import Array
from sympy import Number

from jaxfun.coordinates import CoordSys
from jaxfun.la import DiagonalMatrix, DiaMatrix, Matrix, diags
from jaxfun.typing import MeshKind, TauBasis, TestSpaceKind
from jaxfun.utils.common import (
    Domain,
    cache_static,
    jit_method,
    lambdify,
    matmat,
    n,
)
from jaxfun.utils.sympy_factoring import separate_time

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from jaxfun.galerkin.cartesianproductspace import CartesianProductSpace

from .Jacobi import Jacobi
from .orthogonal import OrthogonalSpace

direct_sum_symbol = "\u2295"


class BoundaryConditions(dict):
    """Container for 1D left/right boundary conditions.

    Stores boundary data under the keys "left" and "right". Each side
    maps condition code -> value. Supported codes (examples):

      D  : Dirichlet, u = value
      N  : Neumann, u' = value
      N2 : 2nd derivative, u'' = value (etc.)
      R  : Robin, u + alpha u' = value (tuple (alpha, value))
      W  : Weighted, u' + alpha u'' = value (tuple (alpha, value))

    Values can be:
      * Number (homogeneous / inhomogeneous)
      * Tuple (alpha, Number) for Robin / weighted forms

    Args:
        bc: User dictionary (partial). Missing sides are filled.
        domain: Physical domain.

    Attributes:
        left/right: Dicts of condition_code -> value.

    Note:
        A dict is given in physical units, with derivatives taken in the
        physical coordinate x of `domain` = [a, b]. It is stored in the
        reference coordinate X in [-1, 1] of the orthogonal basis, where
        d/dx = df d/dX with df = 2 / (b - a): Neumann values are divided by
        df**n, Robin u + alpha u_x = g becomes u + alpha df u_X = g, and
        weighted u_x + alpha u_xx = g becomes u_X + alpha df u_XX = g / df.
        A BoundaryConditions instance is taken as already converted, and is
        not converted again.
    """

    def __init__(self, bc: dict, domain: Domain | None = None) -> None:
        if domain is None:
            domain = Domain(-1, 1)
        bcs = {"left": {}, "right": {}}
        bcs.update(copy.deepcopy(bc))
        dict.__init__(self, bcs)
        if not isinstance(bc, BoundaryConditions):  # Normalize if dict was passed in
            # Kept exact: alpha enters the symbolic stencil, where a float
            # leaves round-off terms and can make a regular row look singular.
            df = sp.nsimplify(2 / (domain.upper - domain.lower))
            for val in self.values():
                for k, v in val.items():
                    if k[0] == "N":
                        nd = int(k[1:]) if len(k) > 1 else 1
                        val[k] = v / df**nd
                    elif k == "R":
                        val[k] = (v[0] * df, v[1])
                    elif k == "W":
                        val[k] = (v[0] * df, v[1] / df)

    def orderednames(self) -> list[str]:
        """Return ordered boundary condition codes (prefixed with L/R)."""
        return ["L" + bci for bci in sorted(self["left"].keys())] + [
            "R" + bci for bci in sorted(self["right"].keys())
        ]

    def orderedvals(self) -> list[Number]:
        """Return boundary condition values in same order as orderednames()."""
        ls = []
        for lr in ("left", "right"):
            for key in sorted(self[lr].keys()):
                val = self[lr][key]
                ls.append(val[1] if isinstance(val, tuple | list) else val)
        return ls

    def num_bcs(self) -> int:
        """Return number of scalar boundary conditions."""
        return len(self.orderedvals())

    def num_derivatives(self) -> int:
        """Return total derivative order count (used for basis offset)."""
        n = {"D": 0, "R": 0, "W": 1, "N": 1, "N2": 2, "N3": 3, "N4": 4}
        num_diff = 0
        for val in self.values():
            for k in val:
                num_diff += n[k]
        return num_diff

    def is_homogeneous(self) -> bool:
        """Return True if all boundary values (incl. Robin) equal zero."""
        for val in self.values():
            for k, v in val.items():
                if k in "WR":
                    if v[1] != 0:
                        return False
                else:
                    if v != 0:
                        return False
        return True

    def get_homogeneous(self) -> BoundaryConditions:
        """Return a copy with all boundary values set to zero."""
        bc = {}
        for k, v in self.items():
            bc[k] = {}
            for s in v:
                if s in "WR":
                    bc[k][s] = (v[s][0], 0)
                else:
                    bc[k][s] = 0
        return BoundaryConditions(bc)

    def has_time(self, t: sp.Symbol) -> bool:
        """Return True if any boundary value varies with time.

        Raises:
            NotImplementedError: If a Robin/weighted alpha depends on time.
        """
        # Alpha enters the boundary basis itself (`get_bc_basis`), not the data
        # applied to it, so a time-dependent alpha would mean re-deriving the
        # basis symbolically every step -- a much larger feature than
        # time-dependent boundary data, and not this one.
        for side in self.values():
            for key, v in side.items():
                if isinstance(v, tuple | list) and sp.sympify(v[0]).has(t):
                    raise NotImplementedError(
                        f"Time-dependent Robin/weighted coefficient in {key!r}: "
                        f"{v[0]}. Only the boundary value may depend on time."
                    )
        return any(sp.sympify(v).has(t) for v in self.orderedvals())

    def diff_time(self, t: sp.Symbol) -> BoundaryConditions:
        """Return a copy with every boundary value differentiated in time."""
        # The lifting is linear in these values, so differentiating them and
        # projecting is the same as differentiating the projection -- which is
        # how `d/dt B` is had without AD through the transforms. A constant
        # value differentiates to exactly zero, so a steady problem gets a rate
        # that is identically zero rather than one that merely rounds to it.
        self.has_time(t)  # rejects a time-dependent Robin alpha
        return self.with_values([sp.diff(sp.sympify(v), t) for v in self.orderedvals()])

    def separate_time(self, t: sp.Symbol) -> dict[sp.Expr, BoundaryConditions] | None:
        """Split the boundary values into time functions times time-free values.

        Args:
            t: The time symbol.

        Returns:
            A dict `{f: bcs}` such that the values of `self` are the sum of
            `f(t)` times the values of `bcs`, with the time-free part filed
            under `1`; or None if some value is not a finite sum of products of
            a function of time and a function of space, as `exp(-(x - t)**2)`.

        Raises:
            NotImplementedError: If a Robin/weighted alpha depends on time.
        """
        self.has_time(t)  # rejects a time-dependent Robin alpha
        parts = [separate_time(sp.sympify(v), t) for v in self.orderedvals()]
        if any(p is None for p in parts):
            return None
        split = cast(list[dict[sp.Expr, sp.Expr]], parts)
        factors = dict.fromkeys(f for p in split for f in p)
        return {f: self.with_values([p.get(f, 0) for p in split]) for f in factors}

    def with_values(self, values: Iterable[Any]) -> BoundaryConditions:
        """Return a copy with the boundary values replaced, in `orderedvals` order.

        Robin/weighted alphas are kept; only the values they apply to change.
        """
        # Copied rather than rebuilt through `__init__`, which would apply the
        # Neumann domain normalization a second time.
        out = copy.deepcopy(self)
        new = iter(values)
        for lr in ("left", "right"):
            side = out[lr]
            for key in sorted(side.keys()):
                v = side[key]
                robin = isinstance(v, tuple | list)
                side[key] = (v[0], next(new)) if robin else next(new)
        return out

    def value_dtype(self) -> jnp.dtype:
        """Return the dtype the boundary values evaluate to."""
        return values_dtype(self.orderedvals())


def values_dtype(values: Iterable[sp.Expr]) -> jnp.dtype:
    """Return the dtype a set of boundary values evaluates to."""
    # Decided symbolically rather than read off whatever `lambdify` returns: a
    # boundary value of `1` comes back a Python int, and an array built from it
    # would be integer-typed.
    if any(sp.sympify(v).has(sp.I) for v in values):
        return jnp.result_type(complex)
    return jnp.result_type(float)


dirichlet = BoundaryConditions({"left": {"D": 0}, "right": {"D": 0}})
neumann = BoundaryConditions({"left": {"N": 0}, "right": {"N": 0}})
biharmonic = BoundaryConditions({"left": {"D": 0, "N": 0}, "right": {"D": 0, "N": 0}})
robin = BoundaryConditions({"left": {"R": (1, 0)}, "right": {"R": (1, 0)}})


class Stencil:
    r"""The coefficients that combine orthogonal functions into a composite basis.

    Basis function k is :math:`\sum_j c_j(k) P_{k+j}`, where `rule` maps each
    shift j >= 0 to its coefficient :math:`c_j(n)`, an expression in `n`. The
    rule gives almost every basis on its own. `overrides` holds the rows it
    cannot give, as coefficients of all the orthogonal functions: rows where
    the rule is singular, or rows replaced on purpose, as in
    `GalerkinRecombined`.

    Args:
        rule: Shift -> coefficient, an expression in `n`.
        overrides: Row -> its coefficients of the orthogonal functions.
    """

    def __init__(
        self,
        rule: dict[int, Any],
        overrides: dict[int, ArrayLike] | None = None,
    ) -> None:
        self.rule: dict[int, sp.Expr] = {
            int(j): sp.sympify(c) for j, c in sorted(rule.items())
        }
        self.overrides: dict[int, np.ndarray] = {
            int(i): np.asarray(r, dtype=float) for i, r in (overrides or {}).items()
        }

    @property
    def is_pure(self) -> bool:
        """Whether the rule alone gives every row."""
        return not self.overrides

    def scaled(self, scaling: sp.Expr) -> Stencil:
        """Return the stencil with basis function k divided by `scaling` at k."""
        if scaling == sp.S.One:
            return self
        s = sp.lambdify(n, scaling)
        return Stencil(
            {j: c / scaling for j, c in self.rule.items()},
            {i: r / float(s(i)) for i, r in self.overrides.items()},
        )

    def with_overrides(self, overrides: dict[int, np.ndarray]) -> Stencil:
        """Return the stencil with `overrides` added to its own."""
        return Stencil(self.rule, {**self.overrides, **overrides})

    def coefficients(self, rows: int) -> dict[int, Array]:
        """Return the rule's coefficient of each shift for rows 0, ..., rows-1."""
        k = jnp.arange(rows)
        modules = ["jax", {"gamma": jax.scipy.special.gamma}]
        return {
            j: jnp.broadcast_to(
                jnp.atleast_1d(sp.lambdify(n, c, modules=modules)(k)).astype(float),
                (rows,),
            )
            for j, c in self.rule.items()
        }

    def singular_rows(self, shape: tuple[int, int]) -> list[int]:
        """Return the rows, not overridden, where the rule is not finite."""
        rows, cols = shape
        bad: set[int] = set()
        for j, c in self.coefficients(rows).items():
            finite = np.isfinite(np.asarray(c))[: max(0, cols - j)]
            bad.update(np.flatnonzero(~finite).tolist())
        return sorted(bad - set(self.overrides))

    def resolved(
        self, shape: tuple[int, int], bcs: BoundaryConditions, orthogonal: Jacobi
    ) -> Stencil:
        """Return the stencil with the rows where the rule is singular solved
        from `bcs`, each normalized like its neighbours by the rule's leading
        coefficient."""
        singular = self.singular_rows(shape)
        if not singular:
            return self
        c0 = self.coefficients(shape[0]).get(0)

        def lead(i: int) -> float:
            return float(c0[i]) if c0 is not None and np.isfinite(c0[i]) else 1.0

        return self.with_overrides(
            {i: lead(i) * _resolve_row(i, bcs, orthogonal) for i in singular}
        )

    def matrix(self, shape: tuple[int, int]) -> DiaMatrix:
        """Return the (rows, N) matrix S of the basis functions' coefficients."""
        rows, cols = shape
        coefficients = self.coefficients(rows)
        if self.is_pure:
            # The diagonal of a negative shift j starts at row -j.
            return diags(
                [c[max(0, -j) :] for j, c in coefficients.items()],
                tuple(self.rule),
                shape=shape,
            )
        # The rule's coefficients are written straight into diagonal storage,
        # and `_dia_with_rows` puts the overridden rows on the diagonals their
        # own entries fall on, so no dense (rows, N) array is built. It also
        # clears the overridden rows first: the rule may not be finite there.
        data = np.zeros((len(self.rule), cols))
        for p, j in enumerate(self.rule):
            col0, row0 = max(0, j), max(0, -j)
            length = min(cols - col0, rows - row0)
            if length > 0:
                c = np.asarray(coefficients[j])[row0 : row0 + length]
                data[p, col0 : col0 + length] = c
        base = DiaMatrix(data=jnp.asarray(data), offsets=tuple(self.rule), shape=shape)
        return _dia_with_rows(base, {i: r[:cols] for i, r in self.overrides.items()})


class Composite(OrthogonalSpace):
    """Composite basis enforcing boundary conditions via a stencil.

    Builds a constrained basis φ_i = Σ_j S_{ij} P_{j} where P_j are
    orthogonal polynomials (Chebyshev/Legendre/Jacobi). The stencil is
    selected/derived from BoundaryConditions and converted into a sparse
    matrix S (DiaMatrix). Basis reduction removes degrees constrained by BCs.

    Args:
        N: Target (unconstrained) number of modes of underlying orthogonal.
        orthogonal: Underlying orthogonal basis class (e.g. Chebyshev).
        bcs: BoundaryConditions specification.
        domain: Physical domain (defaults to [-1, 1]).
        name: Space name.
        fun_str: Symbol stem for basis functions.
        system: Optional coordinate system.
        stencil: Optional custom stencil, a `Stencil` or a dict {shift: sympy_expr}.
        scaling: SymPy expression scaling the stencil diagonals.
        **kw: Keyword arguments of the orthogonal basis, e.g. alpha and beta
            for Jacobi, lambda_ and normalization for Ultraspherical.

    Attributes:
        orthogonal: Instance of underlying orthogonal basis.
        stencil: The `Stencil`, unscaled; `S` has the scaling applied.
        S: Sparse (DiaMatrix) stencil matrix.
        ST: Pre-computed transpose of S for efficiency.
        P: Sparse (DiaMatrix) representing S @ S.T, built on first use.
        scaling: Scaling expression applied to user stencil.
    """

    is_orthogonal: bool = False

    # The test space the 'tau' test functions are recombined from, chosen for
    # the sparsest matrices of the family.
    _tau_base: TestSpaceKind = TestSpaceKind.PETROV_GALERKIN

    def __init__(  # noqa: D401  (docstring above)
        self,
        N: int,
        orthogonal: type[Jacobi],
        bcs: BoundaryConditions | dict,
        domain: Domain | None = None,
        name: str = "C",
        fun_str: str = "phi",
        system: CoordSys | None = None,
        stencil: Stencil | dict | None = None,
        scaling: sp.Expr | None = None,
        **kw: Any,
    ) -> None:
        scaling = scaling if scaling is not None else sp.S.One
        domain = Domain(-1, 1) if domain is None else domain
        super().__init__(N, domain=domain, system=system, name=name, fun_str=fun_str)
        self.orthogonal: Jacobi = orthogonal(N, domain=domain, system=system, **kw)
        self.bcs: BoundaryConditions = BoundaryConditions(bcs)
        if stencil is None:
            assert isinstance(self.orthogonal, Jacobi), (
                "Automatic stencil derivation only supported for Jacobi-based "
                "orthogonal bases. Provide custom stencil dict otherwise."
            )
            stencil = self._default_stencil()
        stencil = stencil if isinstance(stencil, Stencil) else Stencil(stencil)
        shape = (self.dim, N)
        # The stencil is kept unscaled, so that copies of this space, and test
        # spaces made from it, apply a scaling exactly once.
        self.scaling = scaling
        self.stencil: Stencil = stencil.resolved(shape, self.bcs, self.orthogonal)
        self.S: DiaMatrix = self.stencil.scaled(scaling).matrix(shape)
        self.ST: DiaMatrix = self.S.T

    def _default_stencil(self) -> Stencil | dict:
        """Return the stencil of the basis when none is given."""
        return get_stencil_matrix(self.bcs, self.orthogonal)

    @property
    def _space_kwargs(self) -> dict[str, Any]:
        """Return the keyword arguments, besides those of Composite, that
        rebuild this space."""
        return {}

    @property
    def is_homogeneous(self) -> bool:
        """Return True if all boundary values of the space are zero."""
        return self.bcs.is_homogeneous()

    @functools.cached_property
    def P(self) -> DiaMatrix:
        """Return S S^T, factorized, which maps orthogonal coefficients back."""
        return _factorized(lambda: self.S @ self.ST)

    @functools.cached_property
    def _mass_matrix(self) -> DiaMatrix:
        """Return the mass matrix, factorized, which `forward` solves with."""
        return _factorized(self._compute_mass_matrix)

    def quad_points_and_weights(self, N: int | None = None) -> tuple[Array, Array]:
        """Return quadrature nodes/weights (delegated to underlying basis)."""
        return self.orthogonal.quad_points_and_weights(N)

    def integration_points_and_weights(
        self, N: int | None = None
    ) -> tuple[Array, Array]:
        """Return unweighted quadrature (delegated to underlying basis)."""
        return self.orthogonal.integration_points_and_weights(N)

    def _evaluate(self, X: float | Array, c: Array) -> Array:
        """Evaluate constrained expansion at X with composite coeffs c."""
        return self.orthogonal._evaluate(X, self.to_orthogonal(c))

    @jit_method(static_argnums=(2, 3))
    def evaluate_mesh(
        self, c: Array, kind: MeshKind | str = MeshKind.QUADRATURE, N: int | None = None
    ) -> Array:
        return self.orthogonal.evaluate_mesh(self.to_orthogonal(c), kind=kind, N=N)

    @jit_method(static_argnums=2)
    def backward(self, c: Array, N: int | None = None) -> Array:
        """Inverse transform (physical -> coefficients) via underlying basis."""
        return self.orthogonal.backward(self.to_orthogonal(c), N)

    @jit_method(static_argnums=(2, 3))
    def backward_primitive(
        self,
        c: Array,
        k: int = 0,
        N: int | None = None,
    ) -> Array:
        """Inverse transform (physical -> coefficients) via underlying basis."""
        return self.orthogonal.backward_primitive(self.to_orthogonal(c), k, N)

    @jit_method(static_argnums=2)
    def evaluate_basis_derivative(self, X: Array, k: int = 0) -> Array:
        """Return k-th derivative Vandermonde (constrained)."""
        P: Array = self.orthogonal.evaluate_basis_derivative(X, k)
        return self.apply_stencil_right(P)

    @cache_static
    def vandermonde(self, N: int | None) -> Array:
        """Return (constrained) Vandermonde matrix at quadrature points X."""
        return self.apply_stencil_right(self.orthogonal.vandermonde(N))

    @jit_method(static_argnums=2)
    def eval_basis_function(self, X: float | Array, i: int) -> Array:
        """Evaluate single constrained basis function φ_i at X."""
        return matmat(self.get_stencil_row(i), self.orthogonal.eval_basis_functions(X))

    @jit_method
    def eval_basis_functions(self, X: float | Array) -> Array:
        """Evaluate all constrained basis functions at X."""
        P: Array = self.orthogonal.eval_basis_functions(X)
        return self.apply_stencil_right(P)

    def norm_squared(self) -> Array:
        raise NotImplementedError(
            "Composite spaces do not support norm_squared(); use mass_matrix()"
        )

    def derivative_coeffs(self, c: Array, k: int = 0) -> Array:
        raise NotImplementedError(
            "Composite spaces do not support derivative_coeffs(); "
            "use backward_primitive()"
        )

    def get_stencil_row(self, i: int) -> Array:
        """Return nonzero stencil row data for basis index i."""
        return self.S.get_row(i)

    @property
    def reference_domain(self) -> Domain:
        """Return reference domain of underlying orthogonal basis."""
        return self.orthogonal.reference_domain

    @jit_method
    def to_orthogonal(self, c: Array) -> Array:
        """Map composite coefficients -> underlying orthogonal coefficients."""
        return c @ self.S

    @jit_method
    def from_orthogonal(self, c: Array) -> Array:
        """Map underlying orthogonal coefficients -> composite coefficients."""
        return self.P.solve(self.S @ c)

    @overload
    def apply_stencil_galerkin(self, b: Matrix) -> Matrix: ...
    @overload
    def apply_stencil_galerkin(self, b: DiaMatrix) -> DiaMatrix: ...
    def apply_stencil_galerkin(self, b: Matrix | DiaMatrix) -> Matrix | DiaMatrix:
        """Apply stencil on both sides (Galerkin mass-like transform)."""
        return self.S @ b @ self.ST

    @overload
    def apply_stencils_petrovgalerkin(self, b: Matrix, PT: DiaMatrix) -> Matrix: ...
    @overload
    def apply_stencils_petrovgalerkin(
        self, b: DiaMatrix, PT: DiaMatrix
    ) -> DiaMatrix: ...
    def apply_stencils_petrovgalerkin(
        self, b: Matrix | DiaMatrix, PT: DiaMatrix
    ) -> Matrix | DiaMatrix:
        """Apply test (S) and trial (P) stencils (Petrov-Galerkin)."""
        return self.S @ b @ PT

    @overload
    def apply_stencil_left(self, b: Array) -> Array: ...
    @overload
    def apply_stencil_left(self, b: Matrix) -> Matrix: ...
    @overload
    def apply_stencil_left(self, b: DiaMatrix) -> DiaMatrix: ...
    def apply_stencil_left(
        self, b: Array | Matrix | DiaMatrix
    ) -> Array | Matrix | DiaMatrix:
        """Left-multiply by stencil (test projection)."""
        return self.S @ b

    @overload
    def apply_stencil_right(self, a: Array) -> Array: ...
    @overload
    def apply_stencil_right(self, a: Matrix) -> Matrix: ...
    @overload
    def apply_stencil_right(self, a: DiaMatrix) -> DiaMatrix: ...
    def apply_stencil_right(
        self, a: Array | Matrix | DiaMatrix
    ) -> Array | Matrix | DiaMatrix:
        """Right-multiply by stencil transpose (trial projection)."""
        return a @ self.ST

    def _compute_mass_matrix(self) -> DiaMatrix:
        """Compute and return the constrained mass matrix (eager, internal)."""
        P: DiaMatrix = self.orthogonal.mass_matrix()
        return self.S @ P @ self.ST

    def mass_matrix(self) -> DiaMatrix:
        """Return constrained mass matrix in sparse DiaMatrix format."""
        return self._mass_matrix

    @jit_method
    def forward(self, u: Array) -> Array:
        """Project physical samples u -> constrained coefficients.

        Metric-free, like `OrthogonalSpace.forward`: `_mass_matrix` is built
        from the orthogonality mass, so the scalar product it inverts must be
        the one without `sg` or the two would not cancel.
        """
        L = self._scalar_product_ref(u)
        return self._mass_matrix.solve(L)

    @jit_method
    def scalar_product(self, u: Array) -> Array:
        """Return right-hand side inner product vector <u, φ_i>."""
        P: Array = self.orthogonal.scalar_product(u)
        return self.apply_stencil_right(P)

    def _scalar_product_ref(self, u: Array) -> Array:
        """Return <u, φ_i> without the curvilinear measure, for `forward`."""
        P: Array = self.orthogonal._scalar_product_ref(u)
        return self.apply_stencil_right(P)

    @property
    def dim(self) -> int:
        """Return dimension of composite space, one function per mode the
        boundary conditions leave free."""
        return self.N - self.bcs.num_bcs()

    def get_homogeneous(self) -> Composite:
        """Return the space with homogeneous boundary values, scaled as this one."""
        if self.is_homogeneous:
            return self
        return Composite(
            N=self.orthogonal.dim,
            orthogonal=self.orthogonal.__class__,
            bcs=self.bcs.get_homogeneous(),
            domain=self.domain,
            name=self.name + "_0",
            fun_str=self.fun_str,
            system=self.system,
            stencil=self.stencil,
            scaling=self.scaling,
            **self.orthogonal.parameters,
        )

    def get_orthogonal(self) -> OrthogonalSpace:
        """Return underlying orthogonal basis instance."""
        return self.orthogonal

    def get_testspace(
        self,
        kind: TestSpaceKind | str = TestSpaceKind.GALERKIN,
        name: str | None = None,
        fun_str: str | None = None,
        scaling: sp.Expr | None = None,
        tau_basis: TauBasis | None = None,
        order: int | None = None,
    ) -> Composite:
        """Return the test space of `kind`, scaled by `scaling` only.

        The test space does not inherit this space's scaling, so the Galerkin
        one is this space itself only when neither is scaled. Petrov-Galerkin is
        the `PGComposite` of order `order`, by default the number of boundary
        conditions b, and Galerkin-recombined is that with its last few test
        functions, which reach beyond the trial degree, swapped for trial
        functions. The 'tau' test space makes testing the tau method with the
        tau polynomials `tau_basis`, by default Lanczos' method; see
        `TauRecombined`. The Galerkin test space takes no `order`.

        An order above b keeps operators with more derivatives banded, as for
        an equation whose derivatives act on another field than the one of this
        space. Galerkin-recombined of order k needs boundary conditions on
        derivatives below k only, at most 2k of them; see `GalerkinRecombined`.

        A space without boundary conditions, such as the integrated basis of
        `Jacobi.get_integrated`, spans the orthogonal space, and its test spaces
        of every kind but Galerkin are those of the orthogonal space, which are
        the orthogonal space itself unless an `order` is given. With
        alpha != beta there is only the Galerkin test space.
        """
        kind = TestSpaceKind.coerce(kind)
        if kind != TestSpaceKind.GALERKIN and self.bcs.num_bcs() == 0:
            orth = self.orthogonal
            if orth.alpha == orth.beta:
                return cast(
                    Composite,
                    orth.get_testspace(kind, name, fun_str, scaling, order=order),
                )
            kind = TestSpaceKind.GALERKIN
        if kind == TestSpaceKind.TAU:
            return self._tau_testspace(tau_basis, name, fun_str, scaling, order)
        if kind == TestSpaceKind.GALERKIN_RECOMBINED:
            P = self.get_testspace(
                TestSpaceKind.PETROV_GALERKIN, scaling=scaling, order=order
            )
            return cast(PGComposite, P).recombine(self, name=name, fun_str=fun_str)
        if kind == TestSpaceKind.PETROV_GALERKIN:
            b = self.bcs.num_bcs()
            return PGComposite(
                self.N,
                type(self.orthogonal),
                order=b if order is None else order,
                num_bcs=b,
                domain=self.domain,
                system=self.system,
                name=name,
                fun_str=fun_str,
                scaling=scaling,
                **self.orthogonal.parameters,
            )
        if name is None and fun_str is None and scaling is None and self.scaling == 1:
            return self

        # type(self) keeps the Galerkin fast paths of a subclass like LGComposite.
        return type(self)(
            N=self.orthogonal.dim,
            orthogonal=self.orthogonal.__class__,
            bcs=self.bcs,
            domain=self.domain,
            name=name if name is not None else self.name,
            fun_str=fun_str if fun_str is not None else self.fun_str,
            system=self.system,
            stencil=self.stencil,
            scaling=scaling,
            **self._space_kwargs,
            **self.orthogonal.parameters,
        )

    def _tau_testspace(
        self,
        tau_basis: TauBasis | None,
        name: str | None,
        fun_str: str | None,
        scaling: sp.Expr | None,
        order: int | None = None,
    ) -> TauRecombined:
        """Return the test space that makes testing the tau method `tau_basis`."""
        base = self.get_testspace(self._tau_base, scaling=scaling, order=order)
        return TauRecombined(base, self, tau_basis, name=name, fun_str=fun_str)

    def __add__(self, b: BCGeneric) -> DirectSum:
        """Direct sum self ⊕ b."""
        return DirectSum(self, b)


def _evaluate_bnd_vals(
    bcs: BoundaryConditions, time: sp.Symbol, t: float | Array | None
) -> Array:
    """Evaluate a set of ordered boundary values at time `t`."""
    vals = tuple(sp.sympify(v) for v in bcs.orderedvals())
    return jnp.asarray(
        _lambdify_bnd_vals(vals, time)(0.0 if t is None else t),
        dtype=bcs.value_dtype(),
    )


@functools.cache
def _lambdify_bnd_vals(
    values: tuple[sp.Expr, ...], t: sp.Symbol
) -> Callable[[float | Array], tuple]:
    """Return a JAX-traceable callable mapping time to the ordered values.

    Keyed on the values rather than cached on the space: `DirectSumTPS` deep
    copies `BCGeneric` spaces and reassigns their `bcs` while building the
    corner-consistency liftings, so an instance-level cache would go stale.
    """
    # `ArrayFn` describes the common case of an expression returning one array;
    # a `sp.Tuple` lambdifies to a tuple of them, which it cannot express.
    return cast(Callable[[float | Array], tuple], lambdify((t,), sp.Tuple(*values)))


class BCGeneric(Composite):
    """Basis spanning only boundary-constraint enforcing functions.

    All degrees of freedom correspond to boundary modes; num_dofs == 0.
    Used to construct direct sums (solution space ⊕ boundary lift space).
    Keyword arguments `**kw` go to the orthogonal basis, as for `Composite`.
    """

    def __init__(  # noqa: D401
        self,
        orthogonal: type[Jacobi],
        bcs: dict,
        domain: Domain | None = None,
        name: str = "B",
        fun_str: str = "B",
        system: CoordSys | None = None,
        num_quad_points: int = 0,
        **kw: Any,
    ) -> None:
        domain = Domain(-1, 1) if domain is None else domain
        bcs: BoundaryConditions = BoundaryConditions(bcs, domain=domain)
        orth = orthogonal(
            bcs.num_bcs() + bcs.num_derivatives(), domain=domain, system=system, **kw
        )
        S = get_bc_basis(bcs, orth)
        # S is (dim, N), as for Composite. Conditions on derivatives alone skip
        # the lowest modes, so N can exceed dim.
        orth.N = S.shape[1]
        orth._num_quad_points = num_quad_points
        OrthogonalSpace.__init__(
            self, orth.N, domain=domain, system=system, name=name, fun_str=fun_str
        )
        self.bcs = bcs
        self._num_quad_points = num_quad_points
        self.orthogonal = orth
        S = S.__array__().astype(float)
        # No rule: every lifting function is given outright.
        self.stencil = Stencil({}, dict(enumerate(S)))
        self.S = DiaMatrix.from_dense(S)
        self.ST: DiaMatrix = self.S.T

    @property
    def dim(self) -> int:
        """Return dimension, one lifting function per boundary condition."""
        return self.bcs.num_bcs()

    @property
    def num_dofs(self) -> int:
        """Return number of free DOFs (always zero for pure BC basis)."""
        return 0

    def bnd_vals(self, t: float | Array | None = None) -> Array:
        """Return the ordered boundary values, evaluated at time `t`.

        These *are* the lifting coefficients: `S` is the inverse of the boundary
        trace matrix, so no solve stands between a boundary value and the
        coefficient that imposes it.

        Args:
            t: Time to evaluate at. `None` asserts the values do not depend on
                time.

        Raises:
            ValueError: If `t` is None and the values do depend on time.
        """
        time = self.system.base_time()
        if t is None and self.bcs.has_time(time):
            raise ValueError(
                f"Boundary values of {self.name} depend on time; "
                "`bnd_vals` needs a `t`."
            )
        return _evaluate_bnd_vals(self.bcs, time, t)

    def bnd_vals_rate(self, t: float | Array | None = None) -> Array:
        """Return d/dt of the ordered boundary values at time `t`.

        The one-dimensional counterpart of `BoundaryLifting.rate`.
        """
        time = self.system.base_time()
        return _evaluate_bnd_vals(self.bcs.diff_time(time), time, t)

    def quad_points_and_weights(self, N: int | None = None) -> tuple[Array, Array]:
        """Quadrature nodes/weights (override to enforce num_quad_points)."""
        return self.orthogonal.quad_points_and_weights(N)

    def integration_points_and_weights(
        self, N: int | None = None
    ) -> tuple[Array, Array]:
        """Return unweighted quadrature (delegated to underlying basis)."""
        return self.orthogonal.integration_points_and_weights(N)

    def get_homogeneous(self) -> Composite:
        """Return new Composite with homogeneous boundary values."""
        raise NotImplementedError("BCGeneric does not support get_homogeneous()")

    def to_composite_like(self) -> Composite:
        """Return a Composite instance with BCGeneric state copied in.

        Useful for constructing boundary matrices.
        """
        obj = Composite.__new__(Composite)
        obj.__dict__.update(copy.deepcopy(self.__dict__))
        return obj


def get_stencil_from_S(S: sp.Matrix) -> dict:
    d = {}
    upperband = S.shape[1]
    lowerband = S.shape[0] - 1
    for i in range(-lowerband, upperband):
        u = S.diagonal(i).copy()
        if abs(u).max() > 1e-6:
            d[i] = u
    return d


def _refuse_forward(name: str) -> NoReturn:
    """Raise for a forward transform onto a space that lifts boundary data."""
    raise TypeError(
        f"{name} has inhomogeneous boundary conditions, so its coefficients "
        "describe a function only together with its boundary lifting, and a "
        "forward transform onto it is not defined. Transform with "
        "V.get_orthogonal().forward(u) instead; V.from_orthogonal(c, t) then "
        "gives the coefficients of V for a function that satisfies the boundary "
        "conditions at time t."
    )


def _name_is_composed(space: Any) -> bool:
    """Return whether the name of `space` is only its composition."""
    return space.name == getattr(space, "composition", None)


def _compose_name(symbol: str, spaces: Iterable[Any]) -> str:
    """Return the names of `spaces` joined by `symbol`, composed ones bracketed."""
    return symbol.join(
        f"({s.name})" if _name_is_composed(s) else s.name for s in spaces
    )


class DirectSum:
    """Direct sum V = Composite ⊕ BCGeneric lifting boundary data.

    Evaluation adds the homogeneous solution part and boundary lift
    expansion. This preserves linear independence and imposes BCs.

    Args:
        a: Composite (homogeneous) space.
        b: BCGeneric boundary lifting space.
        name: Name of the direct sum; defaults to `composition`.

    Attributes:
        basespaces: [a, b]
        bcs: BoundaryConditions reference.
        num_dofs: Free DOFs (from Composite part).
        composition: Pretty direct sum name (e.g. "V_0⊕V_b").
    """

    is_transient = False
    is_orthogonal = False
    is_homogeneous = False
    # A direct sum lifts boundary data, so both summands are built over a
    # polynomial basis -- never a half spectrum, which is periodic and has no
    # boundary to impose anything on. Mirrored from `OrthogonalSpace` because a
    # `DirectSum` is not one.
    is_hermitian_half = False

    def __init__(self, a: Composite, b: BCGeneric, name: str | None = None) -> None:
        assert isinstance(b, BCGeneric)
        self.basespaces: tuple[Composite, BCGeneric] = (a, b)
        self.bcs = b.bcs
        self.composition = _compose_name(direct_sum_symbol, (a, b))
        self.name = name if name is not None else self.composition
        self.system: CoordSys = a.system
        self.N: int = a.N
        self._num_quad_points = a._num_quad_points
        self.map_reference_domain = a.map_reference_domain
        self.map_true_domain = a.map_true_domain
        self.quad_points_and_weights = a.quad_points_and_weights
        self.integration_points_and_weights = a.integration_points_and_weights
        self.num_quad_points = a.num_quad_points
        self.get_orthogonal = a.get_orthogonal
        self.get_testspace = a.get_testspace
        self.dims = a.dims
        self.rank = a.rank
        self.domain = a.domain
        self.leaf: CartesianProductSpace | None = None
        self.global_index: int = 0

    @overload
    def __getitem__(self, i: Literal[0]) -> Composite: ...
    @overload
    def __getitem__(self, i: Literal[1]) -> BCGeneric: ...
    def __getitem__(self, i: int) -> Composite | BCGeneric:
        return self.basespaces[i]

    def __len__(self) -> int:
        return len(self.basespaces)

    def __iter__(self) -> Iterator[Composite | BCGeneric]:
        return iter(self.basespaces)

    @property
    def orthogonal(self) -> OrthogonalSpace:
        """Return underlying orthogonal basis (from homogeneous component)."""
        return self[0].orthogonal

    def mesh(
        self, kind: MeshKind | str = MeshKind.QUADRATURE, N: int | None = None
    ) -> Array:
        """Return mesh from homogeneous Composite summand."""
        return self[0].mesh(kind=kind, N=N)

    def bnd_vals(self, t: float | Array | None = None) -> Array:
        """Return boundary lifting values (from BCGeneric) at time `t`."""
        return self[1].bnd_vals(t)

    @property
    def shape(self) -> tuple[int, ...]:
        """Return physical-space shape (number of quadrature points)."""
        return (self.num_quad_points,)

    @property
    def dim(self) -> int:
        """Return dimension of unknown (homogeneous) part only."""
        return self[0].dim

    @property
    def num_dofs(self) -> int:
        """Return free degrees of freedom (Composite part)."""
        return self[0].num_dofs

    def to_orthogonal(self, c: Array, t: float | Array | None = None) -> Array:
        """Map direct-sum coefficients -> underlying orthogonal coefficients."""
        return self._ds_to_orthogonal(c, self.bnd_vals(t))

    def from_orthogonal(self, a: Array, t: float | Array | None = None) -> Array:
        """Map underlying orthogonal coefficients -> direct-sum (inhomogeneous) coefficients."""  # noqa: E501
        return self._ds_from_orthogonal(a, self.bnd_vals(t))

    def evaluate(
        self, x: float | Array, c: Array, t: float | Array | None = None
    ) -> Array:
        """Evaluate direct-sum expansion at points x."""
        return self._ds_evaluate(x, c, self.bnd_vals(t))

    def evaluate_mesh(
        self,
        c: Array,
        kind: MeshKind | str = MeshKind.QUADRATURE,
        N: int | None = None,
        t: float | Array | None = None,
    ) -> Array:
        return self._ds_evaluate_mesh(c, self.bnd_vals(t), kind, N)

    def backward(
        self, c: Array, N: int | None = None, t: float | Array | None = None
    ) -> Array:
        """Return backward transform."""
        return self._ds_backward(c, self.bnd_vals(t), N)

    def backward_primitive(
        self,
        c: Array,
        k: int = 0,
        N: int | None = None,
        t: float | Array | None = None,
    ) -> Array:
        """Return backward transform for k-th derivative."""
        return self._ds_backward_primitive(c, self.bnd_vals(t), k, N)

    def forward(self, uj: Array) -> NoReturn:
        """Raise: a forward transform knows nothing of boundary conditions."""
        _refuse_forward(self.name)

    def scalar_product(self, uj: Array) -> Array:
        """Return scalar product <u, φ_i> for direct-sum basis."""
        return self[0].scalar_product(uj)  # No BC part in test functions

    def get_homogeneous(self) -> Composite:
        """Return homogeneous Composite part of the direct sum."""
        return self[0]

    # The boundary lifting crosses these as a traced argument rather than being
    # read off the space inside the trace. A method is compiled once per space,
    # and the space is mutable: `DirectSumTPS` reassigns `bcs` on the copies it
    # builds, and boundary data may vary in time. Read from inside, the lifting
    # would be baked into the first-compiled executable and every later call
    # would silently get that one back. The space's *structure* is genuinely
    # static, so only the data moves out.

    @jit_method
    def _ds_to_orthogonal(self, c: Array, bvals: Array) -> Array:
        c_a = self[0].to_orthogonal(c)
        c_b = self[1].to_orthogonal(bvals)
        c_b = jnp.pad(c_b, (0, c_a.shape[0] - c_b.shape[0]))
        return c_a + c_b

    @jit_method
    def _ds_from_orthogonal(self, a: Array, bvals: Array) -> Array:
        c_b = self[1].to_orthogonal(bvals)
        c_b = jnp.pad(c_b, (0, a.shape[0] - c_b.shape[0]))
        return self[0].from_orthogonal(a - c_b)

    @jit_method
    def _ds_evaluate(self, x: float | Array, c: Array, bvals: Array) -> Array:
        return self.orthogonal.evaluate(x, self._ds_to_orthogonal(c, bvals))

    @jit_method(static_argnums=(3, 4))
    def _ds_evaluate_mesh(
        self, c: Array, bvals: Array, kind: MeshKind | str, N: int | None
    ) -> Array:
        return self.orthogonal.evaluate_mesh(
            self._ds_to_orthogonal(c, bvals), kind=kind, N=N
        )

    @jit_method(static_argnums=3)
    def _ds_backward(self, c: Array, bvals: Array, N: int | None) -> Array:
        return self.orthogonal.backward(self._ds_to_orthogonal(c, bvals), N)

    @jit_method(static_argnums=(3, 4))
    def _ds_backward_primitive(
        self, c: Array, bvals: Array, k: int, N: int | None
    ) -> Array:
        return self.orthogonal.backward_primitive(
            self._ds_to_orthogonal(c, bvals), k, N
        )


class _TestSpace:
    """Mixin of the spaces that are only ever test spaces."""

    def get_testspace(self, *args: Any, **kwargs: Any) -> NoReturn:
        """Raise, since test spaces are created from a trial space only."""
        raise TypeError(
            f"{type(self).__name__} is a test space; call get_testspace on the "
            "trial space instead"
        )


class PGComposite(_TestSpace, Composite):
    r"""Composite basis with Petrov-Galerkin [1] test functions (stencil on test side).

    The test functions of order k are

    .. math::
        \psi_j = \frac{(1-x^2)^k}{h^{(k)}_{j+k}} \partial^k Q_{j+k},
        \quad j = 0, 1, \ldots, N-b-1,

    for the orthogonal functions :math:`Q_j`, here of a Jacobi space with
    alpha = beta, see `Jacobi.pg_stencil`, and a trial space with b boundary
    conditions, one test function per trial function. They satisfy
    :math:`(\psi_j, \partial^k Q_l)_{\omega} = \delta_{j, l-k}`, which makes the
    matrices of operators with up to k derivatives and polynomial coefficients
    banded, where Galerkin would give dense ones. Create with
    `V.get_testspace("PG")` for a trial space `V`, which takes k as the number
    of boundary conditions of `V` unless given another `order`.

    The test functions of [1] reach 2k degrees above their index, so the last
    2k - b of them reach past the N orthogonal modes of the trial space. Here
    they are truncated to those N modes. The operator matrices are unchanged
    unless a polynomial coefficient lifts the trial functions past degree N - 1,
    while scalar products only see the N modes the trial space can represent.

    Args:
        N: Target (unconstrained) number of modes of underlying orthogonal.
        orthogonal: Underlying orthogonal basis class (e.g. Chebyshev).
        order: The order k of the test functions, at least 1: operators with up
            to k derivatives get banded matrices.
        num_bcs: The number b of boundary conditions of the trial space, by
            default k. The space has N - b test functions.
        domain: Physical domain (defaults to [-1, 1]).
        name: Space name, by default "PG{order}".
        fun_str: Symbol stem for basis functions, by default "phi_{order}".
        system: Optional coordinate system.
        scaling: SymPy expression scaling the stencil diagonals.
        **kw: Keyword arguments of the orthogonal basis, as for `Composite`.

    Attributes:
        orthogonal: Instance of underlying orthogonal basis.
        stencil: Ordered dict of diagonal shift -> expression / scaling.
        S_test: Sparse (DiaMatrix) stencil matrix for test functions.
        scaling: Scaling expression applied to user stencil.
        order: The order k of the test functions.
        num_trial_bcs: The number b of boundary conditions of the trial space.

    Examples:
        >>> from jaxfun.galerkin import FunctionSpace, TestFunction, TrialFunction
        >>> from jaxfun.galerkin import inner
        >>> from jaxfun.galerkin.Chebyshev import Chebyshev
        >>> from jaxfun.galerkin.composite import PGComposite
        >>> V = Chebyshev(7)
        >>> P = PGComposite(7, Chebyshev, order=2)
        >>> x = V.system.x
        >>> A = inner(TrialFunction(V).diff(x, 2) * TestFunction(P), sparse=True)
        >>> A.todense()
        Array([[0., 0., 1., 0., 0., 0., 0.],
               [0., 0., 0., 1., 0., 0., 0.],
               [0., 0., 0., 0., 1., 0., 0.],
               [0., 0., 0., 0., 0., 1., 0.],
               [0., 0., 0., 0., 0., 0., 1.]], dtype=float32)

    References:
        [1] M. Mortensen, A Generic and Strictly Banded Spectral Petrov-Galerkin
            Method for Differential Equations with Polynomial Coefficients,
            SIAM J. Sci. Comput. 45 (2023) A123-A146. doi:10.1137/22M1492842
    """

    def __init__(
        self,
        N: int,
        orthogonal: type[Jacobi],
        order: int = 1,
        num_bcs: int | None = None,
        domain: Domain | None = None,
        name: str | None = None,
        fun_str: str | None = None,
        system: CoordSys | None = None,
        scaling: sp.Expr | None = None,
        **kw: Any,
    ) -> None:
        if order < 1:
            raise ValueError(
                f"Petrov-Galerkin test functions have order >= 1, got {order}"
            )
        self.order = order
        self.num_trial_bcs = order if num_bcs is None else num_bcs
        # The test functions vanish at both ends with their first k - 1
        # derivatives.
        bc = dict.fromkeys(("D", "N", "N2", "N3", "N4")[:order], 0)
        super().__init__(
            N,
            orthogonal,
            {"left": bc, "right": bc},
            domain=domain,
            name=name if name is not None else f"PG{order}",
            fun_str=fun_str if fun_str is not None else "psi",
            system=system,
            scaling=scaling,
            **kw,
        )
        # The full PG space has N - b rows, as wide as its stencil reaches,
        # and the rows that reach past N are cut at width N in S. Only the
        # columns past N are read, one entry of each diagonal's buffer, so the
        # wide stencil is never densified.
        width = N + max(self.stencil.rule)
        wide = self.stencil.matrix((self.dim, width))
        data = np.asarray(wide.data)
        truncated: set[int] = set()
        for p, k in enumerate(wide.offsets):
            row = N + np.flatnonzero(data[p, N:] != 0) - k
            truncated.update(row[(row >= 0) & (row < self.dim)].tolist())
        self._truncated = np.array(sorted(truncated), dtype=int)

    @property
    def dim(self) -> int:
        """Return dimension of the test space, one function per trial function."""
        return self.N - self.num_trial_bcs

    def _default_stencil(self) -> dict:
        """Return the stencil of the test functions, see `Jacobi.pg_stencil`."""
        return self.orthogonal.pg_stencil(self.order)

    def recombine(
        self,
        trial: Composite | Jacobi,
        name: str | None = None,
        fun_str: str | None = None,
    ) -> GalerkinRecombined:
        """Return these test functions cropped to span `trial`."""
        return GalerkinRecombined(self, trial, name=name, fun_str=fun_str)

    def _matrices(
        self, i: int, trial: tuple[OrthogonalSpace, int], q: int = 0
    ) -> DiaMatrix | Matrix | None:
        r"""Return (sparse) operator matrices for Petrov-Galerkin method.

        .. math::
            \langle \psi_m^{(i)}, x^q \phi_n^{(trial[1])} \rangle

        where \psi_m^{(i)} are i'th derivative of test functions and
        \phi_n^{(trial[1])} are trial functions with derivative order
        trial[1].

        Args:
            i: Derivative order for test function. Should be 0. Kept for
                consistency with Galerkin.
            trial: Tuple (u, j) with trial space u and derivative order j.
            q: polynomial order for scaling.

        """
        z = self._recurrence_matrices(i, trial, q)
        _, j = trial
        if z is None or q <= j:
            return z
        # x^q lifts the trial functions to degree N - 1 + q - j >= N, where the
        # recurrences, which hold for the full test functions, see the modes
        # the truncated rows have lost.
        rows = np.asarray(self.S.get_rows(self._truncated))
        return _replace_rows(z, self._truncated, rows, self, trial, q)

    def _recurrence_matrices(
        self, i: int, trial: tuple[OrthogonalSpace, int], q: int = 0
    ) -> DiaMatrix | Matrix | None:
        r"""Return the operator matrices of the full, untruncated test functions.

        .. math::
            \langle \psi_m^{(i)}, x^q \phi_n^{(trial[1])} \rangle

        where \psi_m^{(i)} are i'th derivative of test functions and
        \phi_n^{(trial[1])} are trial functions with derivative order
        trial[1].

        Args:
            i: Derivative order for test function. Should be 0. Kept for
                consistency with Galerkin.
            trial: Tuple (u, j) with trial space u and derivative order j.
            q: polynomial order for scaling.

        """

        if i != 0:
            return None

        u, j = trial

        assert isinstance(u, Jacobi | Composite), (
            "Trial space must be Jacobi or Composite."
        )
        # The recurrences hold only for trial functions of the family, and with
        # the parameters, that the test functions are derived from. Any other
        # trial space falls back to quadrature.
        orth = u.orthogonal
        if (
            type(orth) is not type(self.orthogonal)
            or orth.parameters != self.orthogonal.parameters
        ):
            return None

        def Bkl(k: int, l: int, V: Jacobi | Composite) -> DiaMatrix:
            B = V.orthogonal.B(V.N + 2 * (k - l))
            BN = B.power(k - l).crop(V.N + k - l, V.N)
            DI = diags([jnp.array([1.0])], offsets=(k,), shape=(V.N, V.N + k - l))
            return DI @ BN  # (N, N)

        def Akq(k: int, q: int, V: Jacobi | Composite) -> DiaMatrix:
            return V.orthogonal.A_(k=k, N=V.N + 2 * q).power(q)  # (N+2q, N+2q)

        k = self.order
        z: DiaMatrix | Matrix | None = None
        if j <= k and q == 0:
            B: DiaMatrix = Bkl(k, j, u).crop(self.num_dofs, u.N)
            z = B @ u.ST if isinstance(u, Composite) else B

        elif j <= k and q > 0:
            A: DiaMatrix = Akq(k, q, u).crop(self.num_dofs, u.N)  # (M, N)
            B: DiaMatrix = Bkl(k, j, u)  # (N, N)
            z = A @ B @ u.ST if isinstance(u, Composite) else A @ B

        if z is None:
            return None

        # Diagonal scaling of test functions.
        if self.scaling != sp.S.One:
            from jaxfun.utils import lambdify

            assert len(self.scaling.free_symbols) == 1, (
                "Scaling must have exactly one free symbol."
            )  # noqa: E501
            m = self.scaling.free_symbols.pop()
            scaling = diags(
                [lambdify(m, 1 / self.scaling)(jnp.arange(z.shape[0]))],
                offsets=(0,),
                shape=(z.shape[0], z.shape[0]),
            )
            return scaling @ z
        return z


class GalerkinRecombined(_TestSpace, Composite):
    r"""Galerkin test functions recombined for sparsity of operators.

    Create with `V.get_testspace("GR")`, where `V` is a trial space.

    The returned test basis is almost identical to Petrov-Galerkin [2], and
    only the last `order` (number of derivatives in problem) test functions
    are different. The last `order` test functions of [2] lie outside the
    polynomial space of the trial functions, so they are here replaced by the
    Galerkin trial basis functions. This makes the test space Galerkin, since
    the other (PG) test functions are recombinations of the trial basis
    functions.

    For example, the Chebyshev Dirichlet basis functions are
    `\phi_k = T_k - T_{k+2}`, k = 0, 1, ..., N-3. Testing with `\phi_k` itself
    gives a dense (upper triangular) stiffness matrix [1], but testing with the
    recombination `\psi_k = \phi_k - (k+1)/(k+3) \phi_{k+2}` makes it banded
    (this recombined `\psi_k` is proportional to (1-x^2)^2 T''_{k+2}, which is
    the test function used in [2]). Since every `\psi_k` is a recombination of
    trial functions, the method is still Galerkin if the last two (which would
    extend beyond T_N) are computed as `\psi_k = \phi_k`. Since the other
    `\psi_k` are the Petrov-Galerkin [2] test functions up to scaling, this
    space reuses the `PGComposite` implementation and its precomputed matrices.

    Note that the recombination is only used to get strictly banded matrices
    without any additional effort or the need for tailored linear algebra
    solvers, like those of Shen [1]. The results of using this recombined basis
    should be identical to using the original Galerkin basis, up to round-off
    error. Also, it is not limited to Dirichlet trial functions.

    The order k of the test functions is the number b of boundary conditions
    of the trial space, as above, unless `V.get_testspace("GR", order=k)` asks
    for another. The first N - 2k Petrov-Galerkin functions lie in the trial
    space when its boundary conditions are on derivatives below k only, and the
    last 2k - b are swapped for the trial functions of the same index, which
    for k = b are the last k. A larger order keeps operators with more
    derivatives banded. An orthogonal trial space (b = 0) tested with order 1,
    as the pressure space is for the divergence of a velocity, has the test
    functions :math:`\psi_k = T_k - T_{k+2}`, k < N - 2, then :math:`T_{N-2}`
    and :math:`T_{N-1}`, for Chebyshev.

    Args:
        pg: The Petrov-Galerkin test space.
        trial: The trial space it tests, a composite or an orthogonal space.
        name: Space name (default "G").
        fun_str: Symbol stem for basis functions.

    References:
        [1] J. Shen, Efficient spectral-Galerkin method II. Direct solvers of
            second- and fourth-order equations using Chebyshev polynomials,
            SIAM J. Sci. Comput. 16 (1995) 74-87. doi:10.1137/0916006
        [2] M. Mortensen, A Generic and Strictly Banded Spectral Petrov-Galerkin
            Method for Differential Equations with Polynomial Coefficients,
            SIAM J. Sci. Comput. 45 (2023) A123-A146. doi:10.1137/22M1492842

    """

    def __init__(
        self,
        pg: PGComposite,
        trial: Composite | Jacobi,
        name: str | None = None,
        fun_str: str | None = None,
    ) -> None:
        # PG's unscaled stencil: its scaling, if any, is applied below to all
        # rows. Only the replaced rows and the two main diagonals are read out
        # of the two stencils, so neither is densified.
        S_pg = pg.stencil.matrix(pg.S.shape)
        S_trial = trial.S
        # The span check and the leading-coefficient scaling below both rely on
        # an upper triangular trial stencil.
        if min(S_trial.offsets, default=0) < 0:
            raise ValueError(
                "get_testspace('GR') needs an upper triangular trial stencil, and "
                f"{type(trial).__name__} has diagonals below it; use 'G' or 'PG'"
            )
        assert S_pg.shape[0] == S_trial.shape[0], "test and trial dimensions differ"
        rows = np.asarray(pg._truncated, dtype=int)
        _check_in_span(S_pg, S_trial, rows, pg, trial)
        # Scale each replacement like the PG function it replaces, by matching
        # their leading coefficients, so that all rows of a matrix are of one
        # size and the round-off of the last few is not weighted up by k^q.
        scale = np.asarray(S_pg.diagonal())[rows] / np.asarray(S_trial.diagonal())[rows]
        replacements = np.asarray(S_trial.get_rows(rows)) * scale[:, None]
        overrides = dict(zip(rows.tolist(), replacements, strict=True))
        super().__init__(
            trial.N,
            type(trial.orthogonal),
            trial.bcs or {},
            domain=trial.domain,
            name=name if name is not None else "GR",
            fun_str=fun_str if fun_str is not None else pg.fun_str,
            system=trial.system,
            stencil=pg.stencil.with_overrides(overrides),
            scaling=pg.scaling,
            **trial.orthogonal.parameters,
        )
        self._pg = pg
        self._replaced = rows
        self._replaced_rows = np.asarray(self.S.get_rows(rows))

    def _matrices(
        self, i: int, trial: tuple[OrthogonalSpace, int], q: int = 0
    ) -> DiaMatrix | Matrix | None:
        """Return the PG matrix with the replaced rows tested by trial functions.

        The replaced rows come from the derivative and x-multiplication
        recurrences of the orthogonal basis rather than from quadrature, which
        would lose about N^(2j-1) in accuracy for the j'th derivative.
        """
        # The replaced rows are PG's truncated ones, so PG's own correction of
        # them would be overwritten.
        z = self._pg._recurrence_matrices(i, trial, q)
        if z is None:
            return None
        return _replace_rows(z, self._replaced, self._replaced_rows, self, trial, q)


class Integrated(Composite):
    r"""Integrated basis of an orthogonal space, recombined for sparsity.

    Create with `V.get_integrated(order)`, where `V` is a Jacobi space.

    The basis functions of order q are

    .. math::
        \psi_k = Q_k, \quad k < q, \qquad
        \partial^q \psi_k = Q_{k-q}, \quad k = q, q+1, \ldots, N-1,

    so that :math:`\psi_k`, for k >= q, is a q-fold antiderivative of
    :math:`Q_{k-q}`, a combination of :math:`Q_{k-2q}, \ldots, Q_k` (every
    other one when alpha = beta). They span exactly the orthogonal space,
    :math:`\{Q_0, \ldots, Q_{N-1}\}`, with no boundary conditions: this is
    just another basis of it. For Legendre and order 1, :math:`\psi_1 = L_1`
    and :math:`\psi_k = (L_k - L_{k-2}) / (2k - 1)`, the integrated Legendre
    polynomials of the p-version finite element method [1], there with the end
    functions :math:`(1 \mp x)/2` in place of :math:`L_0, L_1`. For Legendre,
    the functions from k = 2q on vanish at both ends with their first q - 1
    derivatives.

    Every derivative up to order q is a combination of a few orthogonal
    functions, so the matrices :math:`(x^p \psi_l^{(j)}, \psi_k^{(i)})_\omega`
    of a Galerkin method are banded for i, j <= q. That makes the basis suited
    for weak forms with natural boundary conditions, where the integration by
    parts leaves derivatives on both the test and the trial functions. In the
    orthogonal basis those matrices are dense, whatever the test space. Tested
    with the orthogonal functions instead, as `get_testspace` does for every
    kind but Galerkin, the q'th derivative gives the matrix
    :math:`(\partial^q \psi_l, Q_k)_\omega = \|Q_k\|^2 \delta_{k, l-q}`.

    This is the trial-side counterpart of the Petrov-Galerkin test functions
    of `PGComposite`, which have :math:`\partial^q(\omega \phi_k) \propto
    \omega Q_{k+q}` instead.

    Args:
        N: Number of modes, the dimension of the space.
        orthogonal: Underlying orthogonal basis class (e.g. Legendre).
        bcs: Must be empty; the space has no boundary conditions.
        domain: Physical domain (defaults to [-1, 1]).
        name: Space name, by default "I".
        fun_str: Symbol stem for basis functions.
        system: Optional coordinate system.
        stencil: Optional stencil, by default the integrated one.
        scaling: SymPy expression scaling the stencil diagonals.
        order: The number q of integrations, at least 1.
        **kw: Keyword arguments of the orthogonal basis, as for `Composite`.

    Attributes:
        order: The number q of integrations.
        derivative_stencils: Stencils of the derivatives of the basis.

    References:
        [1] B. Szabo and I. Babuska, Finite Element Analysis, Wiley (1991).
    """

    def __init__(
        self,
        N: int,
        orthogonal: type[Jacobi],
        bcs: BoundaryConditions | dict | None = None,
        domain: Domain | None = None,
        name: str = "I",
        fun_str: str = "phi",
        system: CoordSys | None = None,
        stencil: Stencil | dict | None = None,
        scaling: sp.Expr | None = None,
        order: int = 1,
        **kw: Any,
    ) -> None:
        if order < 1:
            raise ValueError(f"The integrated basis has order >= 1, got {order}")
        self.order = order
        super().__init__(
            N,
            orthogonal,
            {} if bcs is None else bcs,
            domain=domain,
            name=name,
            fun_str=fun_str,
            system=system,
            stencil=stencil,
            scaling=scaling,
            **kw,
        )

    @property
    def _space_kwargs(self) -> dict[str, Any]:
        return {"order": self.order}

    def _default_stencil(self) -> Stencil:
        """Return the integrated stencil, from the recurrence Q = B^T Q'."""
        return _integrated_stencil(self.orthogonal, self.order, self.N)

    @functools.cached_property
    def derivative_stencils(self) -> tuple[DiaMatrix, ...]:
        r"""Return stencils of :math:`\psi^{(p)}` for p = 0, 1, ..., q.

        Entry p maps the coefficients of this basis to those of the p'th
        derivative in the orthogonal basis, :math:`\psi_k^{(p)} = \sum_l
        G^{(p)}_{kl} Q_l`, with entry 0 being the basis stencil S itself. Row k
        >= q of entry p is row k - p of the integrated stencil of order q - p,
        and entry q has ones on its q'th subdiagonal.
        """
        shape = self.S.shape
        return (self.S,) + tuple(
            _integrated_stencil(self.orthogonal, self.order, self.N, p)
            .scaled(self.scaling)
            .matrix(shape)
            for p in range(1, self.order + 1)
        )

    def _matrices(
        self, i: int, trial: tuple[OrthogonalSpace, int], q: int = 0
    ) -> DiaMatrix | Matrix | None:
        r"""Return the matrices for derivatives up to the orders.

        .. math::
            (x^q \phi_n^{(j)}, \psi_m^{(i)})_\omega = G^{(i)} D G^{(j)T},

        with :math:`G^{(p)}` the derivative stencils and D the orthogonal
        matrix :math:`(x^q Q_n, Q_m)_\omega`, for i up to the order of this
        space and j up to that of an integrated trial space. With the
        orthogonal space as trial space, the matrix is :math:`G^{(i)} D_j`,
        where :math:`D_j = (x^q Q_n^{(j)}, Q_m)_\omega`, if that one is known.
        Other matrices are left to quadrature.

        Args:
            i: Derivative order for test function.
            trial: Tuple (u, j) with trial space u and derivative order j.
            q: polynomial order for scaling.
        """
        u, j = trial
        if (
            i > self.order
            or u.N != self.N
            or type(u.orthogonal) is not type(self.orthogonal)
            or u.orthogonal.parameters != self.orthogonal.parameters
        ):
            return None
        Gu = None
        if isinstance(u, Integrated):
            if j > u.order:
                return None
            Gu, j = u.derivative_stencils[j], 0
        elif u.orthogonal is not u:
            return None
        D = self.orthogonal._matrices(0, (u.orthogonal, j), q=q)
        if D is None:
            return None
        z = self.derivative_stencils[i] @ D
        return z if Gu is None else z @ Gu.T


def _generic(e: Any) -> sp.Expr:
    """Return the last branch of a piecewise expression, the one for all n.

    The recurrences single out their lowest modes with `Piecewise`, which the
    rows computed from the recurrence itself take care of instead.
    """
    e = sp.piecewise_fold(sp.sympify(e))
    return e.args[-1][0] if isinstance(e, sp.Piecewise) else e


@functools.cache
def _integrated_rule(
    family: type[Jacobi], parameters: tuple[tuple[str, Any], ...], q: int
) -> dict[int, sp.Expr]:
    """Return the rule of the integrated stencil of order q >= 1.

    Row k is the q-fold antiderivative of Q_{k-q}: the antiderivative of row
    k - 1 of order q - 1, where the antiderivative of Q_m is sum_i b(i, m) Q_i
    by the recurrence Q = B^T Q'. The rule is that of large k;
    `_integrated_stencil` computes the lowest rows from the recurrence.
    """
    Q = family(0, **dict(parameters))
    # The antiderivative of Q_m is sum_d steps[d](m) Q_{m+1+d}
    steps: dict[int, Callable[[Any], Any]] = {
        -2: lambda m: Q.b(m - 1, m),
        0: lambda m: Q.b(m + 1, m),
    }
    if Q.alpha != Q.beta:
        steps[-1] = lambda m: Q.b(m, m)
    rule: dict[int, sp.Expr] = {0: sp.S.One}
    for _ in range(q):
        new: dict[int, sp.Expr] = {}
        for o, c in rule.items():
            m = n - 1 + o  # the mode of row n - 1 at shift o
            for d, b in steps.items():
                term = c.subs(n, n - 1) * _generic(b(m))
                new[o + d] = new.get(o + d, sp.S.Zero) + term
        rule = new
    return {o: sp.factor(sp.gammasimp(c)) for o, c in sorted(rule.items())}


def _integrated_stencil(orth: Jacobi, q: int, N: int, p: int = 0) -> Stencil:
    """Return the stencil of the p'th derivative of the integrated basis of
    order q, p <= q, with N functions.

    Rows k >= q are row k - p of the integrated stencil of order q - p. The
    rule is that of large k, so the rows through 2q, whose recurrence touches
    the lowest modes, and any other row where the rule is not finite, are
    computed from the recurrence.
    """
    if q > p:
        rule = _integrated_rule(type(orth), tuple(orth.parameters.items()), q - p)
        rule = {o - p: c.subs(n, n - p) for o, c in rule.items()}
    else:
        rule = {-p: sp.S.One}
    rows = set(range(min(N, 2 * q + 1)))
    rows.update(Stencil(rule).singular_rows((N, N)))
    # B[i, m] = b(i, m), so B maps the coefficients of a series to those of an
    # antiderivative. The highest mode, k - p, stays below N.
    B = np.asarray(orth.B(N).todense())
    overrides = {}
    for k in sorted(rows):
        if k < q:  # Q_k itself
            c = jnp.zeros(N).at[k].set(1.0)
            overrides[k] = np.asarray(orth.derivative_coeffs(c, p) if p else c)
            continue
        c = np.zeros(N)
        c[k - q] = 1.0
        for _ in range(q - p):  # d^p of the q-fold antiderivative
            c = B @ c
        overrides[k] = c
    return Stencil(rule, overrides)


class TauRecombined(_TestSpace, Composite):
    r"""Petrov-Galerkin or Galerkin test functions recombined to give a tau method.

    Create with `V.get_testspace("tau", tau_basis=...)`, where `V` is a
    Chebyshev or Legendre trial space with boundary conditions. `tau_basis`
    lists the tau polynomials, one per boundary condition, as pairs `(S, k)`:
    mode `k`, counted from the end if negative, of the orthogonal space `S(N)`,
    where N is the size of the orthogonal space of `V`. `S` is a class of
    orthogonal spaces, such as `ChebyshevU`, or a callable that builds one from
    N, such as `functools.partial(Ultraspherical, lambda_=2)`, so the same
    `tau_basis` serves any N. Without it, the tau polynomials are the last modes of the
    orthogonal space of `V`, which is Lanczos' method: `V.get_testspace("tau")`.

    A tau method solves

    .. math::

        L u_N = f_N + \sum_t \tau_t X_t

    with the boundary conditions, for the N coefficients of :math:`u_N` and
    one unknown :math:`\tau_t` per tau polynomial :math:`X_t`, each of degree
    less than N. That is the same as testing with the polynomials of degree
    less than N that are orthogonal to every :math:`X_t` in the inner product
    of the trial space. This space is a basis of those made of the
    Petrov-Galerkin test functions :math:`\psi_k`, or for Legendre of the
    Galerkin ones, which give it the sparser matrices. The few of the last ones
    that have to change are recombined with the next functions of the same
    kind and truncated to N modes, which keeps their banded matrices.

    For two boundary conditions in Chebyshev polynomials, with `T`, `U` and
    `C2` the spaces `Chebyshev`, `ChebyshevU` and
    `partial(Ultraspherical, lambda_=2)` of the Chebyshev polynomials of the
    first and second kind and of the Gegenbauer polynomials :math:`C^{(2)}_k`:

    ==========================  ==============================================
    tau_basis                   test functions
    ==========================  ==============================================
    `[(T, -1), (T, -2)]`        all truncated to N - 2 modes (Lanczos' method)
    `[(C2, -1), (C2, -2)]`      the Petrov-Galerkin functions
    `[(U, -1), (C2, -2)]`       :math:`\psi_{N-3} \to \phi_{N-3}`
    `[(U, -1), (U, -2)]`        :math:`\psi_{N-4}, \psi_{N-3} \to
                                \phi_{N-4}, \phi_{N-3}`
    `[(C2, -1), (U, -2)]`       :math:`\psi_{N-4} \to \phi_{N-4}`
    ==========================  ==============================================

    with :math:`\phi_k \propto T_k - T_{k+2}`. The fourth is the Galerkin method
    for a Dirichlet trial space.

    Args:
        base: The test space recombined, Petrov-Galerkin or Galerkin.
        trial: The trial space it tests.
        tau_basis: The tau polynomials, as pairs `(S, k)` of a class of
            orthogonal spaces, or a callable that builds one from its size, and
            one of its modes. Defaults to the last modes of the orthogonal
            space of `trial`, one per boundary condition.
        name: Space name.
        fun_str: Symbol stem for basis functions.

    Note:
        For m boundary conditions, Lanczos' method tests with the first N - m
        orthogonal polynomials, :math:`T_0, \ldots, T_{N-m-1}` for Chebyshev.
        The default test functions are a recombination of these, which only
        serves to make the matrices sparse. Recombination changes the basis of
        the test space, not the space, so the default is exactly Lanczos'
        method.

        The tau method with `[(U, -1), (U, -2)]` is the Galerkin method only
        for Dirichlet conditions, where its test space spans the trial space.
        For Neumann conditions, the tau polynomials of the Galerkin method are
        combinations of several modes, which `tau_basis` does not take.

        For a Legendre trial space with the a conditions
        :math:`u = u' = \ldots = u^{(a-1)} = 0` at x = -1 and the b like them
        at x = 1, the Galerkin method is the tau method with the last a + b
        modes of
        `Jacobi(N, alpha=b, beta=a)`, for a = b = 1 those of
        `Ultraspherical(N, lambda_=3/2)`, the derivatives of the Legendre
        polynomials. They leave every Galerkin test function unchanged.

        For a Chebyshev trial space with m boundary conditions of any kind,
        the Petrov-Galerkin method, `V.get_testspace("PG")`, is the tau method
        with :math:`C^{(m)}_{N-1}, \ldots, C^{(m)}_{N-m}`. When m is also the
        order of the equation, this is the ultraspherical method of Olver and
        Townsend [1] for linear equations with polynomial coefficients, given
        the same approximation of the right-hand side.

    References:
        [1] S. Olver and A. Townsend, A Fast and Well-Conditioned Spectral
            Method, SIAM Rev. 55 (2013) 462-489. doi:10.1137/120865458
    """

    def __init__(
        self,
        base: Composite,
        trial: Composite,
        tau_basis: TauBasis | None = None,
        name: str | None = None,
        fun_str: str | None = None,
    ) -> None:
        orth = trial.orthogonal
        m = trial.bcs.num_bcs()
        if tau_basis is None:
            modes = [(orth, -k) for k in range(1, m + 1)]
        else:
            modes = [(S(orth.N), k) for S, k in tau_basis]
        if len(modes) != m:
            raise ValueError(
                f"Got {len(modes)} tau polynomials for {m} boundary "
                "conditions; there must be one per condition."
            )
        X = np.array([_coefficients_in(orth, S, k) for S, k in modes])
        rows = _tau_rows(base, orth, X)
        super().__init__(
            trial.N,
            type(orth),
            trial.bcs,
            domain=trial.domain,
            name=name if name is not None else "TAU",
            fun_str=fun_str if fun_str is not None else base.fun_str,
            system=trial.system,
            stencil=base.stencil.with_overrides(rows),
            scaling=base.scaling,
            **orth.parameters,
        )
        self._base = base
        self._replaced = np.array(sorted(rows), dtype=int)

    def _matrices(
        self, i: int, trial: tuple[OrthogonalSpace, int], q: int = 0
    ) -> DiaMatrix | Matrix | None:
        """Return the matrix of the base test space with the replaced rows
        recomputed.

        The replaced rows come from the recurrences of the orthogonal basis, as
        for `GalerkinRecombined`.
        """
        if i != 0:  # the replaced rows are computed for the test functions only
            return None
        z = self._base._matrices(i, trial, q)
        if z is None or len(self._replaced) == 0:
            return z
        rows = np.asarray(self.S.get_rows(self._replaced))
        return _replace_rows(z, self._replaced, rows, self, trial, q)


def _coefficients_in(orth: OrthogonalSpace, S: OrthogonalSpace, k: int) -> np.ndarray:
    """Return mode `k` of `S` as coefficients of `orth`, in reference coordinates."""
    if not -S.N <= k < orth.N:
        raise ValueError(
            f"Mode {k} of {S.name} is not a polynomial of degree less than "
            f"{orth.N}, as a tau polynomial must be."
        )
    k = range(S.N)[k]
    X = orth.quad_points_and_weights()[0]
    return np.asarray(orth.forward(S.eval_basis_functions(X)[:, k]), dtype=float)


def _tau_rows(
    base: Composite, orth: OrthogonalSpace, X: np.ndarray
) -> dict[int, np.ndarray]:
    """Return the rows of `base` that the tau polynomials `X` change, and to what.

    The test functions of `base` extended to N rows, psi_0, ..., psi_{N-1},
    determine every polynomial of degree less than N through its inner
    products with them. Testing the tau equation with all N and eliminating
    the taus from the last m rows, one per tau polynomial, leaves N - m test
    functions psi_k + sum_j g_kj psi_j, j = N - m, ..., N - 1. Only their first
    N modes matter, since the residual has degree less than N.

    Args:
        base: The test space recombined, of N - m functions.
        orth: The orthogonal space of the trial space.
        X: The tau polynomials as coefficients of `orth`, shape (m, N).

    Returns:
        The changed rows, unscaled, by index, as coefficients of `orth`.
    """
    N, m = orth.N, len(X)
    psi = base.stencil.matrix((N, N)).todense()
    tol = np.sqrt(np.finfo(psi.dtype).eps)
    psi = np.array(psi, dtype=float)
    P = (psi * np.asarray(orth.norm_squared(), dtype=float)) @ X.T
    top = np.arange(N - m, N)
    # The tau polynomials' normalisations are arbitrary and leave G unchanged;
    # scaling them out keeps the rank test from depending on them. Over all of
    # P, not only the top rows: there a column may be round-off only, which
    # must not be scaled up.
    column_scale = np.abs(P).max(axis=0)
    P /= np.where(column_scale > 0, column_scale, 1.0)[None, :]
    if np.linalg.matrix_rank(P[top], tol=tol * np.abs(P[top]).max()) < m:
        raise ValueError(
            "The tau polynomials leave the tau method undetermined: their "
            f"components along the last {m} modes are dependent."
        )
    G = np.eye(N) - P @ np.linalg.solve(P[top], np.eye(N)[top])
    rows, kept = (G @ psi)[: N - m], psi[: N - m]
    # Rows changed by round-off only keep their base function exactly.
    scale = np.abs(kept).max(axis=1, keepdims=True)
    changed = np.flatnonzero(np.abs(rows - kept).max(axis=1) > tol * scale[:, 0])
    rows[np.abs(rows) < tol * scale] = 0
    return {int(k): rows[k] for k in changed}


def _dia_with_rows(z: DiaMatrix, rows: dict[int, np.ndarray]) -> DiaMatrix:
    """Return `z` with each row in `rows` replaced by the coefficients given.

    The replacements go onto the diagonals their own entries fall on, so the
    result stays in diagonal storage and nothing of size (n, m) is built. Only
    the diagonals that end up empty are dropped, so a row far larger than the
    rest -- as the replaced rows of `GalerkinRecombined` are -- never prunes
    the others away.
    """
    n_, m = z.shape
    data_z = np.asarray(z.data)
    if not rows:
        return z
    extra: set[int] = set()
    for i, r in rows.items():
        k = np.flatnonzero(r) - i
        extra.update(k[(k > -n_) & (k < m)].tolist())
    offsets = tuple(sorted(set(z.offsets) | extra))
    if not offsets:
        return DiaMatrix(
            data=jnp.zeros((0, m), dtype=z.data.dtype), offsets=(), shape=z.shape
        )
    # Offset k is stored in row `pos[k - base]`, with `base` the lowest offset.
    base = offsets[0]
    pos = np.zeros(offsets[-1] - base + 1, dtype=int)
    pos[np.asarray(offsets, dtype=int) - base] = np.arange(len(offsets))
    dtype = np.result_type(data_z.dtype, *(np.asarray(r).dtype for r in rows.values()))
    data = np.zeros((len(offsets), m), dtype=dtype)
    for p, k in enumerate(z.offsets):
        data[pos[k - base]] = data_z[p]
    replaced = np.fromiter(rows, dtype=int, count=len(rows))
    for p, k in enumerate(offsets):
        c = replaced + k
        data[p, c[(c >= 0) & (c < m)]] = 0
    for i, r in rows.items():
        c = np.flatnonzero(r)
        c = c[(c - i > -n_) & (c - i < m)]
        data[pos[c - i - base], c] = np.asarray(r)[c]
    keep = np.flatnonzero(np.any(data != 0, axis=1))
    offsets = tuple(offsets[p] for p in keep)
    if offsets == (0,) and n_ == m:
        return DiagonalMatrix(jnp.asarray(data[keep][0]))
    return DiaMatrix(data=jnp.asarray(data[keep]), offsets=offsets, shape=z.shape)


def _band_strip(A: DiaMatrix, i: np.ndarray, p: np.ndarray, w: np.ndarray):
    """Return the entries A[i + p, i + w] of a banded matrix, as (len(i),
    len(p), len(w)); entries outside the matrix or off its diagonals are 0."""
    n_, m = A.shape
    data = np.asarray(A.data)
    if data.shape[0] == 0:
        return np.zeros((len(i), len(p), len(w)), dtype=data.dtype)
    offs = np.asarray(A.offsets, dtype=int)
    pos = np.full(offs.max() - offs.min() + 1, -1, dtype=int)
    pos[offs - offs.min()] = np.arange(len(offs))
    rows = i[:, None, None] + p[None, :, None]
    cols = i[:, None, None] + w[None, None, :]
    k = (w[None, :] - p[:, None])[None] - offs.min()
    ok = (rows >= 0) & (rows < n_) & (cols >= 0) & (cols < m)
    ok = ok & (k >= 0) & (k < len(pos))
    d = pos[np.where(ok, k, 0)]
    ok = ok & (d >= 0)
    return np.where(ok, data[np.where(ok, d, 0), np.where(ok, cols, 0)], 0)


def _replace_rows(
    z: DiaMatrix | Matrix,
    replaced: np.ndarray,
    rows: np.ndarray,
    test: Composite,
    trial: tuple[OrthogonalSpace, int],
    q: int,
) -> DiaMatrix:
    """Return `z` with rows `replaced` tested by the functions with coefficients
    `rows` in `test.orthogonal`, from the orthogonal recurrences."""
    z = z if isinstance(z, DiaMatrix) else z.tosparse(tol=0)
    if len(replaced) == 0:
        return z
    u, j = trial
    uo = u.orthogonal
    # (x^q T_m^{(j)}, T_p)_w for the replaced rows' modes p and the trial
    # modes m. Only trial modes from q below the lowest replaced one up can
    # reach those rows, and a narrow trial space (a boundary lifting) may
    # have none.
    lo = max(int(rows.nonzero()[1].min()) - q, 0)
    tested = np.zeros((len(replaced), uo.N))
    if lo < uo.N:
        modes = jnp.arange(lo, uo.N)
        unit = lambda m: jnp.zeros(uo.N).at[m].set(1.0)  # noqa: E731
        derivative = jax.vmap(lambda m: uo.derivative_coeffs(unit(m), j))
        # One jit compiles once; eager vmap compiles every primitive.
        D = np.asarray(jax.jit(derivative)(modes))
        if q > 0:
            # x Q = A^T Q, so x maps coefficients c to A c. Room for q more
            # modes keeps the truncation of A out of the product.
            A = cast(Jacobi, uo).A(uo.N + q).power(q)
            D = np.asarray(A.T.rmatvec(jnp.asarray(np.pad(D, ((0, 0), (0, q))))))
        k = min(D.shape[1], test.N)
        h = np.asarray(test.orthogonal.norm_squared())[:k]
        # Only the modes from `lo` up contribute, so the (test.N, uo.N) matrix
        # of the inner products is used as the (test.N, uo.N - lo) strip it is.
        tested[:, lo:] = (np.asarray(rows)[:, :k] * h[None, :]) @ D[:, :k].T
    if isinstance(u, Composite):
        tested = np.asarray(u.ST.rmatvec(jnp.asarray(tested)))
    return _dia_with_rows(z, {int(i): tested[p] for p, i in enumerate(replaced)})


def _check_in_span(
    S_pg: DiaMatrix,
    S_trial: DiaMatrix,
    replaced: np.ndarray,
    pg: PGComposite,
    trial: Composite | Jacobi,
) -> None:
    """Raise unless the kept PG rows lie in the span of the trial stencil.

    The PG test functions vanish together with their first `order` - 1
    derivatives at both ends, so they satisfy any trial conditions on lower
    derivatives -- Dirichlet, Neumann, mixed or Robin for order 2 -- but not,
    for instance, a single Neumann condition, which gets order 1.

    Both stencils are upper triangular and banded, so a PG row i that lies in
    the span uses only trial functions i, ..., i + s, where s is the widest
    shift of the PG stencil: the earlier ones would have to carry the columns
    before i, where the row is zero, and a later one is ruled out by the
    column where it first appears. The columns the s + 1 candidates cover thus
    fix their coefficients by a triangular solve of that size, and the rest of
    the row, out to i + s + t for the trial stencil's widest shift t, is the
    residual. Each row is its own small solve, which keeps the check banded
    rather than inverting the whole stencil.
    """
    M = S_trial.shape[0]
    s = max(S_pg.offsets, default=0)
    t = max(S_trial.offsets, default=0)
    i = np.setdiff1d(np.arange(S_pg.shape[0]), replaced)
    a = np.arange(s + 1)
    w = np.arange(s + t + 1)
    B = _band_strip(S_trial, i, a, w)  # (rows, s + 1, s + t + 1)
    rows = _band_strip(S_pg, i, np.zeros(1, dtype=int), w)[:, 0, :]
    # The last rows run out of trial functions before s + 1 of them: pin the
    # coefficients that do not exist to zero, which keeps the block square.
    free = (i[:, None] + a[None, :]) < M
    block = np.where(free[:, None, :], B[:, :, : s + 1], np.eye(s + 1)[None])
    y = np.where(free, rows[:, : s + 1], 0)
    coef = np.linalg.solve(block.transpose(0, 2, 1), y[..., None])[..., 0]
    scale = np.abs(rows).max(axis=1)
    err = np.abs(rows - np.einsum("ra,raw->rw", coef, B)).max(axis=1) / np.where(
        scale > 0, scale, 1
    )
    if np.any(err > np.sqrt(np.finfo(rows.dtype).eps)):
        raise ValueError(
            f"the {type(pg).__name__} test functions do not satisfy the boundary "
            f"conditions {dict(trial.bcs or {})} of the trial space, so recombining "
            "them is not Galerkin; use get_testspace('PG') instead"
        )


_NO_MESH = jax.sharding.AbstractMesh((), ())


def _factorized(build: Callable[[], DiaMatrix]) -> DiaMatrix:
    """Return `build()` with its LU factors cached on it.

    Only the transforms need these matrices, so a space builds them on first
    use, which may come inside `jit` or a `shard_map`. They are evaluated
    eagerly, so that no tracer is cached, and outside any mesh: arrays made
    inside a `shard_map` keep its manual axes and clash with sharded arrays
    later.
    """
    with jax.sharding.use_abstract_mesh(_NO_MESH), jax.ensure_compile_time_eval():
        A = build()
        A.lu_factor()
    return A


def get_stencil_matrix(bcs: BoundaryConditions, orthogonal: Jacobi) -> dict:
    """Derive symbolic stencil mapping orthogonal -> constrained basis.

    For BC set, solve linear relations among boundary traces of shifted
    orthogonal functions to express ψ_i = Σ d_k P_{i+k}. Returns dict
    {shift: sympy_expression}. Special-cases some frequent BC patterns.

    Args:
        bcs: BoundaryConditions object.
        orthogonal: Underlying orthogonal basis instance (Jacobi derived).

    Returns:
        Dictionary shift -> SymPy expression (d_shift).

    Example:
        Neumann Chebyshev:
            ψ_i = T_i - i^2/(i^2+4i+4) T_{i+2}
    """
    from .Chebyshev import Chebyshev
    from .Legendre import Legendre

    if "".join(bcs.orderednames()) == "LDRD" and isinstance(
        orthogonal, Chebyshev | Legendre
    ):
        return {0: 1, 2: -1}
    if "".join(bcs.orderednames()) == "LDLNRDRN":
        if isinstance(orthogonal, Legendre):
            return {
                0: 1,
                2: 2 * (-2 * n - 5) / (2 * n + 7),
                4: (2 * n + 3) / (2 * n + 7),
            }
        elif isinstance(orthogonal, Chebyshev):
            return {0: 1, 2: 2 * (-n - 2) / (n + 3), 4: (n + 1) / (n + 3)}

    def simplify(expr: sp.Expr) -> sp.Expr:
        # The traces are ratios of Gamma functions; this does what `sp.simplify`
        # does with them, but several times faster.
        return sp.factor(sp.gammasimp(expr))

    traces = _bc_traces(bcs, orthogonal)
    shifts = range(1, 1 + len(traces))
    A = sp.Matrix([[simplify(g(n + j)) for j in shifts] for g in traces])
    b = sp.Matrix([-simplify(g(n)) for g in traces])
    M = A.solve(b).applyfunc(simplify)
    d = {0: 1}
    for i, s in enumerate(M):
        if s != 0:
            d[i + 1] = s
    return d


def _bc_traces(bcs: BoundaryConditions, orthogonal: Jacobi) -> list[Callable]:
    """Return, per boundary condition, its value on orthogonal function j."""
    bc = {"D": 0, "N": 1, "N2": 2, "N3": 3, "N4": 4}
    lr = {"L": 0, "R": 1}
    lra = {"L": "left", "R": "right"}
    traces: list[Callable] = []
    for key in bcs.orderednames():
        k, v = key[0], key[1:]
        if v in "WR":  # Robin conditions
            k0 = 0 if v == "R" else 1
            alfa = bcs[lra[k]][v][0]
            f0 = orthogonal.bnd_values(k=k0)[lr[k]]
            f1 = orthogonal.bnd_values(k=k0 + 1)[lr[k]]
            traces.append(lambda j, f0=f0, f1=f1, a=alfa: f0(j) + a * f1(j))
        else:
            traces.append(orthogonal.bnd_values(k=bc[v])[lr[k]])
    return traces


def _resolve_row(i: int, bcs: BoundaryConditions, orthogonal: Jacobi) -> np.ndarray:
    """Return basis function i where the stencil rule is singular.

    The rule meets the conditions with the next few orthogonal functions, and
    fails where those cannot: for instance where one of them satisfies a Robin
    condition by itself, as T_1 does u(-1) + u'(-1) = 0. Take the first set of
    later functions that can, which gives this row one wider shift.
    """
    traces = _bc_traces(bcs, orthogonal)
    N = orthogonal.N
    b = np.array([-float(g(i)) for g in traces])
    for last in range(len(traces) + 1, N - i):
        for shifts in itertools.combinations(range(1, last), len(traces) - 1):
            J = np.array([*shifts, last])
            T = np.array([[float(g(i + j)) for j in J] for g in traces])
            if np.linalg.cond(T) < 1e12:
                row = np.zeros(N)
                row[i] = 1.0
                row[i + J] = np.linalg.solve(T, b)
                return row
    raise ValueError(f"no basis function {i} satisfies the conditions {dict(bcs)}")


def get_bc_basis(bcs: BoundaryConditions, orthogonal: Jacobi) -> sp.Matrix:
    """Return lifting basis satisfying boundary conditions exactly.

    Constructs a matrix S whose rows span functions meeting bcs. The
    method searches for a starting index producing invertible boundary
    evaluation matrix, then solves for canonical columns.

    Args:
        bcs: BoundaryConditions dictionary or raw dict.
        orthogonal: Underlying orthogonal family instance.

    Returns:
        SymPy Matrix of shape (num_bcs, K) giving expansion coefficients.
    """
    from sympy.matrices.common import NonInvertibleMatrixError

    bcs = BoundaryConditions(bcs)

    def _computematrix(first) -> sp.Matrix:
        bc = {"D": 0, "N": 1, "N2": 2, "N3": 3, "N4": 4}
        lr = {"L": 0, "R": 1}
        lra = {"L": "left", "R": "right"}
        s = []
        for key in bcs.orderednames():
            k, v = key[0], key[1:]
            if v in "WR":
                k0 = 0 if v == "R" else 1
                alfa = bcs[lra[k]][v][0]
                f = [
                    orthogonal.bnd_values(k=k0)[lr[k]],
                    orthogonal.bnd_values(k=k0 + 1)[lr[k]],
                ]
                s.append(
                    [
                        sp.simplify(f[0](j) + alfa * f[1](j))
                        for j in range(first, first + bcs.num_bcs())
                    ]
                )
            else:
                f = orthogonal.bnd_values(k=bc[v])[lr[k]]
                s.append(
                    [sp.simplify(f(j)) for j in range(first, first + bcs.num_bcs())]
                )

        A = sp.Matrix(s)
        s = sp.simplify(A.solve(sp.eye(bcs.num_bcs())).T)
        return s

    first_basis = bcs.num_derivatives()
    first = 0
    s = None
    for first in range(first_basis + 2):
        try:
            s = _computematrix(first)
            break
        except NonInvertibleMatrixError:
            continue

    sol = sp.Matrix(np.zeros((bcs.num_bcs(), first + bcs.num_bcs())))
    sol[:, first:] = s
    return sol
