"""Factory for constructing (possibly constrained) 1D Galerkin function spaces.

High-level helper that:
  * Builds a pure orthogonal / polynomial space when no boundary conditions
    (bcs) are supplied.
  * Applies (homogeneous) boundary conditions by creating a Composite space
    whose basis satisfies the constraints.
  * For inhomogeneous boundary data returns a DirectSum of:
        Composite (homogeneous constrained space)
        +
        BCGeneric (boundary lifting space providing fixed values)

This keeps the user-facing API minimal: specify N, the base space class
(e.g. Chebyshev, Legendre, Jacobi, Fourier), and an optional
boundary condition dictionary.

Boundary condition dictionary format (keys 'left' / 'right'):
    {
      "left":  {"D": 0, "N": 1},
      "right": {"D": 0}
    }
Keys like "D", "N", "N2", "R", "W" correspond to Dirichlet, Neuman with first/second
derivatives, Robin, weighted, etc., as interpreted by BoundaryConditions.
"""

import operator
from typing import overload

from jaxfun.coordinates import CoordSys
from jaxfun.utils.common import Domain, FloatLike

from .composite import (
    BCGeneric,
    BoundaryConditions,
    Composite,
    DirectSum,
)
from .Jacobi import Jacobi
from .orthogonal import OrthogonalSpace


@overload
def FunctionSpace[T: OrthogonalSpace](
    N: int,
    space: type[T],
    bcs: None = None,
    domain: Domain | tuple[FloatLike, FloatLike] | None = None,
    system: CoordSys | None = None,
    name: str | None = None,
    fun_str: str | None = None,
    fun_str_b: str | None = None,
    **kw,
) -> T: ...
@overload
def FunctionSpace(
    N: int,
    space: type[OrthogonalSpace],
    bcs: BoundaryConditions | dict,
    domain: Domain | tuple[FloatLike, FloatLike] | None = None,
    system: CoordSys | None = None,
    name: str | None = None,
    fun_str: str | None = None,
    fun_str_b: str | None = None,
    **kw,
) -> DirectSum | Composite: ...
def FunctionSpace(
    N: int,
    space: type[OrthogonalSpace],
    bcs: BoundaryConditions | dict | None = None,
    domain: Domain | tuple[FloatLike, FloatLike] | None = None,
    system: CoordSys | None = None,
    name: str | None = None,
    fun_str: str | None = None,
    fun_str_b: str | None = None,
    **kw,
) -> OrthogonalSpace | DirectSum | Composite:
    """Return a (possibly boundary-constrained) function space instance.

    If bcs is None:
        Returns an unconstrained instance of the provided base `space`
        class (e.g. Chebyshev(N), Legendre(N), etc.).

    If bcs is provided (dict or BoundaryConditions):
        1. Wrap into BoundaryConditions.
        2. Build homogeneous Composite space C (basis satisfies BCs with
           zero boundary values).
        3. If BCs are homogeneous, return C.
        4. Else build BCGeneric lifting space B (encodes inhomogeneous
           boundary values) and return DirectSum(C, B).

    Args:
        N: Number of modes (polynomials) or base functions (unconstrained).
        space: Base orthogonal / spectral space class (callable) or already
            constructed BaseSpace subclass. If space is a Composite class,
            the returned space will be an instance of that class, and bcs will
            be ignored (since the Composite class is assumed to already encode
            any desired boundary conditions).
        bcs: BoundaryConditions instance or raw dict specifying left/right
            boundary constraints. See module docstring for format.
        domain: Physical Domain (maps to reference domain internally).
        system: Optional CoordSys for curvilinear mappings.
        name: Name of the resulting space. With inhomogeneous boundary
            conditions it names the direct sum, whose summands are named
            `name_0` (homogeneous) and `name_b` (lifting).
        fun_str: Basis function symbol stem.
        fun_str_b: Basis function symbol stem of the lifting (default "B"),
            used only with inhomogeneous boundary conditions.
        **kw: Extra keyword arguments forwarded to the base `space`
            constructor (e.g. alpha/beta for Jacobi, lambda_/normalization for
            Ultraspherical) or, with bcs, to the composite (scaling, stencil).

    Returns:
        BaseSpace | Composite | DirectSum:
            - BaseSpace (unconstrained) if bcs is None
            - Composite (homogeneous constrained) if BCs homogeneous
            - DirectSum(Composite, BCGeneric) if BCs inhomogeneous

    Examples:
        Homogeneous Dirichlet:
            V = FunctionSpace(32, Chebyshev, bcs={'left': {'D': 0},
                                                  'right': {'D': 0}})
        Inhomogeneous Dirichlet:
            V = FunctionSpace(32, Chebyshev, bcs={'left': {'D': 1},
                                                  'right': {'D': 0}})

        No boundary conditions:
            V = FunctionSpace(32, Chebyshev)
    """
    from jaxfun.galerkin.Legendre import Legendre, LGComposite

    N = operator.index(N)
    if domain is None or isinstance(domain, Domain):
        domain = domain
    else:
        domain = Domain(float(domain[0]), float(domain[1]))

    if name is not None:
        kw.update(name=name)
    if fun_str is not None:
        kw.update(fun_str=fun_str)

    if bcs is not None:
        bcs = BoundaryConditions(bcs, domain=domain)
        assert issubclass(space, Jacobi)

        compspace = LGComposite if issubclass(space, Legendre) else Composite
        C = compspace(
            N,
            space,
            bcs=bcs.get_homogeneous(),
            domain=domain,
            system=system,
            **kw,
        )

        if bcs.is_homogeneous():
            return C
        kwb = {}
        if fun_str_b is not None:
            kwb["fun_str"] = fun_str_b
        kwb.update(C.orthogonal.parameters)

        B = BCGeneric(
            space,
            bcs=bcs,
            domain=domain,
            system=system,
            num_quad_points=N,
            **kwb,
        )
        name = C.name
        C.name = name + "_0"
        B.name = name + "_b"
        return DirectSum(C, B, name=name)

    return space(N, domain=domain, system=system, **kw)
