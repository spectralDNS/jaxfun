"""Utilities for splitting Galerkin weak forms into linear / bilinear parts.

The functions traverse SymPy expressions composed of:
  * Test / trial basis Functions (argument attribute ArgumentTag.{TEST,TRIAL})
  * JAX-backed symbolic wrappers (JAXFunction, Jaxc)
  * AppliedUndef Sympy Functions
  * Derivatives, sums, products, numeric coefficients

They identify:
  - Basis function structure (test / trial presence)
  - Coefficient factors (scalars, arrays, JAXFunction references)
  - Separable variable factors (multivariate vs separated)

Main entry points:
  get_basisfunctions(expr) -> locate test / trial functions
  split_coeff(expr)        -> split bilinear/linear coefficient (for bilinear forms)
  split(form_expr)         -> decompose full weak form into grouped terms
"""

from collections.abc import Mapping
from typing import Protocol, TypeGuard

import sympy as sp
from sympy.core.function import AppliedUndef

from jaxfun.coordinates import (
    BaseTime,
    CoordSys,
    NormalComponent,
    _is_tensorlike,
    _is_vectorlike,
    get_system as get_system,
)
from jaxfun.typing import (
    CoeffDict,
    FunctionSpaceType,
    InnerResultDict,
    LinearCoeffDict,
    ResultDict,
    TestSpaceType,
)

from .arguments import (
    ArgumentTag,
    Jaxc,
    JAXFunction,
    TestFunction,
    TrialFunction,
    get_arg,
)


class _HasTestSpace(Protocol):
    functionspace: TestSpaceType


def _has_testspace(obj: object) -> TypeGuard[_HasTestSpace]:
    return hasattr(obj, "functionspace")


class _HasFunctionSpace(Protocol):
    functionspace: FunctionSpaceType


def _has_functionspace(obj: object) -> TypeGuard[_HasFunctionSpace]:
    return hasattr(obj, "functionspace")


class _HasGlobalIndex(Protocol):
    global_index: int


def _has_globalindex(obj: object) -> TypeGuard[_HasGlobalIndex]:
    return hasattr(obj, "global_index")


def get_basisfunctions(
    a: sp.Expr,
) -> tuple[
    set[TestFunction | AppliedUndef] | TestFunction | AppliedUndef | None,
    set[TrialFunction | AppliedUndef] | TrialFunction | AppliedUndef | None,
]:
    """Return test / trial basis Function objects present in expression.

    A basis Function is recognized by a custom attribute 'argument':
      argument == ArgumentTag.TEST : test function
      argument == ArgumentTag.TRIAL : trial function

    Depending on multiplicity the return values are either a single
    Function, a set of Functions, or None if absent.

    Args:
        a: SymPy expression to inspect.

    Returns:
        (test, trial) where each element is:
          - A single Function if exactly one found
          - A set of Functions if multiple
          - None if none found
    """
    test_found: set[TestFunction | AppliedUndef] = set()
    trial_found: set[TrialFunction | AppliedUndef] = set()
    for p in sp.core.traversal.iterargs(sp.sympify(a)):
        if isinstance(p, TestFunction | TrialFunction | AppliedUndef):
            match get_arg(p):
                case ArgumentTag.TRIAL:
                    trial_found.add(p)
                case ArgumentTag.TEST:
                    test_found.add(p)

    match (len(test_found), len(trial_found)):
        case (1, 1):
            return test_found.pop(), trial_found.pop()
        case (1, 0):
            return test_found.pop(), None
        case (0, 1):
            return None, trial_found.pop()
        case _ if len(test_found) > 0 or len(trial_found) > 0:
            return test_found, trial_found
        case _:
            return None, None


def get_jaxfunctions(
    a: sp.Basic | float,
) -> set[JAXFunction]:
    """Return set of JAXFunction symbolic wrappers inside expression.

    JAXFunction nodes are identified through attribute
    'argument' == ArgumentTag.JAXFUNC.

    Args:
        a: SymPy expression.

    Returns:
        Set with zero or more JAXFunction/Jaxc objects.
    """
    jaxfunctions: set[JAXFunction] = set()
    for p in sp.core.traversal.iterargs(sp.sympify(a)):
        if get_arg(p) is ArgumentTag.JAXFUNC:
            jaxfunctions.add(p)
    return jaxfunctions


def check_if_nonlinear_in_jaxfunction(a: sp.Basic) -> bool:
    """Check if expression is nonlinear in any JAXFunction.

    Args:
        a: SymPy expression.

    Returns:
        True if expression is nonlinear in any JAXFunction, False otherwise.
    """
    jaxfunctions = get_jaxfunctions(a)
    if not len(jaxfunctions):
        return False

    def _degree_above_one(expr: sp.Basic) -> bool:
        # doit gives every occurrence of a JAXFunction its own coefficient
        # symbol, so u + du/dx holds two. Count the degree in all of them
        # together, by scaling each with one t.
        t = sp.Dummy("t")
        scaled = expr.xreplace({jf: t * jf for jf in get_jaxfunctions(expr)})
        return sp.diff(scaled, t, 2) != 0

    def _is_nonlinear_in_jaxfunction(a: sp.Basic) -> bool:
        ad = a.doit(linear=True)  # assume linear
        if ad.is_Vector:
            return any(_degree_above_one(comp) for comp in ad.components.values())
        return _degree_above_one(ad)

    if len(jaxfunctions) > 1:
        return any(_is_nonlinear_in_jaxfunction(s) for s in a.args)
    return _is_nonlinear_in_jaxfunction(a)


def split_coeff(c0: sp.Expr | float) -> CoeffDict:
    """Split coefficient for bilinear form into linear / bilinear pieces.

    Patterns handled:
      * Pure number -> {'bilinear': scalar}
      * Single Jaxc -> {'linear': {'scale': 1, 'jaxfunction': Jaxc}}
      * Product including Jaxc -> scale isolated
      * Sum of numbers / (scaled) Jaxc terms -> combined

    Args:
        c0: SymPy expression with optional Jaxc factor(s).
    Returns:
        Dictionary with possible keys:
          'bilinear': numeric scalar (if present)
          'linear': {'scale': number, NotRequired('jaxfunction': Jaxc)}

    Raises:
        AssertionError: If basis functions are present in the coefficient.
    """
    coeffs = CoeffDict()
    c0 = sp.sympify(c0)
    assert get_basisfunctions(c0) == (None, None), (
        "Basis functions found in coefficient"
    )

    if c0.is_number:
        coeffs["bilinear"] = float(c0) if c0.is_real else complex(c0)

    elif isinstance(c0, Jaxc):
        coeffs["linear"] = LinearCoeffDict(scale=1, jaxcoeff=c0)

    elif isinstance(c0, sp.Mul):
        coeffs["linear"] = LinearCoeffDict(scale=1)
        for ci in c0.args:
            if isinstance(ci, Jaxc):
                coeffs["linear"]["jaxcoeff"] = ci
            else:
                coeffs["linear"]["scale"] *= float(ci) if ci.is_real else complex(ci)

    elif isinstance(c0, sp.Add):
        linear_coeffs = LinearCoeffDict(scale=1)
        coeffs.update(CoeffDict(linear=linear_coeffs, bilinear=0))
        for arg in c0.args:
            if arg.is_number:
                coeffs["bilinear"] = float(arg) if arg.is_real else complex(arg)
            elif isinstance(arg, Jaxc):
                coeffs["linear"]["jaxcoeff"] = arg
            elif isinstance(arg, sp.Mul):
                for ci in arg.args:
                    if isinstance(ci, Jaxc):
                        coeffs["linear"]["jaxcoeff"] = ci
                    else:
                        coeffs["linear"]["scale"] *= (
                            float(ci) if ci.is_real else complex(ci)
                        )
    return coeffs


def unwrap_single_testfunction(
    v: set[TestFunction | AppliedUndef] | TestFunction | AppliedUndef,
) -> TestFunction | AppliedUndef:
    if isinstance(v, set):
        if len(v) > 1:
            raise NotImplementedError("Multiple test functions not supported")
        v = v.pop()
    return v


def split(
    forms: sp.Expr,
    restrict: Mapping[sp.Basic, sp.Expr] | None = None,
    normal: Mapping[NormalComponent, sp.Expr] | None = None,
) -> ResultDict:
    """Split a full weak form expression into linear and bilinear parts.

    For each additive term:
      * Identify presence of trial basis -> classify as bilinear
      * Otherwise classify as linear
      * Separate variable factors and coefficient (JAXFunction / Jaxc)
      * Combine like terms via add_result

    Args:
        forms: SymPy expression representing the (expanded) weak form.
        restrict: Optional values of coordinates, e.g. ``{eta: 1}``, put into
            the coefficients but not into the test and trial functions. This
            restricts the coefficients to a boundary, where the test and trial
            functions are evaluated by the caller.
        normal: Optional values of the normal components on that boundary,
            put into each term before it is evaluated. A term they make zero
            is kept with a zero coefficient, so that it still has its shape.

    Returns:
        {
          'linear':  [dict, ...],
          'bilinear':[dict, ...]
        }
        Each dict contains separated variables keyed by base scalars plus
        optional 'coeff' and 'multivar' entries.

    Raises:
        ValueError: If no test function is found, or a term is not a scalar.
        RuntimeError: If term cannot be separated.
    """
    v, _ = get_basisfunctions(forms)
    if v is None:
        raise ValueError("No TestFunction found in expression")
    v = unwrap_single_testfunction(v)
    assert _has_functionspace(v)
    V = v.functionspace

    def _split(ms: sp.Expr) -> InnerResultDict:
        d: InnerResultDict | None = sp.separatevars(
            ms, dict=True, symbols=V.system._base_scalars
        )
        if d is None and isinstance(ms, sp.Mul):
            multivar = []
            rest = []
            jfun = []
            jaxc = []
            for arg in ms.args:
                test, trial = get_basisfunctions(arg)
                if test is not None or trial is not None:
                    rest.append(arg)
                    continue
                # Jaxc carries the JAXFunction tag too, so it goes first
                if arg.atoms(Jaxc):
                    jaxc.append(arg)
                    continue
                jaxfuns = get_jaxfunctions(arg)
                if len(jaxfuns) > 0:
                    jfun.append(arg)
                    continue
                if len(arg.free_symbols) <= 1:
                    rest.append(arg)
                else:
                    multivar.append(arg)

            if len(rest) > 0:
                d: InnerResultDict = sp.separatevars(
                    sp.Mul(*rest), dict=True, symbols=V.system._base_scalars
                )
            if isinstance(d, dict):
                if len(multivar) > 0:
                    d["multivar"] = sp.Mul(*multivar)
                if len(jfun) > 0:
                    d["jaxfunction"] = sp.Mul(*jfun)
                if len(jaxc) > 0:
                    d["coeff"] = d.get("coeff", sp.S.One) * sp.Mul(*jaxc)
        if d is None:
            raise RuntimeError("Could not split form")
        return d

    result = ResultDict(linear=[], bilinear=[])
    for term in sp.Add.make_args(forms):
        basisfunctions = get_basisfunctions(term)
        bilinear = basisfunctions[1] not in (None, set())
        linear = not (bilinear or check_if_nonlinear_in_jaxfunction(term))
        arg = (term.xreplace(normal) if normal else term).doit(linear=linear)
        # The normal on this boundary may make the term vanish, together with
        # its test function. Then the term without it gives the test and trial
        # functions, and all coefficients are zero.
        zero = bool(normal) and arg == 0
        if zero:
            arg = term.doit(linear=linear)
        if _is_tensorlike(arg):
            # Only the evaluated term reveals its rank. Caught here, since
            # factor() below may never return for a vector or dyadic.
            rank = "vector" if _is_vectorlike(arg) else "dyadic"
            raise ValueError(
                f"The integrand must be a scalar, but the term {term} is a "
                f"{rank}. Contract vectors and dyadics with Dot or Contract, or "
                "use inner(a, b)."
            )
        if getattr(V.system, "symbolic_metric", False):
            # Expanding first lets the powers of the symbol g combine, so a form
            # scaled by a power of sqrt(g) is polynomial before g is made
            # explicit and needs no cancellation of rational functions.
            arg = V.system.expand_metric(sp.expand(arg))
        for argi in sp.Add.make_args(arg.factor().expand()):
            basisfunctions = get_basisfunctions(argi)
            if zero or restrict:
                kept, coeff = _restrict_coefficients(argi, restrict or {})
                if zero or coeff.is_zero:
                    # Kept with a zero coefficient rather than dropped, so a form
                    # that vanishes on the boundary still has its shape.
                    d = _split(kept)
                    d["coeff"] = _zero_coefficient(d.get("coeff", 1))
                else:
                    d = _split(kept * coeff)
            else:
                d = _split(argi)
            if basisfunctions[1] in (None, set()):
                result["linear"] = add_result(result["linear"], d, V.system)
            else:
                result["bilinear"] = add_result(result["bilinear"], d, V.system)

    return result


def _zero_coefficient(coeff: sp.Expr | float) -> sp.Expr:
    """Return a zero coefficient that keeps the Jaxc factors of `coeff`.

    A term linear in a JAXFunction is told apart from a bilinear one by the
    Jaxc in its coefficient, so a zero must keep it: as 0 * Jaxc, unevaluated,
    the term still assembles a (zero) load vector.
    """
    jaxc = sp.sympify(coeff).atoms(Jaxc)
    return sp.Mul(sp.S.Zero, *jaxc, evaluate=False) if jaxc else sp.S.Zero


def _restrict_coefficients(
    term: sp.Expr, restrict: Mapping[sp.Basic, sp.Expr]
) -> tuple[sp.Expr, sp.Expr]:
    """Split `term` into the factors kept as they are and the restricted rest.

    Factors holding a test or trial function, or a JAXFunction, are kept: their
    coordinates are arguments, not values. `restrict` is substituted into the
    product of all other factors, which is returned second.
    """
    kept, coeffs = [], []
    for f in sp.Mul.make_args(term):
        if get_basisfunctions(f) != (None, None) or get_jaxfunctions(f):
            kept.append(f)
        else:
            coeffs.append(f)
    return sp.Mul(*kept), sp.Mul(*coeffs).xreplace(dict(restrict))


def _nonseparable_kinds(d: InnerResultDict) -> tuple[str, ...]:
    """Return which of 'multivar' and 'jaxfunction' the term carries."""
    return tuple(key for key in ("multivar", "jaxfunction") if key in d)


def _merge_would_hide_time(
    g: InnerResultDict, d: InnerResultDict, time: BaseTime
) -> bool:
    """Return True if merging `d` into `g` would bury a time factor.

    Only the branches that rewrite `coeff` into `multivar`/`jaxfunction` are at
    risk; a plain `coeff += coeff` keeps a sum of time factors in `coeff`, which
    is still separable and still recognised.
    """
    return any(sp.sympify(term.get("coeff", 1)).has(time) for term in (g, d))


def add_result(
    res: list[InnerResultDict], d: InnerResultDict, system: CoordSys
) -> list[InnerResultDict]:
    """Accumulate result dictionary into list merging like basis factors.

    Two dictionaries are merged if they match on every coordinate scalar key
    and carry the same non-separable factors. Coefficients are combined:
      * Neither 'multivar' nor 'jaxfunction': add coefficient
      * One of them: distribute & factor
    Anything else is appended as a term of its own.

    Args:
        res: Existing list of grouped term dictionaries.
        d: New term dictionary.
        system: Coordinate system providing base scalar ordering.

    Returns:
        Updated list with merged or appended dictionary.
    """
    time = system.base_time()
    kinds = _nonseparable_kinds(d)
    for g in res:
        if not all(g[s] == d[s] for s in system.base_scalars()):
            continue
        # Merging across kinds would have to carry a plain term's coefficient
        # into the other term's factor, and a term holding both factors has no
        # single one to sum into. Kept apart, the terms are assembled
        # separately and add up to the same thing.
        if _nonseparable_kinds(g) != kinds:
            continue
        # A term linear in a JAXFunction is assembled into the right hand side
        # with the scale of its Jaxc, and a bilinear term into the matrix with
        # its number. One coefficient cannot hold both.
        if sp.sympify(g["coeff"]).atoms(Jaxc) != sp.sympify(d["coeff"]).atoms(Jaxc):
            continue
        if not kinds:
            coeff = g["coeff"] + d["coeff"]
            g["coeff"] = _zero_coefficient(g["coeff"]) if coeff == 0 else coeff
        elif len(kinds) > 1 or _merge_would_hide_time(g, d, time):
            # Folding `coeff` into the coordinate-dependent factor is fine for
            # a numeric coefficient, but a *time* factor lives in `coeff`
            # precisely so that a caller can see it is separable -- folding it
            # in turns `exp(-t)*sqrt(x+y) + sqrt(x+y)` into one inseparable
            # term and hides the time dependence inside `multivar`.
            continue
        else:
            (key,) = kinds
            g[key] = sp.factor(g["coeff"] * g[key] + d["coeff"] * d[key])
            g["coeff"] = 1
        return res

    res.append(d)
    return res
