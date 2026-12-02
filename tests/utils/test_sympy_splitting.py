import sympy as sp

from jaxfun.coordinates import CartCoordSys
from jaxfun.operators import Constant, Div, Grad
from jaxfun.utils import (
    separate_time,
    split_linear_nonlinear_terms,
    split_time_derivative_terms,
)


def test_kdv():
    eta = Constant("eta", 1.0)
    mu = Constant("mu", 0.022)
    x, t = sp.symbols("x t")
    u = sp.Function("u")(x, t)  # ty:ignore[call-non-callable]
    kdv = u.diff(t) + mu**2 * u.diff(x, 3) + eta * u * u.diff(x)

    lhs, rhs = split_time_derivative_terms(kdv, t)
    assert sp.simplify(lhs - u.diff(t)) == 0
    assert sp.simplify(rhs - (mu**2 * u.diff(x, 3) + eta * u * u.diff(x))) == 0

    rhs_linear, rhs_nonlinear = split_linear_nonlinear_terms(rhs, u)
    assert sp.simplify(rhs_linear - mu**2 * u.diff(x, 3)) == 0
    assert sp.simplify(rhs_nonlinear - eta * u * u.diff(x)) == 0


def test_wave():
    x, t = sp.symbols("x t")
    u = sp.Function("u")(x, t)  # ty:ignore[call-non-callable]
    c = sp.symbols("c")
    wave = u.diff(t, 2) - c**2 * u.diff(x, 2)

    lhs, rhs = split_time_derivative_terms(wave, t)
    assert sp.simplify(lhs - u.diff(t, 2)) == 0
    assert sp.simplify(rhs + c**2 * u.diff(x, 2)) == 0

    rhs_linear, rhs_nonlinear = split_linear_nonlinear_terms(rhs, u)
    assert sp.simplify(rhs_linear + c**2 * u.diff(x, 2)) == 0
    assert sp.simplify(rhs_nonlinear) == 0


def test_cahn_hilliard():
    M, kappa = sp.symbols("M kappa")
    x, t = sp.symbols("x t")
    u = sp.Function("u")(x, t)  # ty:ignore[call-non-callable]

    exp_lhs = u.diff(t)
    exp_rhs_lin = -M * u.diff(x, 4)
    exp_rhs_nonlin = -M * (
        2 * u.diff(x, 2) * u.diff(x, 2)
        + 4 * u.diff(x) * u.diff(x, 3)
        + kappa * (u**3).diff(x, 2)
    )
    cahn_hilliard = exp_lhs + exp_rhs_lin + exp_rhs_nonlin

    lhs, rhs = split_time_derivative_terms(cahn_hilliard, t)
    assert sp.simplify(lhs - exp_lhs) == 0
    assert sp.simplify(rhs - (exp_rhs_lin + exp_rhs_nonlin)) == 0

    rhs_linear, rhs_nonlinear = split_linear_nonlinear_terms(rhs, u)
    assert sp.simplify(rhs_linear - exp_rhs_lin) == 0
    assert sp.simplify(rhs_nonlinear - exp_rhs_nonlin) == 0


def test_split_time_derivative_terms_accepts_basetime() -> None:
    x = sp.Symbol("x")
    sys = CartCoordSys("N", (x,))
    t = sys.base_time()
    u = sp.Function("u")(x, t)  # ty:ignore[call-non-callable]

    expr = u.diff(t) - u.diff(x, 2)
    lhs, rhs = split_time_derivative_terms(expr, t)
    assert sp.simplify(lhs - u.diff(t)) == 0
    assert sp.simplify(rhs + u.diff(x, 2)) == 0


def test_split_linear_nonlinear_forcing_and_nonpolynomial() -> None:
    x, t = sp.symbols("x t")
    u = sp.Function("u")(x, t)  # ty:ignore[call-non-callable]

    expr = 3 + 2 * u.diff(x) + sp.sin(u)
    lin, nonlin = split_linear_nonlinear_terms(expr, u)

    assert sp.simplify(lin - (3 + 2 * u.diff(x))) == 0
    assert sp.simplify(nonlin - sp.sin(u)) == 0


def test_split_linear_nonlinear_div_grad_is_linear() -> None:
    x = sp.Symbol("x")
    u = sp.Function("u")(x)  # ty:ignore[call-non-callable]

    expr = 2 * Div(Grad(u)) + u * u.diff(x)
    lin, nonlin = split_linear_nonlinear_terms(expr, u)

    assert sp.simplify(lin - 2 * Div(Grad(u))) == 0
    assert sp.simplify(nonlin - u * u.diff(x)) == 0


def test_split_linear_nonlinear_distributes_linear_operators() -> None:
    x = sp.Symbol("x")
    nu, mu = sp.symbols("nu mu")
    u = sp.Function("u")(x)  # ty:ignore[call-non-callable]

    expr = -Div(Grad(nu * u + u**3 + mu * Div(Grad(u))))
    lin, nonlin = split_linear_nonlinear_terms(expr, u)

    assert sp.simplify(lin + nu * Div(Grad(u)) + mu * Div(Grad(Div(Grad(u))))) == 0
    assert sp.simplify(nonlin + Div(Grad(u**3))) == 0


def test_split_linear_nonlinear_sin_is_nonlinear() -> None:
    x = sp.Symbol("x")
    u = sp.Function("u")(x)  # ty:ignore[call-non-callable]

    expr = sp.sin(u) + u.diff(x)
    lin, nonlin = split_linear_nonlinear_terms(expr, u)

    assert sp.simplify(lin - u.diff(x)) == 0
    assert sp.simplify(nonlin - sp.sin(u)) == 0


def test_separate_time_splits_into_products_that_add_back_up() -> None:
    x, t = sp.symbols("x t")
    steady = sp.exp(-(x**2)) * (1 + x) ** 3
    expr = steady + (1 + x) * (1 + t) / 2 + sp.sin(2 * x - 3 * t)

    parts = separate_time(expr, t)
    assert parts is not None
    assert set(parts) == {1, t, sp.cos(3 * t), sp.sin(3 * t)}
    assert all(not h.has(t) for h in parts.values())
    assert sp.simplify(sum(f * h for f, h in parts.items()) - expr) == 0
    # A term free of time is kept as written, not expanded.
    assert steady in sp.Add.make_args(parts[sp.S.One])


def test_separate_time_refuses_mixed_dependence() -> None:
    x, t = sp.symbols("x t")
    assert separate_time(sp.exp(-((x - t) ** 2)), t) is None
    assert separate_time(x + sp.sqrt(x + t), t) is None
    assert separate_time(sp.Integer(0), t) == {1: 0}
