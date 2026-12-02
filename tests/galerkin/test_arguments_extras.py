import jax
import jax.numpy as jnp
import pytest
import sympy as sp
from sympy.core.function import AppliedUndef
from sympy.vector import VectorAdd

from jaxfun import Domain
from jaxfun.coordinates import get_CoordSys
from jaxfun.galerkin import (
    CartesianProduct,
    Chebyshev,
    FunctionSpace,
    Legendre,
    TensorProduct,
    TestFunction,
    TrialFunction,
)
from jaxfun.galerkin.arguments import JAXFunction, ScalarFunction, VectorFunction
from jaxfun.utils.common import ulp


def test_jaxfunction_doit_and_matmul_rank1():
    C = Chebyshev.Chebyshev(4)
    T = TensorProduct(C, C)
    coeffs = jax.random.normal(jax.random.PRNGKey(10), shape=T.num_dofs)
    jf = JAXFunction(coeffs, T, name="A")
    expr = jf.doit(linear=True)
    # Should produce Jaxc * TrialFunction structure
    assert hasattr(expr, "args")
    assert expr.args[0].__class__.__name__ == "Jaxc"
    a = jnp.ones(T.num_dofs)
    _ = jf @ a
    _ = a @ jf


def test_scalar_vector_function_latex_rank1():
    C = Chebyshev.Chebyshev(3)
    s = ScalarFunction("f", C.system)
    v = VectorFunction("g", C.system)
    _ = s._latex(), v._latex()


def test_latex_of_powers():
    V = FunctionSpace(4, Chebyshev.Chebyshev, bcs={"left": {"D": 1}}, name="V")
    C = Chebyshev.Chebyshev(4)
    for f in (
        TestFunction(V),
        TrialFunction(C),
        JAXFunction(jnp.ones(3), V, name="u"),
        ScalarFunction("s", C.system),
        VectorFunction("w", C.system),
    ):
        assert sp.latex(f**2) == rf"\left({sp.latex(f)}\right)^{{2}}"


def test_latex_of_subscripted_fun_str():
    # PG test spaces are named phi_2, so the index must not make a double subscript
    V = FunctionSpace(6, Chebyshev.Chebyshev, bcs={"left": {"D": 0}, "right": {"D": 0}})
    W = V.get_testspace("PG")
    assert sp.latex(TestFunction(W).doit()) == r"{\psi}_i(x)"


def test_lifting_basis_function_has_own_name_and_index():
    bcs = {"left": {"D": 1}, "right": {"D": 0}}
    V = FunctionSpace(4, Legendre.Legendre, bcs=bcs, fun_str="psi")
    u = TrialFunction(V).doit()
    assert str(u) == "B_j'(x) + psi_j(x)"
    assert sp.latex(u) == r"{B}_{j'}(x) + {\psi}_j(x)"
    assert str(TestFunction(V).doit()) == "psi_i(x)"
    T = TensorProduct(V, V)
    assert str(TrialFunction(T).doit()) == (
        "B_k'(x)*B_l'(y) + B_k'(x)*psi_l(y) + B_l'(y)*psi_k(x) + psi_k(x)*psi_l(y)"
    )


def test_scalar_vector_function_rebuild():
    import copy
    import pickle

    r, t = sp.symbols("r theta", real=True, positive=True)
    C = get_CoordSys("C", sp.Lambda((r, t), (r * sp.cos(t), r * sp.sin(t))))
    x, y = C._cartesian_xyz
    u = ScalarFunction("u", C)
    v = VectorFunction("v", C)
    for f in (u, v):
        assert f.func(*f.args) is f
        assert copy.deepcopy(f) == f
        assert pickle.loads(pickle.dumps(f)) == f
    assert u != ScalarFunction("u", C)
    assert u.free_symbols == {x, y}
    assert sp.simplify(2 * u / 2) == u
    w = u.subs(x, 1)
    assert w.args[:-1] == (1, y)
    assert w.func(x, y, w.args[-1]) is u
    assert str(v.subs(y, 0)).endswith("(x, 0)")


def test_substituted_placeholder_doit():
    s, q = sp.symbols("s q", real=True)
    C = get_CoordSys("C", sp.Lambda((s, q), (s, q)))
    x, y = C._cartesian_xyz
    X, Y = C.base_scalars()
    assert ScalarFunction("u", C).subs(x, 1).doit().args == (1, Y)
    v = VectorFunction("v", C).subs(y, 2 * x).doit()
    assert [f.args for f in v.atoms(AppliedUndef)] == [(X, 2 * X)] * 2

    r, t = sp.symbols("r theta", real=True, positive=True)
    P = get_CoordSys("P", sp.Lambda((r, t), (r * sp.cos(t), r * sp.sin(t))))
    assert ScalarFunction("u", P).doit().args == tuple(P.base_scalars())
    with pytest.raises(NotImplementedError, match="curvilinear"):
        ScalarFunction("u", P).subs(P._cartesian_xyz[0], 1).doit()


def test_expansion_function_copy_and_pickle():
    import copy
    import pickle

    V = FunctionSpace(5, Chebyshev.Chebyshev, bcs={"left": {"D": 1}})
    f = JAXFunction(jnp.ones(5), FunctionSpace(5, Chebyshev.Chebyshev))
    for u in (TestFunction(V), TrialFunction(V, transient=True), f):
        space = u.functionspace
        for w in (copy.deepcopy(u), pickle.loads(pickle.dumps(u))):
            assert w == u and w.func(*w.args) is w
        # SymPy's cache returns u itself, which a restore must leave alone
        assert u.functionspace is space


def test_trial_test_function_str_repr_symmetry():
    C = Chebyshev.Chebyshev(3)
    v = TestFunction(C)
    u = TrialFunction(C)
    assert str(v) != str(u)  # ensure distinct naming
    assert v.functionspace is C and u.functionspace is C


def test_jaxfunction_no_bold_for_rank0():
    C = Chebyshev.Chebyshev(4)
    coeffs = jax.random.normal(jax.random.PRNGKey(11), shape=(C.N,))
    jf = JAXFunction(coeffs, C)
    assert "mathbf" not in jf._latex()


def test_vector_component_is_projection_of_the_field():
    r, theta = sp.symbols("r theta", real=True, positive=True)
    C = get_CoordSys("C", sp.Lambda((r, theta), (r * sp.cos(theta), r * sp.sin(theta))))
    L0 = Legendre.Legendre(3, domain=Domain(1, 2))
    L1 = Legendre.Legendre(3, domain=Domain(0, 1))
    T = TensorProduct(L0, L1, system=C)
    u = TrialFunction(CartesianProduct(T, T, rank=1), name="u")
    # A component is the contravariant u^k = u·b^k, not a new trial function
    assert u[1].atoms(TrialFunction) == {u}
    full = u.doit()
    assert isinstance(full, VectorAdd)
    for k, bk in enumerate(C.base_vectors()):
        assert sp.simplify(u[k].doit() - full.components[bk]) == 0
    ux, uy = u
    assert ux == u[0] and uy == u[1]


def test_vector_projection_gives_contravariant_components():
    r, theta = sp.symbols("r theta", real=True, positive=True)
    C = get_CoordSys("C", sp.Lambda((r, theta), (r * sp.cos(theta), r * sp.sin(theta))))
    L0 = Legendre.Legendre(4, domain=Domain(1, 2))
    L1 = Legendre.Legendre(4, domain=Domain(0, 1))
    T = TensorProduct(L0, L1, system=C)
    V = CartesianProduct(T, T, rank=1)
    r, theta = C.base_scalars()
    # The coefficients are u^i = u·b^i, so u^theta = r**2, not u_theta = r**4
    u = JAXFunction(r * theta * C.b_r + r**2 * C.b_theta, V)
    ua = V.backward(u.array)
    ri, tj = T.mesh()
    assert jnp.linalg.norm(ua[0] - ri * tj) < ulp(1000)
    assert jnp.linalg.norm(ua[1] - ri**2) < ulp(1000)
