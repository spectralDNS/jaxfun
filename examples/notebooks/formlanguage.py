import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The form language in Jaxfun

    Jaxfun has a form language for describing differential equations. An equation is written as a SymPy expression, built from

    * functions: test functions, unknowns (trial functions or neural networks) and known functions,
    * the coordinates and base vectors of a coordinate system,
    * the operators `Grad`, `Div`, `Curl`, `Dot`, `Cross` and `Outer`.

    The same expressions are used by both solvers in Jaxfun. The Galerkin method multiplies an equation by a test function and assembles matrices and vectors with `inner`. A physics-informed neural network (PINN) evaluates the residual of an equation by automatic differentiation of a network, and minimizes it with `Loss`.

    This notebook describes how to formulate equations, and what is hiding behind the different types of functions. Everything is shown in Cartesian coordinates. The operators work unchanged in curvilinear coordinates, where Jaxfun adds the metric terms, as described in the notebook on [curvilinear coordinates](https://spectraldns.github.io/jaxfun/curvilinear.html). How to solve the equations is shown in the other notebooks and in the [examples](https://github.com/spectralDNS/jaxfun/tree/main/examples).

    ## Function spaces and functions

    The fundamental idea is that you choose a function space and then you create functions on that space. For the global Galerkin method, this means that you work with functions like

    \begin{equation}
    v(x) = \sum_{i=0}^{N-1} \hat{v}_i \phi_i(x) \tag{1}
    \end{equation}

    where $v(x)$ is your function, $\phi_i(x)$ are $N$ basis functions and $\hat{v}_i$ are $N$ expansion coefficients. The function space corresponding to this function is $V=\text{span}\{\phi_i\}_{i=0}^{N-1}$. When we say that $v(x) \in V$, this means that $v$ can be expanded as shown in Eq. (1), but we do not necessarily know the coefficients.

    A tensor product space in 2D Cartesian space can be defined as $T = V \otimes V$. A scalar function $f \in T$ is then defined as

    \begin{equation}
    f(x, y) = \sum_{i=0}^{N-1} \sum_{j=0}^{N-1} \hat{f}_{ij} \phi_i(x) \phi_j(y) \tag{2}
    \end{equation}

    with the matrix of coefficients $F=\{\hat{f}_{ij}\}_{i,j=0}^{N-1} \in \mathbb{R}^{N \times N}$.

    A vector tensor product space in 2D can be defined as $W = T \times T$. A function $\mathbf{w} \in W$ is then defined as

    \begin{equation}
    \mathbf{w}(x, y) = w^{(0)}(x, y) \mathbf{i} + w^{(1)}(x, y) \mathbf{j} \tag{3}
    \end{equation}

    where $\mathbf{i}$ and $\mathbf{j}$ are Cartesian unit vectors in the $x$ and $y$ directions, respectively, and $w^{(i)}$ represents component $i$ of the vector. That is, $w^{(0)} = \mathbf{w} \cdot \mathbf{i}$ and $w^{(1)} = \mathbf{w} \cdot \mathbf{j}$. In Eq. (3) both $w^{(0)}$ and $w^{(1)}$ can be expanded as shown in Eq. (2).

    In Jaxfun you choose the function space and then you create functions. Let's create test functions for all the three Galerkin functions defined above ($v(x), f(x, y), \mathbf{w}(x, y)$):
    """)
    return


@app.cell
def _():
    from IPython.display import display

    import jax.numpy as jnp
    import sympy as sp

    from jaxfun.coordinates import R
    from jaxfun.galerkin import (
        CartesianProduct,
        FunctionSpace,
        JAXFunction,
        Legendre,
        TensorProduct,
        TestFunction,
        TrialFunction,
        inner,
    )
    from jaxfun.galerkin.arguments import ScalarFunction, VectorFunction
    from jaxfun.operators import Constant, Contract, Cross, Curl, Div, Dot, Grad, Outer

    return (
        CartesianProduct,
        Constant,
        Contract,
        Cross,
        Curl,
        Div,
        Dot,
        FunctionSpace,
        Grad,
        JAXFunction,
        Legendre,
        Outer,
        R,
        ScalarFunction,
        TensorProduct,
        TestFunction,
        TrialFunction,
        VectorFunction,
        display,
        inner,
        jnp,
        sp,
    )


@app.cell
def _(CartesianProduct, Legendre, TensorProduct, TestFunction, display):
    N = 20
    V = Legendre.Legendre(N, name="V", fun_str="phi")
    T = TensorProduct(V, V, name="T")
    W = CartesianProduct(T, T, name="W", rank=1)  # Vector space
    v = TestFunction(V, name="v")
    f = TestFunction(T, name="f")
    w = TestFunction(W, name="w")
    display(v)
    display(f)
    display(w)
    return N, T, V, W, f, v, w


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Note that the three displayed functions are all in unevaluated state. They appear as the left hand side of their definition. We see $v(x; V)$, which is the left hand side of Eq. (1), with an additional $V$ to show that this function has been created from the space named "V". The vector function is printed in bold.

    We get the basis functions of the right hand side by evaluating the expressions with `doit`:
    """)
    return


@app.cell
def _(display, f, v, w):
    display(v.doit())
    display(f.doit())
    display(w.doit())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Since test functions do not contain any expansion coefficients, only the basis functions are shown. The superscript in parentheses on the vector components shows the index into the vector of basis functions. Hence, $\phi_i^{(0)}(x)$ is the $i$'th basis function in the first component of the vector space $W$, and $\phi_j^{(1)}(y)$ is the $j$'th basis function in the second component of $W$.

    ## Coordinates

    The functions above are functions of $x$, or of $x$ and $y$. These are the coordinates of the coordinate system that each function space carries, `V.system`. A space that is created without a coordinate system gets the Cartesian system `R1`, `R2` or `R3` of its dimension. The coordinates are the base scalars of the system, and the Cartesian unit vectors $\mathbf{i}$, $\mathbf{j}$ (and $\mathbf{k}$ in 3D) are its base vectors:
    """)
    return


@app.cell
def _(T, display):
    C = T.system
    x, y = C.base_scalars()
    i, j = C.base_vectors()
    print("System:", C, " Cartesian:", C.is_cartesian)
    display(x)
    display(i)
    return C, i, j, x, y


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Known functions, like a right hand side, a manufactured solution, a variable coefficient or a boundary value, are written as plain SymPy expressions of these base scalars and base vectors. A scalar function $f_e(x, y) = y\sin(\pi x)$ and a vector function $\mathbf{g}_e(x, y) = xy\,\mathbf{i} + x^2\,\mathbf{j}$ are:
    """)
    return


@app.cell
def _(display, i, j, sp, x, y):
    fe = y * sp.sin(sp.pi * x)
    ge = x * y * i + x**2 * j
    display(fe)
    display(ge)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Always use the base scalars of the space, and not new symbols like `sp.Symbol("x")`. A new symbol is not a coordinate, and `inner` fails on it. Note also that the 1D space `V` has its own system `R1`, with a coordinate `V.system.x` that is different from the `x` of `T.system`.

    In Cartesian coordinates the covariant and contravariant base vectors are the same, $\mathbf{b}_i = \mathbf{b}^i = \mathbf{i}_i$, where $\mathbf{i}_0 = \mathbf{i}$, $\mathbf{i}_1 = \mathbf{j}$ and $\mathbf{i}_2 = \mathbf{k}$. A curvilinear system, created with `get_CoordSys` and given to a space with the `system` keyword, has two different sets of base vectors and a metric, see the [curvilinear notebook](https://spectraldns.github.io/jaxfun/curvilinear.html).

    ## Trial functions

    A trial function is similar to the test function, but represents the unknown solution that we are trying to find. The trial function is displayed exactly like the test function, but with a different index. The test function on $V$ was displayed as $\phi_i(x)$. The trial function is displayed as $\phi_j(x)$:
    """)
    return


@app.cell
def _(TrialFunction, V, display):
    u = TrialFunction(V, name="u")
    display(u)
    display(u.doit())
    return (u,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In two dimensions the test functions use the indices $i, j$ and the trial functions use $k, l$, whereas in 3D the test functions use $i,j,k$ and the trial uses $l,m,n$.

    ## Boundary conditions

    Boundary conditions are part of the function space. A space with boundary conditions is created with `FunctionSpace`, and its basis functions are combinations of orthogonal polynomials. With inhomogeneous boundary conditions, `FunctionSpace` returns a direct sum $D = D_0 \oplus D_b$, where $D_0$ is the space with homogeneous boundary conditions and $D_b$ is a space of lifting functions that take on the boundary values. Below $u(-1) = 0$ and $u(1) = 1$:
    """)
    return


@app.cell
def _(FunctionSpace, Legendre, N, TestFunction, TrialFunction, display):
    D = FunctionSpace(
        N,
        Legendre.Legendre,
        bcs={"left": {"D": 0}, "right": {"D": 1}},
        name="D",
        fun_str="psi",
    )

    def _():
        u = TrialFunction(D, name="u")
        v = TestFunction(D, name="v")
        display(u)
        display(u.doit())
        display(v)
        display(v.doit())

    _()
    return (D,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The trial function is the sum $u = u_0 + u_b$ of a function $u_0 \in D_0$, with $N-2$ unknown coefficients, and the lifting $u_b \in D_b$, whose coefficients are fixed by the boundary values. The lifting has one basis function per boundary condition, always named $B$, and its coefficients are the boundary values themselves. Its index $j'$ counts boundary conditions, and is unrelated to the index $j$ of $D_0$:

    $$
    u(x) = \sum_{j=0}^{N-3} \hat{u}_j \psi_j(x) + \sum_{j'=0}^{1} g_{j'} B_{j'}(x), \quad (g_0, g_1) = (0, 1).
    $$

    The test function lives only in the homogeneous space $D_0$, since the boundary values are not tested.

    The test function does not have to be in the same space as the trial function, but the functions must use the same orthogonal basis functions. For example, you cannot mix Legendre based test functions and Chebyshev based trial functions.

    ### Boundary conditions in 2D

    In 2D the boundary values on the sides $x = \pm 1$ are functions of $y$, and the boundary values on the sides $y = \pm 1$ are functions of $x$. They are written with the base scalars `x` and `y` from above. Below we create spaces $X$ and $Y$ for the conditions

    $$
    u(-1, y) = 0, \quad u(1, y) = \frac{(1+y)^2}{4}, \quad u(x, -1) = 0, \quad u(x, 1) = \frac{(1+x)^2}{4},
    $$

    which agree in the four corners, as they must. The tensor product space is $X \otimes Y$:
    """)
    return


@app.cell
def _(
    FunctionSpace,
    Legendre,
    N,
    TensorProduct,
    TestFunction,
    TrialFunction,
    display,
    x,
    y,
):
    X = FunctionSpace(
        N,
        Legendre.Legendre,
        bcs={"left": {"D": 0}, "right": {"D": (1 + y) ** 2 / 4}},
        name="X",
        fun_str="psi",
    )
    Y = FunctionSpace(
        N,
        Legendre.Legendre,
        bcs={"left": {"D": 0}, "right": {"D": (1 + x) ** 2 / 4}},
        name="Y",
        fun_str="psi",
    )
    Z = TensorProduct(X, Y, name="Z")

    def _():
        u = TrialFunction(Z, name="u")
        v = TestFunction(Z, name="v")
        display(u)
        display(u.doit())
        display(v)
        display(v.doit())

    _()
    return (Z,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Each direct sum is $X = X_0 \oplus X_b$ and $Y=Y_0 \oplus Y_b$, and the tensor product distributes over the direct sums. Hence $X \otimes Y$ is the direct sum of four tensor product spaces

    $$
    X \otimes Y = (X_{0} \otimes Y_{0}) \oplus (X_{b} \otimes Y_{0}) \oplus (X_{0} \otimes Y_{b}) \oplus (X_{b} \otimes Y_{b}),
    $$

    and the trial function has one term in each of them:

    $$
    \begin{aligned}
    u(x, y) = &\sum_{k=0}^{N-3} \sum_{l=0}^{N-3} \hat{u}_{kl} \, \psi_k(x) \psi_l(y) + \sum_{k'=0}^{1} \sum_{l=0}^{N-3} g^{x}_{k'l} \, B_{k'}(x) \psi_l(y) \\
    &+ \sum_{k=0}^{N-3} \sum_{l'=0}^{1} g^{y}_{kl'} \, \psi_k(x) B_{l'}(y) + \sum_{k'=0}^{1} \sum_{l'=0}^{1} g^{xy}_{k'l'} \, B_{k'}(x) B_{l'}(y).
    \end{aligned}
    $$

    Only the first term has unknown coefficients, $(N-2)^2$ of them, and the test function lives only in its space $X_{0} \otimes Y_{0}$. The other three terms make up the lifting, and their coefficients are known from the boundary values. The four spaces are stored in `Z.tpspaces`, and the known coefficients in `Z.bndvals`:
    """)
    return


@app.cell
def _(Z):
    def _():
        for spaces in Z.tpspaces:
            names = " ⊗ ".join(s.name for s in spaces)
            shape = tuple(s.dim for s in spaces)
            kind = "known" if spaces in Z.bndvals else "unknown"
            print(f"{names}: {shape} {kind} coefficients")

    _()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Since all boundary conditions are Dirichlet, the boundary functions are $B_0(x)=\frac{1}{2}(1-x)$, $B_1(x)=\frac{1}{2}(1+x)$, and the same functions of $y$. The three lifting terms share the boundary values between them:

    * The last term, with liftings in both directions, takes on the values in the four corners, $g^{xy}_{k'l'} = u(\pm 1, \pm 1)$. Here only $u(1, 1) = 1$ is nonzero, and the term is $B_1(x) B_1(y) = (1+x)(1+y)/4$.
    * The second term takes on the rest of the boundary values on the sides $x = \pm 1$. On $x = 1$ the corner term is $(1+y)/2$, and the rest, $(1+y)^2/4 - (1+y)/2 = (y^2-1)/4$, is zero in the corners and lies in $Y_{0}$. With $\psi_0 = P_0 - P_2$ it is $-\psi_0(y)/6$, so the only nonzero value of $g^{x}_{k'l}$ is $g^{x}_{1,0}=-1/6$, the coefficient of $B_1(x) \psi_0(y)$.
    * The third term does the same for the sides $y = \pm 1$, and its only nonzero coefficient is $g^{y}_{0,1}=-1/6$, for $\psi_0(x) B_1(y)$.

    In the code the two arrays $g^{x}$ and $g^{y}$ are found by simple projections, leading to the same answers as the derivations above, whereas the array $g^{xy}$ is found by evaluation. For different boundary conditions the procedure is similar, but with different boundary functions. Everything is fully automated.

    When `inner` assembles a weak form, the three known terms are moved to the right hand side, just like the lifting in 1D.

    ## The JAXFunction

    There is a third Galerkin function that deserves some attention. A `JAXFunction` is a complete Galerkin function, containing also the expansion coefficients:
    """)
    return


@app.cell
def _(JAXFunction, N, V, display, jnp):
    h = JAXFunction(jnp.ones(N), V, name="h")
    display(h)
    display(h.doit(linear=True))
    return (h,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The JAXFunction displayed above is shown first in unevaluated state. It is shown as a function of $x$, created on the function space `V`. When evaluated using `doit(linear=True)`, the JAXFunction returns the product of its expansion coefficients $\hat{h}_j$ and the trial basis functions (using the same index as the trial function). Note that there is summation implied by repeating indices. Unlike the test and trial functions, the JAXFunction may appear in expressions in non-linear form. In that case, we do not expand the function with indices, but treat it like any other computable function. Note the missing keyword argument `linear=True` below:
    """)
    return


@app.cell
def _(display, h):
    display(h.doit())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We can create JAXFunctions for the two other spaces created initially in this notebook:
    """)
    return


@app.cell
def _(JAXFunction, N, T, W, display, jnp):
    def _():
        b = JAXFunction(jnp.ones((N, N)), T, name="b")
        c = JAXFunction(jnp.ones((2, N, N)), W, name="c")
        display(b)
        display(b.doit(linear=True))
        display(c)
        display(c.doit(linear=True))

    _()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A JAXFunction can also be created from a SymPy expression, which is then projected onto the space. The Legendre coefficients of $x^2 = \frac{1}{3}P_0(x) + \frac{2}{3}P_2(x)$ are:
    """)
    return


@app.cell
def _(JAXFunction, V):
    def _():
        x = V.system.x
        x2 = JAXFunction(x**2, V, name="x2")
        print(x2.array[:4])

    _()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A JAXFunction is a known function, and boundary conditions are only needed to find unknown coefficients. A JAXFunction created in a space with inhomogeneous boundary conditions, like $D$ above, therefore lives in the orthogonal space of $D$, with the lifting added to its coefficients. It has all $N$ Legendre coefficients. With zero coefficients for $D_0$ it is the lifting $u_b = (1+x)/2 = \frac{1}{2}P_0(x) + \frac{1}{2}P_1(x)$ alone, which takes on the boundary values:
    """)
    return


@app.cell
def _(D, JAXFunction, jnp):
    def _():
        ub = JAXFunction(jnp.zeros(D.num_dofs), D, name="u_b")
        print(ub.functionspace.name, ub.array.shape, ub.array[:3])
        print(ub(jnp.array([-1.0, 1.0])))

    _()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The sum of two JAXFunctions is computed on the coefficients, and is a new JAXFunction. Products remain symbolic, and are computed by quadrature when they appear in an inner product. For exact products of expansions, see the notebook on [orthogonal expansions](https://spectraldns.github.io/jaxfun/orthogonalexpansion.html).

    ## Operators

    Differential equations are formulated with the operators in `jaxfun.operators`. In Cartesian coordinates, with summation over repeated indices and $\partial_j = \partial / \partial x_j$, where $(x_0, x_1, x_2) = (x, y, z)$, they are

    | Operator | Jaxfun | Cartesian definition |
    |---|---|---|
    | gradient of a scalar | `Grad(f)` | $\nabla f = \partial_i f \, \mathbf{i}_i$ |
    | gradient of a vector | `Grad(u)` | $\nabla \mathbf{u} = \partial_j u_i \, \mathbf{i}_i \otimes \mathbf{i}_j$ |
    | transposed gradient | `Grad(u).T` | $(\nabla \mathbf{u})^T = \partial_i u_j \, \mathbf{i}_i \otimes \mathbf{i}_j$ |
    | divergence of a vector | `Div(u)` | $\nabla \cdot \mathbf{u} = \partial_i u_i$ |
    | divergence of a tensor | `Div(A)` | $\nabla \cdot \mathbf{A} = \partial_j A_{ij} \, \mathbf{i}_i$ |
    | Laplacian | `Div(Grad(f))` | $\nabla^2 f = \partial_i \partial_i f$ |
    | curl (3D) | `Curl(u)` | $\nabla \times \mathbf{u} = \varepsilon_{ijk} \, \partial_j u_k \, \mathbf{i}_i$ |
    | dot product | `Dot(u, v)` | $\mathbf{u} \cdot \mathbf{v} = u_i v_i$ |
    | | `Dot(A, u)`, `Dot(u, A)` | $\mathbf{A} \cdot \mathbf{u} = A_{ij} u_j \, \mathbf{i}_i$, $\, \mathbf{u} \cdot \mathbf{A} = u_i A_{ij} \, \mathbf{i}_j$ |
    | | `Dot(A, B)` | $\mathbf{A} \cdot \mathbf{B} = A_{ij} B_{jk} \, \mathbf{i}_i \otimes \mathbf{i}_k$ |
    | double contraction | `Contract(A, B)` | $\mathbf{A} : \mathbf{B} = A_{ij} B_{ij}$ |
    | cross product (3D) | `Cross(u, v)` | $\mathbf{u} \times \mathbf{v} = \varepsilon_{ijk} \, u_j v_k \, \mathbf{i}_i$ |
    | outer product | `Outer(u, v)` | $\mathbf{u} \otimes \mathbf{v} = u_i v_j \, \mathbf{i}_i \otimes \mathbf{i}_j$ |

    Here $f$ is a scalar, $\mathbf{u}$ and $\mathbf{v}$ are vectors, $\mathbf{A}$ and $\mathbf{B}$ are second order tensors (dyadics), and $\varepsilon_{ijk}$ is the Levi-Civita symbol.

    Note the convention for the gradient of a vector. Component $(\nabla \mathbf{u})_{ij} = \partial_j u_i$, such that row $i$ holds the gradient of $u_i$, and the divergence of a tensor contracts over its last index. As a consequence, the convective term $(\mathbf{u} \cdot \nabla) \mathbf{u} = u_j \partial_j u_i \, \mathbf{i}_i$ is written `Dot(Grad(u), u)`, whereas `Dot(u, Grad(u))` is $u_i \partial_j u_i \, \mathbf{i}_j = \nabla (|\mathbf{u}|^2 / 2)$.

    These are the Cartesian special cases of Eqs. (15)-(22) in the [curvilinear notebook](https://spectraldns.github.io/jaxfun/curvilinear.html), with $\mathbf{b}_i = \mathbf{b}^i = \mathbf{i}_i$, $g_{ij} = g^{ij} = \delta_{ij}$, $\sqrt{g} = 1$ and zero Christoffel symbols. In a curvilinear coordinate system you use the same operators, and Jaxfun derives the metric terms.

    The operators are unevaluated SymPy objects, printed with the $\nabla$ symbol. They are evaluated with `doit`. There are also lower case functions `gradient`, `divergence`, `curl`, `dot`, `contract`, `cross` and `outer` that evaluate immediately. Equations are normally written with the unevaluated operators, and `inner` or `Loss` evaluates them.

    ### Placeholder functions

    To see what the operators do, without any basis functions, we use the placeholders `ScalarFunction` and `VectorFunction` from `jaxfun.galerkin.arguments`. These are generic scalar and vector fields of a coordinate system, with no function space behind them:
    """)
    return


@app.cell
def _(C, ScalarFunction, VectorFunction, display):
    p = ScalarFunction("p", C)
    q = VectorFunction("q", C)
    display(p)
    display(p.doit())
    display(q)
    display(q.doit())
    return p, q


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The evaluated placeholders are written with capital letters, $P$ and $\mathbf{Q} = Q_x \mathbf{i} + Q_y \mathbf{j}$. In curvilinear coordinates the capital letters denote functions of the computational coordinates, $U(\mathbf{X}) = u(\mathbf{x}(\mathbf{X}))$. In Cartesian coordinates the two are the same function.

    The gradient and the Laplacian of the scalar $p$:
    """)
    return


@app.cell
def _(Div, Grad, display, p):
    display(Grad(p))
    display(Grad(p).doit())
    display(Div(Grad(p)))
    display(Div(Grad(p)).doit())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The divergence, the gradient and the transposed gradient of the vector $\mathbf{q}$:
    """)
    return


@app.cell
def _(Div, Grad, display, q):
    display(Div(q).doit())
    display(Grad(q).doit())
    display(Grad(q).T.doit())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The convective term $(\mathbf{q} \cdot \nabla) \mathbf{q}$ and the vector Laplacian $\nabla^2 \mathbf{q} = \nabla \cdot \nabla \mathbf{q}$:
    """)
    return


@app.cell
def _(Div, Dot, Grad, display, q):
    display(Dot(Grad(q), q).doit())
    display(Div(Grad(q)).doit())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The curl and the cross product are only defined in 3D. With a vector field $\mathbf{r}$ in the Cartesian system `R3`, we compute $\nabla \times \mathbf{r}$ and $\mathbf{r} \times \mathbf{k}$:
    """)
    return


@app.cell
def _(Cross, Curl, R, VectorFunction, display):
    def _():
        R3 = R(3)
        r = VectorFunction("r", R3)
        display(Curl(r).doit())
        display(Cross(r, R3.k).doit())

    _()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The outer product of two vectors is a dyadic. `Dot` of two dyadics contracts one index and is again a dyadic, whereas `Contract` contracts both indices and is a scalar. Below $\mathbf{q} \otimes \mathbf{q}$ and $\nabla \mathbf{q} : \nabla \mathbf{q}$:
    """)
    return


@app.cell
def _(Contract, Grad, Outer, display, q):
    display(Outer(q, q).doit())
    display(Contract(Grad(q), Grad(q)).doit())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Equations

    An equation is an expression of functions, operators and constants. For example, the momentum equation of the steady Navier-Stokes equations, with velocity $\mathbf{q}$, pressure $p$ and kinematic viscosity $\nu$, is

    $$
    (\mathbf{q} \cdot \nabla) \mathbf{q} - \nu \nabla^2 \mathbf{q} + \nabla p = \mathbf{0}.
    $$

    A named constant is created with `Constant`. It prints with its name, and is replaced by its value when evaluated. A plain number works as well.
    """)
    return


@app.cell
def _(Constant, Div, Dot, Grad, display, p, q):
    nu = Constant("nu", 0.01)
    ns = Dot(Grad(q), q) - nu * Div(Grad(q)) + Grad(p)
    display(ns)
    display(ns.doit())
    return (nu,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Operators on test and trial functions

    The operators work in the same way on test, trial and JAX functions. When evaluated, the functions are replaced by their basis functions. This is what `inner` sees when it assembles matrices. The Laplacian of a trial function in $T$ is:
    """)
    return


@app.cell
def _(Div, Grad, T, TrialFunction, display):
    g = TrialFunction(T, name="g")
    display(Div(Grad(g)))
    display(Div(Grad(g)).doit())
    return (g,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    and the divergence of a vector trial function in $W$ is:
    """)
    return


@app.cell
def _(Div, TrialFunction, W, display):
    def _():
        u = TrialFunction(W, name="u")
        display(Div(u))
        display(Div(u).doit())

    _()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Component $k$ of a vector function is its projection onto the base vector $\mathbf{i}_k$ (onto the contravariant base vector $\mathbf{b}^k$ in a curvilinear system). It is obtained by indexing. Hence `u[0]` is $\mathbf{u} \cdot \mathbf{i}$, the same as `Dot(u, i)`:
    """)
    return


@app.cell
def _(TrialFunction, W, display):
    def _():
        u = TrialFunction(W, name="u")
        display(u[0])
        display(u[0].doit())

    _()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Coupled problems with several unknown fields use a Cartesian product of spaces without a rank. For example, velocity in $W$ and pressure in $T$ make up the space $W \times T$. A function on this product space unpacks into one function for each field, with one letter of the name for each:
    """)
    return


@app.cell
def _(CartesianProduct, T, TrialFunction, W, display):
    def _():
        Q = CartesianProduct(W, T, name="Q")
        u, p = TrialFunction(Q, name="up")
        display(u)
        display(p)

    _()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    See, e.g., the [Stokes example](https://github.com/spectralDNS/jaxfun/blob/main/examples/galerkin/Stokes.py) for a coupled problem.

    ## Inner products

    Trial and test functions are used together to assemble matrices in variational forms. Consider the $L^2$ inner product

    $$
    (u, v)_{L^2(\Omega)} = \int_{\Omega} \phi_j(x)\phi_i(x)dx, \quad (i, j) \in (0, \ldots, N-1) \times (0, \ldots, N-1)
    $$

    where $u$ is a trial function and $v$ is a test function. The left hand side is in unevaluated form and the right hand side with the integral is in evaluated form using the basis functions retrieved from `doit`. This inner product results in a matrix $A \in \mathbb{R}^{N \times N}$ with components $a_{ij} = \int_{\Omega} \phi_j(x)\phi_i(x)dx$.
    """)
    return


@app.cell
def _(display, inner, u, v):
    A = inner(u * v)
    display(u * v)
    display((u * v).doit())
    print("Shape of matrix A =", A.shape)
    return (A,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The integral is computed using numerical quadrature on the quadrature points of the Legendre basis functions. In general, the inner product is weighted with the weight $\omega$ of the test space

    $$
    (u, v)_{L^2_{\omega}(\Omega)} = \int_{\Omega} u \, \overline{v} \, \omega \, d\Omega,
    $$

    where $\omega = 1$ for Legendre and $\omega = (1-x^2)^{-1/2}$ for Chebyshev. The overline represents the complex conjugate, which is relevant for the complex Fourier exponentials, and `inner` takes the conjugate of the test function automatically.

    With a JAXFunction in place of the trial function, consider $(h, v)_{L^2(\Omega)}$. The integrand is now
    """)
    return


@app.cell
def _(h, v):
    (h * v).doit(linear=True)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Note the repeated $j$ index, which implies summation (Einstein summation convention). There is only one free index, $i$, and as such `inner(h*v)` returns a vector.
    """)
    return


@app.cell
def _(h, inner, v):
    hv = inner(h * v)
    print(hv.shape)
    return (hv,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The vector `hv` equals the matrix vector product $A \hat{h}$:
    """)
    return


@app.cell
def _(A, h, hv, jnp):
    assert jnp.allclose(hv, A @ h.array)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    For the tensor product space we get 4 free indices, $\phi_i(x)\phi_j(y)$ from the test function and $\phi_k(x)\phi_l(y)$ from the trial function:
    """)
    return


@app.cell
def _(display, f, g):
    display((g * f).doit())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Hence the inner product leads to a tensor with 4 indices.
    """)
    return


@app.cell
def _(f, g, inner):
    B = inner(f * g)
    B
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The `TPMatrix` B is a tensor product matrix equal to the outer product of two regular matrices $b_{ijkl}=b^{(0)}_{ik}b^{(1)}_{jl}$, where $b^{(0)}_{ik}=\int_{\Omega_x}\phi_i(x)\phi_k(x)dx$ and $b^{(1)}_{jl}=\int_{\Omega_y}\phi_j(y)\phi_l(y)dy$, with $\Omega = \Omega_x \times \Omega_y$. The two smaller matrices are stored under `B.mats`.

    ### One or two arguments

    `inner` can be called in two ways. With one argument, `inner(expr)`, the argument is the complete integrand, like `u * v` above, and it must be a scalar. With two arguments, `inner(a, b)` is the inner product $(a, b)$ of two scalars, vectors or tensors of the same rank, where the product is the full contraction. Hence `inner(u, v)` is the same as `inner(u * v)`, and for scalars

    $$
    (\nabla g, \nabla f)_{L^2(\Omega)} = \int_{\Omega} \nabla g \cdot \nabla f \, d\Omega
    $$

    is either `inner(Grad(g), Grad(f))` or `inner(Dot(Grad(g), Grad(f)))`. For vectors

    $$
    (\nabla \mathbf{u}, \nabla \mathbf{w})_{L^2(\Omega)} = \int_{\Omega} \nabla \mathbf{u} : \nabla \mathbf{w} \, d\Omega
    $$

    is either `inner(Grad(u), Grad(w))` or `inner(Contract(Grad(u), Grad(w)))`, with a trial function `u` in $W$. Note that `Dot(Grad(u), Grad(w))` is a dyadic and not a scalar, so `inner(Dot(Grad(u), Grad(w)))` raises an error. The symmetric gradient, as used for linear elasticity, is `inner(Grad(u) + Grad(u).T, Grad(w))`.
    """)
    return


@app.cell
def _(Grad, TrialFunction, W, f, g, inner, w):
    def _():
        u = TrialFunction(W, name="u")
        scalar = inner(Grad(g), Grad(f))
        vector = inner(Grad(u), Grad(w))
        symmetric = inner(Grad(u) + Grad(u).T, Grad(w))
        print("Scalar:", type(scalar).__name__, "with", len(scalar.tpmats), "terms")
        print("Vector:", type(vector).__name__)
        print("Symmetric:", type(symmetric).__name__)

    _()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The scalar form is a sum of two tensor product matrices, one for $\partial_x g \, \partial_x f$ and one for $\partial_y g \, \partial_y f$. The vector forms are block matrices, with one block for each pair of vector components.

    ### Complete weak forms

    A weak form usually contains both bilinear terms, with a trial function, and linear terms, without. Consider Poisson's equation $\nabla^2 u = 2$ on $(-1, 1)$, with $u(-1) = 0$ and $u(1) = 1$, in the space $D$ from above. We multiply the equation by a test function and assemble all terms at once:
    """)
    return


@app.cell
def _(D, Div, Grad, TestFunction, TrialFunction, inner):
    def _():
        u = TrialFunction(D, name="u")
        v = TestFunction(D, name="v")
        A, b = inner(v * (Div(Grad(u)) - 2), kind="system", sparse=True)
        print(type(A).__name__, A.shape, b.shape)

    _()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With `kind="system"`, `inner` returns the matrix $A$ of the bilinear terms and the vector $b$ of the linear terms, moved to the right hand side, such that the problem to solve is $A \hat{u} = b$. The linear terms include the lifting part of the trial function, since its coefficients are the known boundary values. With `sparse=True`, the matrix is stored in banded form.

    Integration by parts is done by hand. Since the test function is zero on the boundary, the weak form $-(\nabla u, \nabla v) = (2, v)$ gives the same system, assembled with `inner(-Dot(Grad(u), Grad(v)) - 2 * v, kind="system")`.

    Nonlinear terms with JAXFunctions are computed by quadrature. For example, `inner(h * u * v)` is a matrix with the variable coefficient $h(x)$, and `inner(h**2 * v)` is a vector. The default number of quadrature points may not be enough to integrate such terms exactly, and it can be increased with the `num_quad_points` keyword.

    ## Time-dependent equations

    For a time-dependent problem the trial function is created with `transient=True`, which makes it a function of time as well. The time is `V.system.base_time()`. The weak form of the diffusion equation $\partial_t u = \nu \nabla^2 u$ is:
    """)
    return


@app.cell
def _(Div, Grad, TrialFunction, V, display, nu, v):
    def _():
        t = V.system.base_time()
        u = TrialFunction(V, name="u", transient=True)
        display(v * (u.diff(t) - nu * Div(Grad(u))))

    _()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Such a weak form is given, unevaluated, to a time integrator from `jaxfun.integrators`, like `RK4`, `ETDRK4`, `BackwardEuler` or `IMEXRungeKutta`. The integrator splits it into the time derivative and the linear and nonlinear terms. See the [transient examples](https://github.com/spectralDNS/jaxfun/tree/main/examples/transient).

    ## Neural networks

    A multilayer perceptron neural network is defined as the function

    $$
    M(\mathbf{z}; \theta) =  \mathbf{K}^{L} \sigma( \mathbf{K}^{L-1} \ldots \sigma( \mathbf{K}^1 \mathbf{z} + \mathbf{b}^1) \ldots + \mathbf{b}^{L-1})  + \mathbf{b}^L
    $$

    where $\theta = \{\mathbf{K}^l, \mathbf{b}^l\}_{l=1}^L$ represents all the unknowns in the model, $\mathbf{K}^l$ and $\mathbf{b}^l$ are the weights (kernels) and biases on level $l$, and $\sigma$ is an activation function. The model input $\mathbf{z}$ can be anything. For example, $\mathbf{z}$ can represent $(x), (x, y), (x, y, z), (x, t), (x, y, t), \ldots$. For $Z$ inputs, a scalar function is $M_{\theta}: \mathbb{R}^Z \rightarrow \mathbb{R}$, and a vector function in 2D space is $M_{\theta}: \mathbb{R}^Z \rightarrow \mathbb{R}^2$. The neural networks are represented in Jaxfun by a `FlaxFunction`, created on a network space like `MLPSpace`, in any number of dimensions and for scalars or vectors.
    """)
    return


@app.cell
def _(display):
    from jaxfun.pinns import FlaxFunction, MLPSpace

    M1 = MLPSpace([20], dims=1, rank=0, name="M1")
    M2 = MLPSpace([20], dims=2, rank=0, name="M2")
    M3 = MLPSpace([20], dims=2, rank=1, name="M3")

    def _():
        a = FlaxFunction(M1, name="a")
        b = FlaxFunction(M2, name="b")
        c = FlaxFunction(M3, name="c")
        display(a)
        display(b)
        display(c)
        display(a.doit())
        display(b.doit())
        display(c.doit())

    _()
    return FlaxFunction, M2, M3


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The networks are displayed like the Galerkin functions, with the name of their space. When evaluated, a scalar network is a plain function of the coordinates, like $a(x)$, and a vector network has one function for each component, $c^{(0)}(x, y)\mathbf{i} + c^{(1)}(x, y)\mathbf{j}$. There are no basis functions or coefficients behind them, and derivatives are computed by automatic differentiation of the network.

    The equations are formulated with the same operators. The Navier-Stokes momentum equation from above, now with networks for velocity and pressure, is:
    """)
    return


@app.cell
def _(Div, Dot, FlaxFunction, Grad, M2, M3, display, nu):
    def _():
        u = FlaxFunction(M3, name="u")
        p = FlaxFunction(M2, name="p")
        residual = Dot(Grad(u), u) - nu * Div(Grad(u)) + Grad(p)
        display(residual)
        display(residual.doit())

    _()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A PINN uses the equation in strong form, as a residual that should be zero at a set of collocation points. The residuals of the equations and of the boundary conditions are given to `Loss` together with their points, like `Loss((residual, xi), (u - ub, xb))`, and the loss is minimized by an optimizer. See the notebooks on the [Helmholtz equation](https://spectraldns.github.io/jaxfun/Helmholtz_lstsq.html) and the [driven cavity](https://spectraldns.github.io/jaxfun/DrivenCavity_lstsq.html).

    The two approaches can also be mixed. A `FlaxFunction` created on a Galerkin function space is a Galerkin expansion whose coefficients are found by the optimizer, as in [this example](https://github.com/spectralDNS/jaxfun/blob/main/examples/nonlinear/nonlin1D.py). And a network multiplied by a Galerkin test function gives a variational PINN, as in [this example](https://github.com/spectralDNS/jaxfun/blob/main/examples/pinns/Helmholtz_vpinn.py).

    ## Summary

    | Function | Created from | Represents | Evaluated with `doit` |
    |---|---|---|---|
    | `TestFunction(V)` | a Galerkin space | the test basis functions, with homogeneous boundary conditions | $\phi_i(x)$, indices $i, j$ |
    | `TrialFunction(V)` | a Galerkin space | the unknown, with basis functions and a lifting for inhomogeneous boundary conditions | $\phi_j(x)$, or $\phi_k(x)\phi_l(y)$, plus the lifting |
    | `JAXFunction(c, V)` | coefficients (or an expression) and a Galerkin space | a known Galerkin function | $\hat{h}_j \phi_j(x)$ with `linear=True`, else $h(x)$ |
    | `ScalarFunction`, `VectorFunction` | a name and a coordinate system | a generic field, without a space | $U(\mathbf{X})$ |
    | `FlaxFunction(M)` | a network space | a neural network | $u(\mathbf{x})$ |
    | `Constant(name, value)` | a name and a value | a named constant | the value |
    | SymPy expression | base scalars and base vectors of a system | known data | itself |

    All of these are combined with the operators `Grad`, `Div`, `Curl`, `Dot`, `Contract`, `Cross` and `Outer` into equations. A Galerkin weak form is assembled with `inner`, a time-dependent weak form is given to an integrator, and a PINN residual is given to `Loss`.
    """)
    return


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
