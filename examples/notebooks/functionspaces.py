import marimo

__generated_with = "0.23.15"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Function spaces and sparse solvers

    This notebook is a user guide to the function spaces of Jaxfun, and to how they work together when an equation is solved. It starts with a single function space, its basis functions and the functions that live in it. It then turns to the choice of test functions, which decides how sparse the matrices of an equation become, and ends with a 2D Helmholtz problem and a look at the tau method.

    ## The spectral Galerkin method in a nutshell

    We look for an approximation to the solution $u(x)$ of a differential equation $\mathcal{L} u = f$, written as a sum of $N$ known basis functions $\phi_k(x)$,

    $$
    u_N(x) = \sum_{k=0}^{N-1} \hat{u}_k \phi_k(x).
    $$

    The unknowns are the coefficients $\hat{u}_k$. To find them, we require that the residual $\mathcal{L} u_N - f$ is orthogonal to $N$ test functions $\psi_j$:

    $$
    (\mathcal{L} u_N - f, \psi_j)_\omega = 0, \quad j = 0, 1, \ldots, N-1,
    $$

    where $(a, b)_\omega = \int a \, b \, \omega \, dx$ is an inner product with weight $\omega(x)$. This is a linear system $A \hat{u} = b$ with

    $$
    A_{jk} = (\mathcal{L} \phi_k, \psi_j)_\omega, \qquad b_j = (f, \psi_j)_\omega.
    $$

    The functions $\phi_k$ are the *trial functions*, and they span the *trial space*. The functions $\psi_j$ are the *test functions*, and they span the *test space*. When the two spaces are the same, the method is a Galerkin method, even if the test functions $\psi_j$ differ from the trial functions $\phi_j$: only the space they span matters. Otherwise it is a Petrov-Galerkin method. In Jaxfun, `TrialFunction` and `TestFunction` are placeholders for $\phi_k$ and $\psi_j$, and `inner` computes the matrix $A$ and the vector $b$.

    How fast $A \hat{u} = b$ can be solved depends on how many of the entries $A_{jk}$ are zero. The basis functions in this notebook are polynomials, and with a good choice of trial and test functions the matrices are *banded*: only a few diagonals are nonzero. A banded system of size $N$ is solved in $\mathcal{O}(N)$ operations, against $\mathcal{O}(N^3)$ for a dense one.
    """)
    return


@app.cell
def _():
    import jax

    jax.config.update("jax_enable_x64", True)

    from functools import partial

    import jax.numpy as jnp
    import matplotlib.pyplot as plt
    import sympy as sp

    from jaxfun.galerkin import (
        Chebyshev,
        ChebyshevU,
        FunctionSpace,
        JAXFunction,
        TensorProduct,
        TestFunction,
        TrialFunction,
        Ultraspherical,
        inner,
        inner_items,
        project,
    )
    from jaxfun.operators import Div, Grad
    from jaxfun.utils.common import lambdify

    return (
        Chebyshev,
        ChebyshevU,
        Div,
        FunctionSpace,
        Grad,
        JAXFunction,
        TensorProduct,
        TestFunction,
        TrialFunction,
        Ultraspherical,
        inner,
        inner_items,
        jnp,
        lambdify,
        partial,
        plt,
        project,
        sp,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Orthogonal spaces

    The simplest function space is spanned by orthogonal polynomials. Below is the space of the first $N$ Chebyshev polynomials $T_k(x)$, on the domain $[-1, 1]$:
    """)
    return


@app.cell
def _(Chebyshev, FunctionSpace):
    T = FunctionSpace(8, Chebyshev.Chebyshev, name="T")
    print(T.dim, T.domain)
    return (T,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Chebyshev polynomials are orthogonal in the inner product with weight $\omega(x) = 1/\sqrt{1-x^2}$, so the mass matrix $(T_k, T_j)_\omega$ is diagonal. Legendre polynomials (`Legendre.Legendre`) have weight $\omega = 1$. Every inner product that `inner` computes for these spaces uses the weight of the family. Here is the mass matrix of the space above, which `inner` returns as a sparse `DiaMatrix` holding only its main diagonal (offset 0):
    """)
    return


@app.cell
def _(T, TestFunction, TrialFunction, inner):
    M = inner(TestFunction(T), TrialFunction(T), sparse=True)
    print(M.offsets)
    print(M.diagonal())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Boundary conditions and the stencil

    An orthogonal polynomial does not satisfy boundary conditions by itself. Jaxfun therefore builds a basis that does, by combining a few neighbouring orthogonal polynomials:

    $$
    \phi_k(x) = \sum_{j} s_j(k) \, T_{k+j}(x), \quad k = 0, 1, \ldots, N-b-1,
    $$

    where $b$ is the number of boundary conditions. Note that $j$ is a shift, not a column index: $s_j(k)$ is the coefficient of $T_{k+j}$ in $\phi_k$, and in the stencil matrix $S$ shown below it is the entry $S_{k, k+j}$, on the $j$'th diagonal above the main one. The coefficients $s_j(k)$ are called the *stencil*, and Jaxfun computes them automatically from the boundary conditions, which are given as a dictionary. Each end of the domain, `"left"` and `"right"`, gets a dictionary of conditions:

    * `"D"`: Dirichlet, the value $u$,
    * `"N"`: Neumann, the derivative $u'$, and `"N2"`, `"N3"`, ... for higher derivatives,
    * `"R"`: Robin, $u + \alpha u'$, given as the tuple `(alpha, value)`.

    With homogeneous Dirichlet conditions $u(\pm 1) = 0$ the stencil is the famous $\phi_k = T_k - T_{k+2}$. `stencil.rule` is a dictionary. Each key is a shift $j$, and its value is the coefficient $s_j(n)$, an expression in the row $n$. The rule `{0: 1, 2: -1}` below thus reads $\phi_n = 1 \cdot T_{n+0} - 1 \cdot T_{n+2}$:
    """)
    return


@app.cell
def _(Chebyshev, FunctionSpace):
    dirichlet = {"left": {"D": 0}, "right": {"D": 0}}
    V = FunctionSpace(8, Chebyshev.Chebyshev, bcs=dirichlet, name="V")
    print(V.stencil.rule, "  dimension:", V.dim)
    return V, dirichlet


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The dimension is $N - 2 = 6$, since two of the $N$ degrees of freedom are used up by the boundary conditions. The stencil is also available as a sparse matrix `S`, where row $k$ holds the coefficients of $\phi_k$ in the Chebyshev basis:
    """)
    return


@app.cell
def _(V):
    print(V.S.todense())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Other conditions give other stencils. For homogeneous Neumann conditions, $u'(\pm 1) = 0$, the stencil depends on $n$, and for the clamped conditions $u(\pm 1) = u'(\pm 1) = 0$ of a fourth-order problem, four conditions, it reaches four modes ahead:
    """)
    return


@app.cell
def _(Chebyshev, FunctionSpace):
    neumann = {"left": {"N": 0}, "right": {"N": 0}}
    clamped = {"left": {"D": 0, "N": 0}, "right": {"D": 0, "N": 0}}
    for bcs in (neumann, clamped):
        print(FunctionSpace(8, Chebyshev.Chebyshev, bcs=bcs).stencil.rule)
    return (neumann,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The figure shows the first four basis functions of the Dirichlet and the Neumann spaces. Each Dirichlet function vanishes at both ends, and each Neumann function has a horizontal tangent there. `evaluate_basis_derivative(X, k)` evaluates the $k$'th derivative of all basis functions at the points `X`.
    """)
    return


@app.cell(hide_code=True)
def _(Chebyshev, FunctionSpace, dirichlet, jnp, neumann, plt):
    def plot_basis():
        X = jnp.linspace(-1, 1, 201)
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
        for ax, bcs, title in zip(
            axes, (dirichlet, neumann), ("Dirichlet", "Neumann"), strict=True
        ):
            W = FunctionSpace(8, Chebyshev.Chebyshev, bcs=bcs)
            P = W.evaluate_basis_derivative(X, 0)
            for k in range(4):
                ax.plot(X, P[:, k], label=rf"$\phi_{k}$")
            ax.axhline(0, color="0.7", linewidth=0.8)
            ax.set_title(title)
            ax.set_xlabel("$x$")
        axes[0].set_ylim(-2.7, 2.2)
        axes[0].legend(ncol=4, loc="lower center", fontsize=8)
        return fig

    plot_basis()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Inhomogeneous boundary conditions

    With nonzero boundary values, say $u(-1) = 1$ and $u(1) = 2$, the functions with those values do not form a vector space and Jaxfun therefore splits the solution into two parts using a homogeneous function and a lifting, $u = u_0 + u_b$. The lifting $u_b$ is a fixed function with the right boundary values. Here it is $u_b = 1 \cdot \frac{1}{2}(1-x) + 2 \cdot \frac{1}{2}(1+x)$, a combination of the two functions of the lifting space $D_b = \text{span}\{\frac{1}{2}(1-x), \frac{1}{2}(1+x)\}$ (type `BCGeneric`). The unknown part $u_0$ lies in the homogeneous Dirichlet space $D_0 = \text{span}\{T_k - T_{k+2}\}_{k=0}^{5}$ (type `Composite`). `FunctionSpace` returns the pair as a `DirectSum` $D = D_0 \oplus D_b$. The coefficients of $u_b$ are fixed by the boundary data, so only the 6 coefficients of $u_0$ are unknown. The dimension of $D$ is $6 + 2 = 8$, which is `D.dim`, whereas `D.num_dofs` is 6, the number of unknowns. The lifting is added when the function is evaluated.
    """)
    return


@app.cell
def _(Chebyshev, FunctionSpace):
    D = FunctionSpace(
        8, Chebyshev.Chebyshev, bcs={"left": {"D": 1}, "right": {"D": 2}}, name="D"
    )
    print(type(D).__name__, [type(s).__name__ for s in D.basespaces])
    print(D.dim, D.num_dofs)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Functions in a space

    A function in a space is given by its coefficients. `project` computes the coefficients of a SymPy expression, here $u(x) = (1 - x^2) e^{x}$ in the Dirichlet space. The coordinate $x$ belongs to the coordinate system of the space, and is found with `base_scalars()`. All the 1D spaces in this notebook use the same Cartesian coordinate system, `R1`, so this $x$ is used for all of them. The 2D spaces below have their own system, `R2`, with the coordinates $x$ and $y$:
    """)
    return


@app.cell
def _(V, project, sp):
    (x,) = V.system.base_scalars()
    ue = (1 - x**2) * sp.exp(x)
    uh = project(ue, V)
    print(uh)
    return ue, uh, x


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `backward` evaluates the function at the quadrature points of the space, `mesh()`, and `evaluate` at any points. With only 6 basis functions the projection is already accurate to about $10^{-5}$:
    """)
    return


@app.cell
def _(V, jnp, lambdify, ue, uh, x):
    X = jnp.linspace(-1, 1, 101)
    print(jnp.abs(V.evaluate(X, uh) - lambdify(x, ue)(X)).max())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A `JAXFunction` wraps the coefficients together with their space, so that the function can be used in a form, just like an expression. Here we create one with known coefficients, $w = \phi_0 + \frac{1}{2} \phi_2$, and compute $b_j = (w, \phi_j)_\omega$. Since $w = \sum_k \hat{w}_k \phi_k$, this is the mass matrix times the coefficients:
    """)
    return


@app.cell
def _(JAXFunction, TestFunction, TrialFunction, V, inner, jnp):
    w = JAXFunction(jnp.array([1.0, 0, 0.5, 0, 0, 0]), V, name="w")
    b = inner(TestFunction(V), w)
    B = inner(TestFunction(V), TrialFunction(V))
    print(b)
    print(B @ w.array)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Solving an equation

    Consider Poisson's equation with homogeneous Dirichlet conditions,

    $$
    -u'' = f, \quad x \in (-1, 1), \qquad u(\pm 1) = 0,
    $$

    with $f = \pi^2 \sin(\pi x)$, so that the exact solution is $u = \sin(\pi x)$. The boundary conditions are built into the space of the `TrialFunction`, so the only thing left to do is to compute the matrix $A_{jk} = (-\phi_k'', \psi_j)_\omega$ and the vector $b_j = (f, \psi_j)_\omega$. With `sparse=True` the matrix is a `DiaMatrix`, which stores only its nonzero diagonals, and `A.solve(b)` solves the system with a sparse LU decomposition.

    We first test with the trial space itself, the Galerkin method:
    """)
    return


@app.cell
def _(Chebyshev, dirichlet, FunctionSpace, sp, x):
    N = 20
    VD = FunctionSpace(N, Chebyshev.Chebyshev, bcs=dirichlet, name="V")
    ud = sp.sin(sp.pi * x)
    f = sp.pi**2 * sp.sin(sp.pi * x)
    return N, VD, f, ud


@app.cell
def _(TestFunction, TrialFunction, VD, f, inner, x):
    u = TrialFunction(VD)
    v = TestFunction(VD)
    A_G, b_G = inner(v, u.diff(x, 2) + f, sparse=True, kind="system")
    u_G = A_G.solve(b_G)
    print(A_G.offsets)
    return A_G, u, u_G


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The solution is accurate to machine precision:
    """)
    return


@app.cell
def _(VD, jnp, lambdify, u_G, ud, x):
    print(jnp.abs(VD.backward(u_G) - lambdify(x, ud)(VD.mesh())).max())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The matrix above is not sparse. Its nonzero diagonals have offsets $0, 2, 4, \ldots$: everything above the diagonal is filled (every other diagonal, by symmetry). This is a well known property of Chebyshev polynomials. The weight $1/\sqrt{1-x^2}$ does not work well with the Galerkin test functions $\phi_j$, and for an $N \times N$ system the cost of the solve grows like $N^2$ or worse.

    ### Inhomogeneous boundary conditions

    The same equation with the boundary conditions $u(-1) = 0$ and $u'(1) = -\pi$ has the same solution, $\sin(\pi x)$. The conditions go into the `bcs` dictionary, and since $u'(1) \ne 0$, `FunctionSpace` returns a `DirectSum` with a lifting, as described above. The code is otherwise the same. The lifting is known, so its contribution moves to the right hand side, which `kind="system"` returns as $b$:
    """)
    return


@app.cell
def _(Chebyshev, FunctionSpace, inner, N, sp, TestFunction, TrialFunction, x):
    mixed = {"left": {"D": 0}, "right": {"N": -sp.pi}}
    VM = FunctionSpace(N, Chebyshev.Chebyshev, bcs=mixed, name="VM")
    um = TrialFunction(VM)
    vm = TestFunction(VM)
    fm = sp.pi**2 * sp.sin(sp.pi * x)
    A_M, b_M = inner(vm, um.diff(x, 2) + fm, sparse=True, kind="system")
    u_M = A_M.solve(b_M)
    return VM, u_M


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The solution is again accurate, close to machine precision:
    """)
    return


@app.cell
def _(VM, jnp, lambdify, sp, u_M, x):
    XM = jnp.linspace(-1, 1, 101)
    print(jnp.abs(VM.evaluate(XM, u_M) - lambdify(x, sp.sin(sp.pi * x))(XM)).max())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Choosing the test functions

    The trial functions are fixed by the boundary conditions, but the test functions are ours to choose. `get_testspace(kind)` returns a test space for the trial space:

    * `"G"`, Galerkin: the trial space itself, $\psi_j = \phi_j$.
    * `"PG"`, Petrov-Galerkin: polynomials $\psi_j$ chosen so that the highest derivative becomes as simple as possible. Testing with them is much like integrating the equation as many times as its order. They are of higher degree than the trial functions, so the test space differs from the trial space.
    * `"GR"`, Galerkin-recombined: the Petrov-Galerkin functions, with the last few, those of too high degree, swapped for trial functions. The test space is then again the trial space, only with a different basis. So it is the Galerkin method, with the same solution, but with the sparsity of Petrov-Galerkin.
    * `"tau"`: the tau method, see below.

    An important point: the solution depends only on the space spanned by the test functions, not on the particular basis. Changing the basis of the test space changes the rows of $A$ by a linear recombination, which changes the sparsity of the matrix, but not the solution. This is why the Galerkin-recombined method is still a Galerkin method: its test functions are different from the trial functions, but they span the same space. Here are the test spaces of the Dirichlet space:
    """)
    return


@app.cell
def _(VD):
    for kind in ("G", "PG", "GR", "tau"):
        print(f"{kind:4s}", type(VD.get_testspace(kind)).__name__)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Now solve the same problem with the Galerkin-recombined test space. The matrix has only two nonzero diagonals, and the solution is the Galerkin solution, to round-off:
    """)
    return


@app.cell
def _(TestFunction, VD, f, inner, u, x):
    vGR = TestFunction(VD.get_testspace("GR"))
    A_GR, b_GR = inner(vGR, u.diff(x, 2) + f, sparse=True)
    u_GR = A_GR.solve(b_GR)
    print(A_GR.offsets)
    return A_GR, u_GR


@app.cell
def _(jnp, u_G, u_GR):
    print(jnp.abs(u_GR - u_G).max())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The figure shows where the two matrices are nonzero:
    """)
    return


@app.cell(hide_code=True)
def _(plt):
    def spy(*matrices, titles, size=3.2):
        fig, axes = plt.subplots(
            1, len(matrices), figsize=(size * len(matrices), size), squeeze=False
        )
        for ax, mat, title in zip(axes[0], matrices, titles, strict=True):
            ax.spy(mat.todense(), markersize=max(1, 60 / mat.shape[0]))
            ax.set_title(title)
        fig.tight_layout()
        return fig

    return (spy,)


@app.cell(hide_code=True)
def _(A_G, A_GR, spy):
    spy(A_G, A_GR, titles=["Galerkin", "Galerkin-recombined"])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Polynomial coefficients

    Real equations have more terms, and often variable coefficients. Consider

    $$
    -u'' + x u' + x^2 u = f.
    $$

    Multiplying by $x$ shifts a Chebyshev polynomial up and down one degree, $x T_k = (T_{k-1} + T_{k+1})/2$, so a coefficient $x^m$ widens the band of a term by $m$ diagonals on each side. With the Galerkin-recombined test functions each term of the equation gives a banded matrix:
    """)
    return


@app.cell
def _(TestFunction, VD, inner, u, x):
    v_gr = TestFunction(VD.get_testspace("GR"))
    terms = {"-u''": -u.diff(x, 2), "x u'": x * u.diff(x), "x^2 u": x**2 * u}
    for label, term in terms.items():
        print(f"{label:6s}", inner(v_gr, term, sparse=True).offsets)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The matrix of the whole equation is the sum, still banded, with offsets from $-4$ to $6$, set by the widest term, $x^2 u$. We choose $f = \mathcal{L} \sin(\pi x)$, where $\mathcal{L} u = -u'' + x u' + x^2 u$, so that the exact solution is again $\sin(\pi x)$. The Galerkin-recombined solution equals the Galerkin solution, whose matrix is dense:
    """)
    return


@app.cell
def _(TestFunction, VD, inner, jnp, u, ud, x):
    def solve_variable(kind):
        test = TestFunction(VD.get_testspace(kind))

        def L(w):
            return -w.diff(x, 2) + x * w.diff(x) + x**2 * w

        A_var = inner(test, L(u), sparse=True)
        b_var = inner(test, L(ud))
        return A_var, A_var.solve(b_var)

    A_var_G, u_var_G = solve_variable("G")
    A_var_GR, u_var_GR = solve_variable("GR")
    print("Galerkin:            ", A_var_G.offsets)
    print("Galerkin-recombined: ", A_var_GR.offsets)
    print(jnp.abs(u_var_GR - u_var_G).max())
    return A_var_G, A_var_GR


@app.cell(hide_code=True)
def _(A_var_G, A_var_GR, spy):
    spy(A_var_G, A_var_GR, titles=["Galerkin", "Galerkin-recombined"])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Coefficients that are not polynomials, like $e^x$, are integrated with quadrature, and give dense matrices whatever the test space. A smooth coefficient can often be approximated well by a polynomial of modest degree, which keeps the matrix banded.

    ## Two dimensions: Helmholtz

    A function space in several dimensions is a tensor product of 1D spaces. With the 1D trial functions $\phi_k$ and test functions $\psi_j$, the 2D trial and test functions are the products

    $$
    \phi_k(x) \phi_m(y) \quad \text{and} \quad \psi_j(x) \psi_l(y),
    $$

    and the coefficients form an array $\hat{u}_{km}$. We solve the Helmholtz equation on the square $[-1, 1]^2$,

    $$
    -\nabla^2 u + \alpha u = f, \qquad u = 0 \text{ on the boundary},
    $$

    with $\alpha = 10$.

    ### How the 2D matrix is built

    The Laplacian is $\nabla^2 u = \partial^2 u / \partial x^2 + \partial^2 u / \partial y^2$. Since the basis functions are products, each term of the equation splits into a product of two 1D integrals, one along each axis. For the first term

    $$
    \left(-\frac{\partial^2}{\partial x^2} \big(\phi_k(x) \phi_m(y)\big), \psi_j(x) \psi_l(y)\right)_\omega = \underbrace{(-\phi_k'', \psi_j)_\omega}_{S_{jk}} \, \underbrace{(\phi_m, \psi_l)_\omega}_{M_{lm}},
    $$

    where $S$ is the 1D stiffness matrix and $M$ the 1D mass matrix. The matrix with the entries $S_{jk} M_{lm}$, row $(j, l)$ and column $(k, m)$, is the Kronecker (tensor) product $S \otimes M$. The three terms of the Helmholtz equation therefore give

    $$
    A = S \otimes M + M \otimes S + \alpha \, M \otimes M,
    $$

    where the first factor of each product acts along $x$ and the second along $y$. Jaxfun never forms the large 2D matrix. It keeps the small 1D matrices, and applies them one axis at a time.

    To look at the matrices, take a small space with $N = 8$. Here are the two 1D matrices, for the Galerkin-recombined test functions:
    """)
    return


@app.cell
def _(Chebyshev, dirichlet, FunctionSpace, inner, TestFunction, TrialFunction, x):
    D8 = FunctionSpace(8, Chebyshev.Chebyshev, bcs=dirichlet, name="D8")
    u1 = TrialFunction(D8)
    v1 = TestFunction(D8.get_testspace("GR"))
    S1 = inner(v1, -u1.diff(x, 2), sparse=True)
    M1 = inner(v1, u1, sparse=True)
    print(S1.todense())
    print(M1.todense().round(3))
    return D8, M1, S1


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `inner_items` returns the terms of a form before they are added. Each term is a `TPMatrix`, a Kronecker product with one 1D matrix per axis. The helper `describe` (hidden) names each 1D matrix by comparing it with $S$ and $M$ (`proportionality` finds the scalar factor $c$ when a matrix equals $c$ times another). As expected, the Helmholtz equation gives three terms:
    """)
    return


@app.cell(hide_code=True)
def _(M1, S1, alpha):
    def describe(tp):
        names = {"S": S1, "M": M1, f"(S + {alpha}M)": S1 + M1.scale(alpha)}
        scale = tp.coefficient
        factors = []
        for mat in tp.mats:
            for name, ref in names.items():
                c = mat.proportionality(ref)
                if c is not None:
                    scale *= c
                    factors.append(name)
                    break
        prefix = "" if scale == 1 else f"{scale:g} "
        return prefix + " ⊗ ".join(factors)

    return (describe,)


@app.cell
def _(
    D8,
    Div,
    Grad,
    TensorProduct,
    TestFunction,
    TrialFunction,
    alpha,
    describe,
    inner_items,
):
    H8 = TensorProduct(D8, D8, name="H8")
    u8 = TrialFunction(H8)
    v8 = TestFunction(H8.get_testspace("GR"))
    raw, _ = inner_items(v8 * (-Div(Grad(u8)) + alpha * u8))
    print(*map(describe, raw), sep="\n")
    return u8, v8


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Terms that share a 1D matrix are added

    `inner` returns the sum of the terms as a `TPMatrices`. But first it adds the terms that have the same 1D matrix on all axes but one. This is possible since a Kronecker product is linear in each of its factors:

    $$
    S \otimes M + \alpha \, M \otimes M = (S + \alpha M) \otimes M.
    $$

    The remaining term, $M \otimes S$, differs from $(S + \alpha M) \otimes M$ on both axes, so it cannot be added to it. The Helmholtz matrix therefore ends up with two terms:
    """)
    return


@app.cell
def _(Div, Grad, alpha, describe, inner, u8, v8):
    A8 = inner(v8, -Div(Grad(u8)) + alpha * u8, sparse=True)
    print(type(A8).__name__)
    print(*map(describe, A8.tpmats), sep="\n")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The Poisson equation, without the term $\alpha u$, gives the two terms $S \otimes M + M \otimes S$. They differ on both axes, so nothing can be added, and the matrix has two terms as well:
    """)
    return


@app.cell
def _(Div, Grad, describe, inner, u8, v8):
    P8 = inner(v8, -Div(Grad(u8)), sparse=True)
    print(*map(describe, P8.tpmats), sep="\n")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Fewer terms means fewer 1D matrix products every time the matrix is applied, and the solvers below are made for a sum of two Kronecker products.

    ### Solving

    Now we solve the Helmholtz equation with $N = 20$ along each axis, and the exact solution $u = \sin(\pi x) \sin(\pi y) e^{xy}$. The operators `Div` and `Grad` work in any number of dimensions, and `get_testspace` on a tensor product space chooses the test space of each axis:
    """)
    return


@app.cell
def _(Chebyshev, FunctionSpace, N, TensorProduct, dirichlet, sp):
    H = TensorProduct(
        FunctionSpace(N, Chebyshev.Chebyshev, bcs=dirichlet),
        FunctionSpace(N, Chebyshev.Chebyshev, bcs=dirichlet),
        name="H",
    )
    xh, yh = H.system.base_scalars()
    uh2 = sp.sin(sp.pi * xh) * sp.sin(sp.pi * yh) * sp.exp(xh * yh)
    alpha = 10
    return H, alpha, uh2, xh, yh


@app.cell
def _(Div, Grad, H, TestFunction, TrialFunction, alpha, inner, uh2):
    u2 = TrialFunction(H)
    v2 = TestFunction(H.get_testspace("GR"))
    A2 = inner(v2, -Div(Grad(u2)) + alpha * u2, sparse=True)
    b2 = inner(v2, -Div(Grad(uh2)) + alpha * uh2)
    return A2, b2


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    There are two ways to solve a system with a sum of two Kronecker products:

    * `method="lu"`: a factored solver, which works with the 1D matrices only. It diagonalizes the matrices along one axis, and then solves one banded 1D system along the other axis for each eigenvalue.
    * `method="kron"`: assemble the full Kronecker product, a sparse $(N-2)^2 \times (N-2)^2$ matrix, and solve it with a sparse LU decomposition. `kron_method="banded"` uses the banded LU solver.

    Both give the solution to machine precision:
    """)
    return


@app.cell
def _(A2, H, b2, jnp, lambdify, uh2, xh, yh):
    exact = lambdify((xh, yh), uh2)(*H.mesh())
    for method in ("lu", "kron"):
        u_hat = A2.solve(b2, method=method, kron_method="banded")
        print(method, jnp.abs(H.backward(u_hat) - exact).max())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `tosparse()` assembles the Kronecker product. With Galerkin-recombined test functions it is sparse and banded, while the Galerkin one is much denser, since its 1D factors are dense above the diagonal:
    """)
    return


@app.cell
def _(Div, Grad, H, TestFunction, TrialFunction, alpha, inner):
    def kronecker_matrix(kind):
        u = TrialFunction(H)
        v = TestFunction(H.get_testspace(kind))
        return inner(v, -Div(Grad(u)) + alpha * u, sparse=True).tosparse()

    K_G = kronecker_matrix("G")
    K_GR = kronecker_matrix("GR")
    print("Galerkin:            ", K_G.shape, len(K_G.offsets), "diagonals")
    print("Galerkin-recombined: ", K_GR.shape, len(K_GR.offsets), "diagonals")
    return K_G, K_GR


@app.cell(hide_code=True)
def _(K_G, K_GR, spy):
    spy(K_G, K_GR, titles=["Galerkin", "Galerkin-recombined"], size=4)
    return


@app.cell(hide_code=True)
def _(A2, H, b2, jnp, plt):
    def plot_helmholtz():
        u_hat = A2.solve(b2, method="lu")
        X, Y = jnp.meshgrid(
            *(m.ravel() for m in H.mesh(kind="uniform", N=(60, 60))), indexing="ij"
        )
        fig, ax = plt.subplots(figsize=(4.5, 3.6))
        cs = ax.contourf(X, Y, H.evaluate_mesh(u_hat, kind="uniform", N=(60, 60)), 20)
        fig.colorbar(cs, ax=ax)
        ax.set_aspect("equal")
        ax.set_title("Helmholtz solution")
        return fig

    plot_helmholtz()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The tau method

    The tau method takes a different view of the boundary conditions. The approximation $u_N$ satisfies the boundary conditions exactly, but the equation is satisfied only up to a small polynomial remainder,

    $$
    \mathcal{L} u_N - f = \sum_{i=0}^{b-1} \tau_i \, Q_i(x),
    $$

    with one *tau polynomial* $Q_i$ for each of the $b$ boundary conditions, and unknown numbers $\tau_i$. In Lanczos' original method the tau polynomials are the $b$ highest Chebyshev polynomials, $T_{N-b}, \ldots, T_{N-1}$, so the equation is satisfied exactly in all the lower modes. That amounts to testing with $T_0, \ldots, T_{N-b-1}$. For the Dirichlet problem below $b = 2$, so the tau polynomials are $T_{N-2}$ and $T_{N-1}$, and the test functions are $T_0, \ldots, T_{N-3}$.

    Testing directly with these Chebyshev polynomials gives a dense matrix again. As for the Galerkin method, the cure is to recombine the test functions: `get_testspace("tau")` builds a basis of the same test space whose matrices are banded. The two give the same solution, since they span the same test space. We solve $-u'' + x u' = f$, again with the exact solution $\sin(\pi x)$:
    """)
    return


@app.cell
def _(Chebyshev, FunctionSpace, N, TestFunction, VD, inner, u, ud, x):
    def L_tau(w):
        return -w.diff(x, 2) + x * w.diff(x)

    def solve_tau(W):
        v_tau = TestFunction(W)
        A_tau = inner(v_tau, L_tau(u), sparse=True)
        b_tau = inner(v_tau, L_tau(ud))
        return A_tau, A_tau.solve(b_tau)

    TN = FunctionSpace(N - 2, Chebyshev.Chebyshev, system=VD.system, name="T")
    A_T, u_T = solve_tau(TN)
    A_tau, u_tau = solve_tau(VD.get_testspace("tau"))
    print("tested with T_0, ..., T_N-3:", A_T.offsets)
    print("recombined tau test space:  ", A_tau.offsets)
    return A_T, A_tau, solve_tau, u_T, u_tau


@app.cell
def _(jnp, u_T, u_tau):
    print(jnp.abs(u_tau - u_T).max())
    return


@app.cell(hide_code=True)
def _(A_T, A_tau, spy):
    spy(A_T, A_tau, titles=["Tested with $T_j$", "Recombined tau"])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Choosing the tau polynomials

    The tau polynomials are chosen with `tau_basis`: one pair `(S, k)` per boundary condition, meaning mode `k` (counted from the end if negative) of the orthogonal space `S`. `S` is a class of orthogonal spaces, like `ChebyshevU.ChebyshevU` for the Chebyshev polynomials of the second kind $U_k$, or a function that creates one, like `partial(Ultraspherical.Ultraspherical, lambda_=2)` for the ultraspherical polynomials $C^{(2)}_k$. Lanczos' method is `((Chebyshev.Chebyshev, -1), (Chebyshev.Chebyshev, -2))`, the default.

    One choice is special: it can be shown that with the tau polynomials $U_{N-2}$ and $U_{N-1}$ (`"U"` below), the tau method is identical to the Galerkin method for second-order equations with Dirichlet conditions. The two test spaces are the same, and the same as the trial space, which makes the method Galerkin (as opposed to Petrov-Galerkin where test and trial spaces differ).

    Each choice is a different method, with a slightly different solution, but all of them converge spectrally fast. For this smooth solution they all reach machine precision with $N = 20$, and the matrices stay banded. The tau polynomials must be the highest modes, though, one of degree $N - 1$ and one of degree $N - 2$ here. Lower modes, like $T_{N-4}$ and $T_{N-3}$, still give a solvable method, but its matrices are dense:
    """)
    return


@app.cell
def _(Chebyshev, ChebyshevU, Ultraspherical, partial):
    C2 = partial(Ultraspherical.Ultraspherical, lambda_=2)
    tau_bases = {
        "Lanczos T": ((Chebyshev.Chebyshev, -1), (Chebyshev.Chebyshev, -2)),
        "U": ((ChebyshevU.ChebyshevU, -1), (ChebyshevU.ChebyshevU, -2)),
        "U and C2": ((ChebyshevU.ChebyshevU, -1), (C2, -2)),
        "T, low": ((Chebyshev.Chebyshev, -3), (Chebyshev.Chebyshev, -4)),
    }
    return (tau_bases,)


@app.cell
def _(VD, jnp, lambdify, solve_tau, tau_bases, ud, x):
    for name, basis in tau_bases.items():
        A_b, u_b = solve_tau(VD.get_testspace("tau", tau_basis=basis))
        error = jnp.abs(VD.backward(u_b) - lambdify(x, ud)(VD.mesh())).max()
        print(f"{name:10s} {A_b.offsets}  error {error:.1e}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Summary

    * `FunctionSpace(N, family, bcs=...)` builds a basis that satisfies the boundary conditions, from a stencil of orthogonal polynomials that Jaxfun computes automatically. Without `bcs` it is the orthogonal space itself, and with inhomogeneous conditions a `DirectSum` with a lifting.
    * `project` computes the coefficients of an expression, and a `JAXFunction` wraps known coefficients so that the function can be used in forms.
    * `inner(..., sparse=True, kind="system")` returns the sparse matrix and the right hand side of an equation, and `A.solve(b)` solves it with a sparse LU decomposition.
    * The test space decides the sparsity. Galerkin is dense above the diagonal for Chebyshev. Galerkin-recombined, `get_testspace("GR")`, gives the same solution with banded matrices, and so does Petrov-Galerkin for its own (slightly different) solution. Polynomial coefficients widen the band by their degree.
    * In 2D the matrix is a sum of Kronecker products of banded 1D matrices, solved with `method="lu"` (factored) or `method="kron"` (assembled sparse matrix).
    * The tau method, `get_testspace("tau", tau_basis=...)`, gives banded matrices when the tau polynomials are the highest modes, of degree $N - b$ to $N - 1$, of any family.
    """)
    return


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
