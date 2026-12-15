import marimo

__generated_with = "0.23.15"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Function spaces and sparse solvers

    This notebook is a user guide to the function spaces of Jaxfun, and to how they work together when an equation is solved. It starts with a single function space, its basis functions and the functions that live in it. It then turns to the choice of test functions, which decides how sparse the matrices of an equation become, and ends with a 2D Helmholtz problem and a look at the tau method.

    ## The spectral Galerkin method in a nutshell

    We look for an approximation to the solution $u(x)$ of a differential equation $\mathcal{L} u = f$, written as a sum of $N$ known basis functions $\phi_j(x)$,

    $$
    u_N(x) = \sum_{j=0}^{N-1} \hat{u}_j \phi_j(x).
    $$

    The unknowns are the coefficients $\hat{u}_j$. To find them, we require that the residual $\mathcal{L} u_N - f$ is orthogonal to $N$ test functions $\psi_i$:

    $$
    (\mathcal{L} u_N - f, \psi_i)_\omega = 0, \quad i = 0, 1, \ldots, N-1,
    $$

    where $(a, b)_\omega = \int a \, b \, \omega \, dx$ is an inner product with weight $\omega(x)$. This is a linear system $A \hat{u} = b$ with

    $$
    A_{ij} = (\mathcal{L} \phi_j, \psi_i)_\omega, \qquad b_i = (f, \psi_i)_\omega.
    $$

    The functions $\phi_j$ are the *trial functions*, and they span the *trial space*. The functions $\psi_i$ are the *test functions*, and they span the *test space*. When the two spaces are the same, the method is a Galerkin method, even if the test functions $\psi_i$ differ from the trial functions $\phi_i$: only the space they span matters. Otherwise it is a Petrov-Galerkin method. In Jaxfun, `TrialFunction` and `TestFunction` are placeholders for $\phi_j$ and $\psi_i$, and `inner` computes the matrix $A$ and the vector $b$.

    How fast $A \hat{u} = b$ can be solved depends on how many of the entries $A_{ij}$ are zero. The basis functions in this notebook are polynomials, and with a good choice of trial and test functions the matrices are *banded*: only a few diagonals are nonzero. A banded system of size $N$ is solved in $\mathcal{O}(N)$ operations, against $\mathcal{O}(N^3)$ for a dense one.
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
        TensorProduct,
        TestFunction,
        TrialFunction,
        Ultraspherical,
        inner,
        inner_items,
        project,
    )
    from jaxfun.operators import Div, Grad, Constant
    from jaxfun.utils.common import lambdify

    return (
        Chebyshev,
        ChebyshevU,
        Constant,
        Div,
        FunctionSpace,
        Grad,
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

    Jaxfun makes use of two families of orthogonal spaces: orthogonal polynomials and Fourier exponentials. The full list of spaces available is

    - Fourier exponentials in reference domain = [0, 2$\pi$]
        - Fourier (for complex problems)
        - RFourier (for real problems)
    - Jacobi polynomials with parameters $\alpha, \beta$, reference domain = [-1, 1] and weight $\omega=(1-x)^{\alpha}(1+x)^{\beta}$
        - Jacobi $J^{(\alpha,\beta)}_k$
        - Ultraspherical $C^{(\lambda)}_k \sim J_k^{(\alpha, \alpha)} = Q^{(\alpha)}_k$, with $\lambda=\alpha+\frac{1}{2}$ and $\alpha=\beta$. Default normalization is regular [Gegenbauer](https://en.wikipedia.org/wiki/Gegenbauer_polynomials) polynomials.
        - ChebyshevU $U_k = C^{(1)}_k \sim Q^{(1/2)}_k$. Chebyshev polynomials of second kind.
        - Chebyshev $T_k = \frac{k}{2}\lim\limits_{q\rightarrow 0}\frac{1}{q}C^{(q)}_k \sim Q^{(-1/2)}_k$ or simply $T_k(x) = \cos(k \cos^{-1}(x))$. Chebyshev polynomials of first kind.
        - Legendre $L_k = C^{(1/2)}_k=Q^{(0)}_k$.

    Below is the space of the first $N$ Chebyshev polynomials $T_j(x)$, on the domain $[-1, 1]$:
    """)
    return


@app.cell
def _(Chebyshev, FunctionSpace):
    T = FunctionSpace(8, Chebyshev.Chebyshev, name="T")
    print("dim =", T.dim, T.domain)
    return (T,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Chebyshev polynomials are orthogonal in the inner product with weight $\omega(x) = 1/\sqrt{1-x^2}$, so the mass matrix $(T_j, T_i)_\omega$ is diagonal. Legendre polynomials (`Legendre.Legendre`) have weight $\omega = 1$. Every inner product that `inner` computes for these spaces uses the weight of the family. Note that the reference domain for these polynomials is $[-1, 1]$, but you can also create a space for any finite domain $[a, b], a < b$ on the real line (use `domain=(a, b)` when creating the space) and a mapping will then occur under the hood. All orthogonal polynomials are derived from the class `Jacobi`.

    The mass matrix of the space `T` is computed below, where `inner` returns a sparse `DiagonalMatrix` holding only its main diagonal (offsets = (0,)):
    """)
    return


@app.cell
def _(T, TestFunction, TrialFunction, inner):
    M = inner(TestFunction(T), TrialFunction(T), sparse=True)
    print(M)
    print(M.diagonal())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Boundary conditions and the stencil

    An orthogonal polynomial does not satisfy boundary conditions by itself. Jaxfun therefore builds a basis that does, by combining a few neighbouring orthogonal polynomials:

    $$
    \phi_j(x) = \sum_{k} s_k(j) \, T_{j+k}(x), \quad j = 0, 1, \ldots, N-b-1,
    $$

    where $b$ is the number of boundary conditions. Note that $k$ is a shift, not a column index: $s_k(j)$ is the coefficient of $T_{j+k}$ in $\phi_j$, and in the stencil matrix $S$ shown below it is the entry $S_{j, j+k}$, on the $k$'th diagonal above the main one. The coefficients $s_k(j)$ are called the *stencil*, and Jaxfun computes them automatically from the boundary conditions, which are given as a dictionary. Each end of the domain, `"left"` and `"right"`, gets a dictionary of conditions:

    * `"D"`: Dirichlet, the value $u$,
    * `"N"`: Neumann, the derivative $u'$, and `"N2"`, `"N3"`, ... for higher derivatives,
    * `"R"`: Robin, $u + \alpha u'$, given as the tuple `(alpha, value)`.

    With homogeneous Dirichlet conditions $u(\pm 1) = 0$ the stencil is the famous $\phi_j = T_j - T_{j+2}$. `stencil.rule` is a dictionary. Each key is a shift $k$, and its value is the coefficient $s_k(n)$, an expression in the row $n$. The rule `{0: 1, 2: -1}` below thus reads $\phi_n = 1 \cdot T_{n+0} - 1 \cdot T_{n+2}$:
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
    The dimension is $N - 2 = 6$, since two of the $N$ degrees of freedom are used up by the boundary conditions. The stencil is also available as a sparse matrix `S`, where row $j$ holds the coefficients of $\phi_j$ in the Chebyshev basis:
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

    With nonzero boundary values, say $u(-1) = 1$ and $u(1) = 2$, Jaxfun splits the solution into two parts using a homogeneous function and a lifting, $u = u_0 + u_b$. The lifting $u_b$ is a fixed function with the correct boundary values. Here it is $u_b = 1 \cdot \frac{1}{2}(1-x) + 2 \cdot \frac{1}{2}(1+x)$, a combination of the two functions of the lifting space $D_b = \text{span}\{\frac{1}{2}(1-x), \frac{1}{2}(1+x)\}$ (type `BCGeneric`). The unknown part $u_0$ lies in the homogeneous Dirichlet space $D_0 = \text{span}\{T_j - T_{j+2}\}_{j=0}^{5}$ (type `Composite`). `FunctionSpace` returns the pair as a `DirectSum` $D = D_0 \oplus D_b$. The coefficients of $u_b$ are fixed by the boundary data, so only the 6 coefficients of $u_0$ are unknown. The dimension of $D$ is $6 + 2 = 8$, which is `D.dim`, whereas `D.num_dofs` is 6, the number of unknowns. The lifting is added when the function is evaluated.
    """)
    return


@app.cell
def _(Chebyshev, FunctionSpace):
    D = FunctionSpace(
        8, Chebyshev.Chebyshev, bcs={"left": {"D": 1}, "right": {"D": 2}}, name="D"
    )
    print(type(D).__name__, [type(s).__name__ for s in D.basespaces])
    print(f"dimension = {D.dim},", f"unknown = {D.num_dofs}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Functions in a space

    A function in a space is given by its coefficients. `project` computes the coefficients of a SymPy expression, here $u(x) = (1 - x^2) e^{x}$, in any given space. The coordinate $x$ is found with `base_scalars()`. All the 1D spaces in this notebook use the same Cartesian coordinate system, `R1`, so this $x$ is used for all of them. The 2D spaces below have their own system, `R2`, with the coordinates $x$ and $y$.
    """)
    return


@app.cell
def _(T, V, project, sp):
    (x,) = T.system.base_scalars()
    ue = (1 - x**2) * sp.exp(x)
    uh = project(ue, V)
    print(uh)
    return ue, uh, x


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Projection is a Galerkin problem: find $u_h \in V$ such that $(u_h - u_e, v)_{\omega} = 0$ for all $v \in V$. So alternatively you can hard-code the projection as:
    """)
    return


@app.cell
def _(TestFunction, TrialFunction, V, inner, ue):
    def hardcoded_project(ue, V):
        A, b = inner(TestFunction(V), TrialFunction(V) - ue, kind="system")
        return A.solve(b)

    print(hardcoded_project(ue, V))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In the examples above `project` and `inner` are computed with interpolation on quadrature points. That means for each $v=\psi_i$ we compute $(u_e, \psi_i)_{\omega} = \sum_{k=0}^{N-1}u_e(x_k) \psi_i(x_k) w_k \approx \int_{\Omega} u_e(x) \psi_i(x) \omega(x) \,dx$, where $x_k$ and $w_k$ are the quadrature points and weights of `T` (same as for `V`). Since $u_e(x)$ is not a polynomial this quadrature is not exact. An alternative projection, `kind="L2"`, integrates accurately instead, refining the quadrature until the result settles:
    """)
    return


@app.cell
def _(V, project, ue):
    uhe = project(ue, V, kind="L2")
    return (uhe,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The result will be slightly different from `uh`:
    """)
    return


@app.cell
def _(uh, uhe):
    print(uh - uhe)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Exact integration is required for a method to be classified as *spectral Galerkin*, whereas the alternative, where the integrals are computed with quadrature, is referred to as *Galerkin with numerical integration* (G-NI). The difference between the two is normally small, and of the order of the projection error. Hence it is more common to use G-NI. Note that the regular `inner` can be computed more exactly than default by providing more quadrature points through the keyword argument, for example `inner(ue, v, num_quad_points=2*N)`.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Solving an equation

    Consider Poisson's equation with homogeneous Dirichlet conditions,

    $$
    -u'' = f, \quad x \in (-1, 1), \qquad u(\pm 1) = 0,
    $$

    with $f = \pi^2 \sin(\pi x)$, so that the exact solution is $u = \sin(\pi x)$. The boundary conditions are built into the space of the `TrialFunction`, so the only thing left to do is to compute the matrix $A_{ij} = (-\phi_j'', \psi_i)_\omega$ and the vector $b_i = (f, \psi_i)_\omega$. With `sparse=True` the matrix is a `DiaMatrix`, which stores only its nonzero diagonals, and `A.solve(b)` solves the system with a sparse LU decomposition.

    We first test with the trial space itself, the Galerkin method:
    """)
    return


@app.cell
def _(Chebyshev, FunctionSpace, dirichlet, sp, x):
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
    print(A_G)
    return A_G, u, u_G


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The solution is accurate to machine precision in all quadrature points:
    """)
    return


@app.cell
def _(VD, jnp, lambdify, u_G, ud, x):
    print(jnp.abs(VD.backward(u_G) - lambdify(x, ud)(VD.mesh())).max())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The matrix above is not sparse. Its nonzero diagonals have offsets $0, 2, 4, \ldots$: everything above the diagonal is filled (every other diagonal, by symmetry). This is a well known property of Chebyshev polynomials. The weight $1/\sqrt{1-x^2}$ does not work well with the Galerkin test functions $\phi_i$, and for an $N \times N$ system the cost of the solve grows like $N^2$ or worse.

    ### Inhomogeneous boundary conditions

    The same equation with the boundary conditions $u(-1) = 0$ and $u'(1) = -\pi$ has the same solution, $\sin(\pi x)$. The conditions go into the `bcs` dictionary, and since $u'(1) \ne 0$, `FunctionSpace` returns a `DirectSum` with a lifting, as described above. The code is otherwise the same. The lifting is known, so its contribution moves to the right hand side, which `kind="system"` returns as $b$:
    """)
    return


@app.cell
def _(
    Chebyshev,
    FunctionSpace,
    N,
    TestFunction,
    TrialFunction,
    f,
    inner,
    sp,
    x,
):
    mixed = {"left": {"D": 0}, "right": {"N": -sp.pi}}
    VM = FunctionSpace(N, Chebyshev.Chebyshev, bcs=mixed, name="VM")
    um = TrialFunction(VM)
    vm = TestFunction(VM)
    A_M, b_M = inner(vm, um.diff(x, 2) + f, sparse=True, kind="system")
    u_M = A_M.solve(b_M)
    return VM, u_M


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The solution is again close to machine precision, here measured on uniform points in the domain:
    """)
    return


@app.cell
def _(VM, jnp, lambdify, sp, u_M, x):
    X = jnp.linspace(-1, 1, 101)
    print(jnp.abs(VM.evaluate(X, u_M) - lambdify(x, sp.sin(sp.pi * x))(X)).max())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Choosing the test functions

    The trial functions are fixed by the boundary conditions, but the test functions are ours to choose. `get_testspace(kind)` returns a test space for the trial space:

    * `"G"`, Galerkin: the trial space itself, $\psi_i = \phi_i$.
    * `"PG"`, Petrov-Galerkin: polynomials $\psi_i$ chosen so that the highest derivative becomes as simple as possible. They are of higher degree than the trial functions, and the test space differs from the trial space. The test functions for a problem with $q$ boundary conditions are $\psi_i \sim (1-x^2)^{q} \partial^q Q^{(\alpha)}_{i+q}$ with appropriate scaling. For Chebyshev, this approach is identical to the ultraspherical method of Olver and Townsend (A fast and well-conditioned spectral method, SIAM Rev., 55 (2013), pp. 462–489).
    * `"GR"`, Galerkin-recombined: the Petrov-Galerkin functions, with the last few, those of too high degree, swapped for trial functions. The test space is then again the trial space, only with a different basis. So it is the Galerkin method, with the same solution, but with the sparsity of Petrov-Galerkin. The test functions are thus $\psi_i \sim (1-x^2)^{q} \partial^q Q^{(\alpha)}_{i+q}$ for $0 \le i \lt N-2q$ and $\psi_i \sim \phi_i$ for $N-2q \le i \lt N-q$.
    * `"tau"`: the tau method, see below.

    An important point: the solution depends only on the space spanned by the test functions, not on the particular basis. Changing the basis of the test space changes the rows of $A$ by a linear recombination, which changes the sparsity of the matrix, but not the solution. This is why the Galerkin-recombined method is still a Galerkin method: its test functions are different from the trial functions, but they span the same space. Here are the test spaces of the Dirichlet space:
    """)
    return


@app.cell
def _(VD):
    for kind in ("G", "PG", "GR", "tau"):
        print(f"{kind:4s}", type(VD.get_testspace(kind, fun_str="psi")).__name__)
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
    print(A_GR)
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

    A function space in several dimensions is a tensor product of 1D spaces. If we use the same space `V` in both $x$ and $y$ directions, we get the tensor product space $W = V \otimes V$. We represent a function $u(x, y)$ in $W$ as

    $$
    u(x, y) = \sum_{k=0}^{N-3} \sum_{l=0}^{N-3} \hat{u}_{kl} \phi_k(x) \phi_l(y).
    $$

    where the coefficients form a 2D array $\hat{u}_{kl} \in \mathbb{R}^{(N-2) \times (N-2)}$, since $V$ has dimension $N - 2$. Here, for simplicity, we call the 2D trial and test functions

    $$
    \phi_k(x) \phi_l(y) \quad \text{and} \quad \psi_i(x) \psi_j(y).
    $$

    We solve the Helmholtz equation on the square $[-1, 1]^2$,

    $$
    -\nabla^2 u + \alpha u = f, \qquad u = 0 \text{ on the boundary},
    $$

    with $\alpha = 10$.

    ### How the 2D matrix is built

    The Laplacian is $\nabla^2 u = \partial^2 u / \partial x^2 + \partial^2 u / \partial y^2$. Since the basis functions are products, each term of the equation splits into a product of two 1D integrals, one along each axis. For the first term

    $$
    \left(-\frac{\partial^2}{\partial x^2} \big(\phi_k(x) \phi_l(y)\big), \psi_i(x) \psi_j(y)\right)_\omega = \underbrace{(-\phi_k'', \psi_i)_\omega}_{S_{ik}} \, \underbrace{(\phi_l, \psi_j)_\omega}_{M_{jl}},
    $$

    where $S$ is the 1D stiffness matrix and $M$ the 1D mass matrix. The matrix with the entries $S_{ik} M_{jl}$, row $(i, j)$ and column $(k, l)$, is the Kronecker (tensor) product $S \otimes M$. The three terms of the Helmholtz equation therefore give

    $$
    A = S \otimes M + M \otimes S + \alpha \, M \otimes M,
    $$

    where the first factor of each product acts along $x$ and the second along $y$. Jaxfun never forms the large 2D matrix. It keeps the small 1D matrices, and applies them one axis at a time.

    To look at the matrices, take a small Dirichlet space with $N = 8$ and Galerkin-recombined test functions. Here are the two 1D matrices $S$ and $M$:
    """)
    return


@app.cell
def _(
    Chebyshev,
    Constant,
    FunctionSpace,
    TestFunction,
    TrialFunction,
    dirichlet,
    inner,
    x,
):
    D8 = FunctionSpace(8, Chebyshev.Chebyshev, bcs=dirichlet, name="D8")
    u1 = TrialFunction(D8)
    v1 = TestFunction(D8.get_testspace("GR"))
    alpha = Constant("alpha", 10)
    S1 = inner(v1, -u1.diff(x, 2), sparse=True)
    M1 = inner(v1, u1, sparse=True)
    print(S1.todense())
    print(M1.todense().round(3))
    return D8, M1, S1, alpha


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `inner_items` returns the terms of a form before they are added. Each term is a `TPMatrix`, a Kronecker product with one 1D matrix per axis. The helper `describe` (hidden) names each 1D matrix by comparing it with $S$ and $M$ (`proportionality` finds the scalar factor $c$ when a matrix equals $c$ times another). As expected, the Helmholtz equation gives three terms:
    """)
    return


@app.cell(hide_code=True)
def _(M1, S1, alpha):
    def describe(tp):
        names = {"S": S1, "M": M1, f"(S + {alpha} M)": S1 + M1.scale(alpha.val)}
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
    u8 = TrialFunction(H8, name="u")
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
    return H, uh2, xh, yh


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

    Both give the same solution to machine precision:
    """)
    return


@app.cell
def _(A2, H, b2, jnp, lambdify, uh2, xh, yh):
    exact = lambdify((xh, yh), uh2)(*H.mesh())
    for method in ("lu", "kron"):
        u_hat = A2.solve(b2, method=method, kron_method="banded", auto_threshold=3000)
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

    Testing directly with these Chebyshev polynomials gives a dense matrix again. As for the Galerkin method, the cure is to recombine the test functions: `get_testspace("tau")` builds a basis of the same test space whose matrices are banded. The two give the same solution, since they span the same test space. We solve $-u'' + x u' = f$, again with the exact solution `ud` = $\sin(\pi x)$, using the trial function `u` in the Dirichlet space `VD`:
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

    TN = FunctionSpace(N - 2, Chebyshev.Chebyshev, name="T")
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
    spy(A_T, A_tau, titles=["Tested with $T_i$", "Recombined tau"])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Choosing the tau polynomials

    The tau polynomials are chosen with `tau_basis`: one pair `(S, k)` per boundary condition, meaning mode `k` (counted from the end if negative) of the orthogonal space `S`. `S` is a class of orthogonal spaces, like `ChebyshevU.ChebyshevU` for the Chebyshev polynomials of the second kind $U_k$, or a function that creates one, like `partial(Ultraspherical.Ultraspherical, lambda_=2)` for the ultraspherical polynomials $C^{(2)}_k$. Lanczos' method is `((Chebyshev.Chebyshev, -1), (Chebyshev.Chebyshev, -2))`, the default.

    One choice is special: it can be shown that with the tau polynomials $U_{N-2}$ and $U_{N-1}$ (`"U"` below), the tau method is identical to the Galerkin method for second-order equations with Dirichlet conditions. The two test spaces are the same, and the same as the trial space, which makes the method Galerkin (as opposed to Petrov-Galerkin where test and trial spaces differ).

    Each choice is a different method, with a slightly different solution, but all of them converge spectrally fast. For this smooth solution they all reach machine precision with $N = 20$, and the matrices stay banded. The tau polynomials must be the highest modes, though, one of degree $N - 1$ and one of degree $N - 2$ here.
    """)
    return


@app.cell
def _(Chebyshev, ChebyshevU, Ultraspherical, partial):
    C2 = partial(Ultraspherical.Ultraspherical, lambda_=2)
    tau_bases = {
        "Lanczos T": ((Chebyshev.Chebyshev, -1), (Chebyshev.Chebyshev, -2)),
        "U": ((ChebyshevU.ChebyshevU, -1), (ChebyshevU.ChebyshevU, -2)),
        "U and C2": ((ChebyshevU.ChebyshevU, -1), (C2, -2)),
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
    * `project` computes the coefficients of an expression.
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
