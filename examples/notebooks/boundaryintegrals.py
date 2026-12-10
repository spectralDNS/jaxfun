import marimo

__generated_with = "0.23.15"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Boundary integrals

    By default `inner` integrates over the domain $\Omega$. With the keyword `boundary` it integrates over the boundary $\partial \Omega$ instead, or over parts of it. Boundary integrals are needed for boundary conditions that are imposed weakly, like the flux (Neumann) and Robin conditions that come out of an integration by parts, and for postprocessing, like the flux of a solution out of a domain.

    This notebook shows how the boundaries are named and how the outward unit normal and the surface element are found in curvilinear coordinates. It then verifies the divergence theorem, and solves Poisson's equation in a quadrilateral with weakly imposed flux and Robin conditions.
    """)
    return


@app.cell
def _():
    import jax

    jax.config.update("jax_enable_x64", True)

    import jax.numpy as jnp
    import matplotlib.pyplot as plt
    import sympy as sp
    from IPython.display import display

    from jaxfun.coordinates import get_CoordSys
    from jaxfun.galerkin import (
        Chebyshev,
        Fourier,
        FunctionSpace,
        JAXFunction,
        Legendre,
        TensorProduct,
        TestFunction,
        TrialFunction,
        inner,
    )
    from jaxfun.operators import Div, Dot, Grad
    from jaxfun.utils.common import lambdify

    return (
        Chebyshev,
        Div,
        Dot,
        Fourier,
        FunctionSpace,
        Grad,
        JAXFunction,
        Legendre,
        TensorProduct,
        TestFunction,
        TrialFunction,
        display,
        get_CoordSys,
        inner,
        jnp,
        lambdify,
        plt,
        sp,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Naming the boundaries

    A domain in Jaxfun is a tensor product of intervals, possibly mapped to a curvilinear domain. Its boundary is made of the ends of the non-periodic axes, and `boundary` names them as

    * `(axis, "left")` or `(axis, "right")`: the end of `axis` where its coordinate is smallest or largest,
    * `axis`: both ends of `axis`,
    * `"all"`: every end of every non-periodic axis,
    * a list of these, where an end named twice still counts once.

    A 1D domain has the ends `"left"` and `"right"`, and `"all"` for both. A periodic (Fourier) axis has no ends.

    With a test function, a boundary integral returns a vector or a matrix of the same form as a domain integral, so that the two can be added in a weak form. Without a test function, `inner(1, f)` returns the integral of `f` itself, as a scalar. Then the integrand must hold a `JAXFunction`, since its function space gives the domain, and also the default number of quadrature points. For example, with the constant function $1$ in a space on the rectangle $[0, 2] \times [0, 3]$, `inner` computes the lengths of the boundaries:
    """)
    return


@app.cell
def _(FunctionSpace, JAXFunction, Legendre, TensorProduct, inner, sp):
    R = TensorProduct(
        FunctionSpace(8, Legendre.Legendre, domain=(0, 2)),
        FunctionSpace(8, Legendre.Legendre, domain=(0, 3)),
        name="R",
    )
    one = JAXFunction(sp.S.One, R, name="one")
    for ends in ["all", 0, 1, (0, "left"), (1, "right"), [(0, "left"), (1, "right")]]:
        print(f"{ends!s:28}", inner(1, one, boundary=ends))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A curvilinear example domain

    Most of the examples below use the quadrilateral with corners $(0, 0)$, $(4, 0)$, $(3, 2)$ and $(0, 3)$, mapped from the reference square $(\xi, \eta) \in [-1, 1]^2$ by the bilinear map

    $$
    \mathbf{r}(\xi, \eta) = \sum_{k=0}^{3} \phi_k(\xi, \eta) \mathbf{r}_k,
    $$

    where $\mathbf{r}_k$ are the corners and $\phi_0 = (1-\xi)(1-\eta)/4$, $\phi_1 = (1+\xi)(1-\eta)/4$, $\phi_2 = (1+\xi)(1+\eta)/4$ and $\phi_3 = (1-\xi)(1+\eta)/4$. The ends of axis 0 are the edges $\xi = \pm 1$, and those of axis 1 the edges $\eta = \pm 1$. The figure below shows how the map takes each edge of the square, and the lines of constant $\xi$ and $\eta$, into the quadrilateral. The coordinate system keeps the metric as symbols ($g_{ij}$ and $g$), which is easier to read.
    """)
    return


@app.cell
def _(get_CoordSys, sp):
    xi, eta = sp.symbols("xi eta", real=True)
    corners = ((0, 0), (4, 0), (3, 2), (0, 3))
    phi = (
        (1 - xi) * (1 - eta) / 4,
        (1 + xi) * (1 - eta) / 4,
        (1 + xi) * (1 + eta) / 4,
        (1 - xi) * (1 + eta) / 4,
    )
    position = tuple(sum(p * c[k] for p, c in zip(phi, corners)) for k in range(2))
    C = get_CoordSys(
        "C",
        sp.Lambda((xi, eta), position),
        assumptions=sp.Q.positive(xi + 1)
        & sp.Q.positive(1 - xi)
        & sp.Q.positive(eta + 1)
        & sp.Q.positive(1 - eta),
        symbolic_metric=True,
    )
    xi, eta = C.base_scalars()
    return C, corners, eta, xi


@app.cell(hide_code=True)
def _(C, corners, eta, jnp, lambdify, plt, xi):
    def plot_mapping():
        fig, (ref, arrow, phys) = plt.subplots(
            1, 3, figsize=(9, 3.6), width_ratios=(1, 0.45, 1.3)
        )
        s = jnp.linspace(-1, 1, 101)

        def line(axis, c):
            end = jnp.full_like(s, c)
            q = (end, s) if axis == 0 else (s, end)
            x, y = (lambdify((xi, eta), r)(*q) for r in C.rv)
            return q, (jnp.broadcast_to(x, s.shape), jnp.broadcast_to(y, s.shape))

        for axis in (0, 1):
            for c in jnp.linspace(-0.75, 0.75, 7):
                q, r = line(axis, c)
                ref.plot(*q, color="0.8", linewidth=0.8)
                phys.plot(*r, color="0.8", linewidth=0.8)
        edges = [
            (0, -1.0, r"$\xi = -1$", "C0"),
            (0, 1.0, r"$\xi = 1$", "C1"),
            (1, -1.0, r"$\eta = -1$", "C2"),
            (1, 1.0, r"$\eta = 1$", "C3"),
        ]
        for axis, c, label, color in edges:
            q, r = line(axis, c)
            ref.plot(*q, color=color, linewidth=3, label=label)
            phys.plot(*r, color=color, linewidth=3)
        for k, (cx, cy) in enumerate(corners):
            phys.annotate(
                rf"$\mathbf{{r}}_{k}$",
                (cx, cy),
                xytext=(-14 if cx == 0 else 6, -14 if cy == 0 else 6),
                textcoords="offset points",
            )
        ref.legend(loc="center", fontsize=9)
        ref.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), xlabel=r"$\xi$", ylabel=r"$\eta$")
        ref.set_title("Reference domain")
        phys.set(xlim=(-0.6, 4.6), ylim=(-0.6, 3.6), xlabel="$x$", ylabel="$y$")
        phys.set_title("Physical domain")
        for ax in (ref, phys):
            ax.set_aspect("equal")
        arrow.axis("off")
        arrow.annotate(
            "", xy=(0.75, 0.5), xytext=(0.05, 0.5), arrowprops={"arrowstyle": "->"}
        )
        arrow.text(0.4, 0.56, r"$\mathbf{r}(\xi, \eta)$", ha="center")
        return fig

    plot_mapping()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The outward unit normal and the surface element

    The outward unit normal $\mathbf{n}$ is different on every boundary. Jaxfun therefore provides it as a placeholder `C.unit_normal` for a coordinate system `C`, written as $\mathbf{n} = n_i \mathbf{b}^i$ with unknown components $n_i$. A boundary integral replaces the components on each end it integrates over. The contravariant basis vector $\mathbf{b}^i$ is normal to the coordinate surfaces $X^i = \text{const}$ (see the notebook on curvilinear coordinates), so on the ends of axis $i$

    $$
    \mathbf{n} = \pm \frac{\mathbf{b}^i}{|\mathbf{b}^i|} = \pm \frac{\mathbf{b}^i}{\sqrt{g^{ii}}},
    $$

    with $+$ on the right end and no summation over $i$. The surface element on the same end is

    $$
    dS = \sqrt{g} \sqrt{g^{ii}} \prod_{j \ne i} dX^j.
    $$

    On the edges $\eta = \pm 1$ of the quadrilateral, where $(X^0, X^1) = (\xi, \eta)$, this is the arc length

    $$
    dS = \sqrt{g} \sqrt{g^{\eta\eta}} \, d\xi = \sqrt{g_{\xi\xi}} \, d\xi = |\mathbf{b}_{\xi}| \, d\xi,
    $$

    since $g^{\eta\eta} = g_{\xi\xi}/g$ in 2D. In 1D the surface element is a point evaluation, and in Cartesian coordinates $\mathbf{n}$ and $dS$ are the familiar $\mathbf{n} = \pm \mathbf{i}$ and $dS = dy$ on the ends $x = \text{const}$. The explicit normal and the factor of the surface element are available as `C.boundary_normal(axis, side)` and `C.boundary_measure(axis)`. `C.unit_normal` has no value outside a boundary integral, and `inner` refuses an integrand that holds it without `boundary`.

    Below are the unit normal of the quadrilateral, the normal on the edge $\eta = 1$, and the factor $dS/d\xi = \sqrt{g_{\xi\xi}}$ on the edges $\eta = \pm 1$, where $g_{\xi\xi}$ is printed as $g_{00}$.
    """)
    return


@app.cell
def _(C, display):
    display(C.unit_normal)
    display(C.boundary_normal(1, "right"))
    display(C.boundary_measure(1))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The figure shows the normals on the four edges, from `C.boundary_normal` in Cartesian components (`C.to_cartesian`, and `C.expand_metric` for the metric symbols).
    """)
    return


@app.cell(hide_code=True)
def _(C, Dot, corners, eta, jnp, lambdify, plt, xi):
    def plot_normals():
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.fill(*zip(*corners), color="0.92", edgecolor="k")
        s = jnp.linspace(-0.8, 0.8, 5)
        for axis, side in [(0, "left"), (0, "right"), (1, "left"), (1, "right")]:
            end = jnp.full_like(s, -1.0 if side == "left" else 1.0)
            q = (end, s) if axis == 0 else (s, end)
            n = C.expand_metric(C.to_cartesian(C.boundary_normal(axis, side)))
            x, y = (lambdify((xi, eta), r)(*q) for r in C.rv)
            nx, ny = (
                jnp.broadcast_to(lambdify((xi, eta), Dot(n, e).doit())(*q), s.shape)
                for e in C.get_cartesian_basis_vectors()
            )
            ax.quiver(x, y, nx, ny, color="C0", angles="xy", scale_units="xy", scale=2)
        ax.set_aspect("equal")
        ax.set_xlim(-0.8, 4.8)
        ax.set_ylim(-0.8, 3.8)
        ax.set_title("Outward unit normals")
        return ax

    plot_normals()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The divergence theorem

    For a vector field $\mathbf{F}$ the divergence theorem states that

    $$
    \int_{\Omega} \nabla \cdot \mathbf{F} \, d\Omega = \oint_{\partial \Omega} \mathbf{F} \cdot \mathbf{n} \, dS.
    $$

    With $\mathbf{F} = \nabla u$ and $u = x^2 + y^2$ the integrand on the left is $\nabla^2 u = 4$, so both sides equal four times the area $17/2$ of the quadrilateral, or $34$. We project $u$ onto a Chebyshev tensor product space and compute both sides with `inner`. The integrals are unweighted, even though the space is Chebyshev.
    """)
    return


@app.cell
def _(
    C,
    Chebyshev,
    Div,
    Dot,
    FunctionSpace,
    Grad,
    JAXFunction,
    TensorProduct,
    inner,
):
    D = FunctionSpace(8, Chebyshev.Chebyshev)
    Q = TensorProduct(D, D, system=C, name="Q")
    x, y = C.position_vector()
    u = JAXFunction(x**2 + y**2, Q, name="u")

    print("domain:  ", inner(1, Div(Grad(u))))
    print("boundary:", inner(1, Dot(Grad(u), C.unit_normal), boundary="all"))
    return u, x, y


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The flux $\nabla u \cdot \mathbf{n} = 2 \mathbf{r} \cdot \mathbf{n}$ vanishes on the two edges through the origin, $\xi = -1$ and $\eta = -1$, so all of it leaves through the other two edges:
    """)
    return


@app.cell
def _(C, Dot, Grad, inner, u):
    for edge in [(0, "left"), (0, "right"), (1, "left"), (1, "right")]:
        print(edge, inner(1, Dot(Grad(u), C.unit_normal), boundary=edge))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Periodic axes

    A periodic axis has no ends. In polar coordinates $(\theta, r)$ on the annulus $1 \le r \le 2$, with a Fourier space along $\theta$, the boundary `"all"` is the two circles $r = 1$ and $r = 2$, the ends `(1, "left")` and `(1, "right")` of the $r$-axis. Naming an end of the $\theta$-axis is an error.

    Take $u = \ln r + x^2$, where $\ln r$ is harmonic and $\nabla^2 x^2 = 2$, so that the total flux is twice the area $3\pi$, or $6\pi$. The harmonic part carries the flux $2\pi$ through both circles, inward through the inner one and outward through the outer one, and $x^2$ adds $-2\pi$ and $8\pi$. The fluxes through `"all"`, the inner circle and the outer circle, divided by $\pi$, are therefore $6$, $-4$ and $10$. They are complex, since the Fourier basis is, but the imaginary parts are round-off.
    """)
    return


@app.cell
def _(
    Dot,
    Fourier,
    FunctionSpace,
    Grad,
    JAXFunction,
    Legendre,
    TensorProduct,
    get_CoordSys,
    inner,
    jnp,
    sp,
):
    theta, r = sp.symbols("theta r", real=True, positive=True)
    P = get_CoordSys("P", sp.Lambda((theta, r), (r * sp.cos(theta), r * sp.sin(theta))))
    A = TensorProduct(
        FunctionSpace(8, Fourier.Fourier),
        FunctionSpace(24, Legendre.Legendre, domain=(1, 2)),
        system=P,
        name="A",
    )
    theta, r = P.base_scalars()
    ua = JAXFunction(sp.log(r) + (r * sp.cos(theta)) ** 2, A, name="u")

    flux = Dot(Grad(ua), P.unit_normal)
    for circle in ["all", (1, "left"), (1, "right")]:
        print(f"{circle!s:12}", inner(1, flux, boundary=circle) / jnp.pi)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Weak flux and Robin conditions

    Now solve Poisson's equation in the quadrilateral,

    $$
    \begin{align}
    -\nabla^2 u &= f && \text{in } \Omega, \\
    u &= u_D && \text{on } \xi = \pm 1, \\
    \nabla u \cdot \mathbf{n} &= k && \text{on } \eta = -1, \\
    \nabla u \cdot \mathbf{n} + \alpha u &= h && \text{on } \eta = 1.
    \end{align}
    $$

    The Dirichlet condition is built into the trial space as usual. The two other conditions fix the normal derivative, but on this quadrilateral the edges $\eta = \pm 1$ are not orthogonal to the coordinate lines $\xi = \text{const}$, so that

    $$
    \nabla u \cdot \mathbf{n} = \pm \frac{g^{\eta \xi} \partial_\xi u + g^{\eta \eta} \partial_\eta u}{\sqrt{g^{\eta \eta}}}
    $$

    also holds the derivative along the edge, $\partial_\xi u$. A Neumann condition `"N"` in a function space fixes $\partial_\eta u$ only, and cannot impose this. Instead, multiply the equation by a test function $v$ and integrate by parts. In several dimensions this is Green's first identity, which is the divergence theorem applied to the product rule $\nabla \cdot (v \nabla u) = v \nabla^2 u + \nabla u \cdot \nabla v$:

    $$
    \int_{\Omega} v \, \nabla^2 u \, d\Omega = \oint_{\partial\Omega} v \, \nabla u \cdot \mathbf{n} \, dS - \int_{\Omega} \nabla u \cdot \nabla v \, d\Omega.
    $$

    With $-\nabla^2 u = f$ this gives

    $$
    (\nabla u, \nabla v) - \oint_{\partial\Omega} v \, \nabla u \cdot \mathbf{n} \, dS = (f, v).
    $$

    The test functions vanish on the Dirichlet edges $\xi = \pm 1$, since a test space is always homogeneous, and on the two other edges the boundary conditions give the normal derivative. The weak form is then

    $$
    (\nabla u, \nabla v) + \alpha \int_{\eta = 1} u v \, dS = (f, v) + \int_{\eta = -1} k v \, dS + \int_{\eta = 1} h v \, dS,
    $$

    where the two boundary conditions are imposed weakly, through the boundary integrals.

    ### Separable forms

    The integrals hold the surface element $\sqrt{g}$, and since $g^{ij} = \operatorname{adj}(g)_{ij} / g$, with $\operatorname{adj}(g)$ the adjugate of the metric tensor (see the notebook on curvilinear coordinates), the first one is

    $$
    (\nabla u, \nabla v) = \int \frac{\operatorname{adj}(g)_{ij}}{\sqrt{g}} \, \partial_i u \, \partial_j v \, d\xi \, d\eta.
    $$

    For the bilinear map $g_{ij}$ is polynomial and $\sqrt{g} = (17 - 4\xi - 3\eta)/8$ is linear, but $1/\sqrt{g}$ is not a separable function (i.e., not a function of $\xi$ times a function of $\eta$). `inner` then returns a `TensorMatrix`, a dense operator on all the coefficients, rather than a sum of Kronecker products (`TPMatrices`). The remedy is to test with $w = g v$ instead of $v$. Then

    $$
    (\nabla u, \nabla w) = \int \operatorname{adj}(g)_{ij} \, \partial_i u \left( \sqrt{g} \, \partial_j v + 2 v \, \partial_j \sqrt{g} \right) d\xi \, d\eta,
    $$

    where every term is a polynomial, and a sum of separable terms. A single power of $\sqrt{g}$ is not enough, since the derivative of $\sqrt{g} v$ brings back $\partial_j \sqrt{g} / \sqrt{g}$. The weak form becomes

    $$
    (\nabla u, \nabla w) + \alpha \int_{\eta = 1} u w \, dS = (f, w) + \int_{\eta = -1} k w \, dS + \int_{\eta = 1} h w \, dS, \quad w = g v.
    $$

    The test functions $w$ differ from the trial functions, so this is a Petrov-Galerkin method. It is still consistent, since the exact solution satisfies the weak form for every $w$, and $w$ vanishes on the Dirichlet edges like $v$. In code, $w$ is `C.sg**2 * v`.

    Testing with $w = g v$ amounts to integration by parts in an inner product weighted with $g$, much like the weight $1/\sqrt{1 - \xi^2}$ of a Chebyshev basis. The weight $g$ is smooth and positive up to the boundary, so the boundary integrals with $w$ exist. It is also part of $w$, so `Grad(w)` differentiates it along with $v$.

    Along $\eta$ the basis has no boundary condition, so it spans all polynomials of degree less than $M$. We use the integrated Legendre basis, `get_recombined("integrated")`, which spans the same space as the plain Legendre basis, but the derivative of each basis function is a single Legendre polynomial. All the matrices along $\eta$ are then banded, whereas the stiffness matrices are dense in the plain Legendre basis, whatever the test space.

    The manufactured solution $u_e = \sin(x/2) \cos(y/3) + xy/4$ gives the data $f$, $u_D$, $k$ and $h$, with $\alpha = 2$. The bilinear boundary term also gets a contribution from the lifting of the Dirichlet data, so it is assembled with `kind="system"`, like the domain integral.
    """)
    return


@app.cell
def _(
    C,
    Div,
    Dot,
    FunctionSpace,
    Grad,
    Legendre,
    TensorProduct,
    TestFunction,
    TrialFunction,
    inner,
    sp,
    x,
    xi,
    y,
):
    # doit writes x and y in xi and eta, for the boundary data and lambdify
    ue = (sp.sin(x / 2) * sp.cos(y / 3) + x * y / 4).doit()
    alpha = 2

    def solve(M):
        bcs = {"left": {"D": ue.subs(xi, -1)}, "right": {"D": ue.subs(xi, 1)}}
        V = TensorProduct(
            FunctionSpace(M, Legendre.Legendre, bcs),
            FunctionSpace(M, Legendre.Legendre).get_recombined("integrated"),
            system=C,
            name="V",
        )
        u, v = TrialFunction(V, name="u"), TestFunction(V, name="v")
        w = C.sg**2 * v
        n = C.unit_normal
        # (grad u, grad w) - (f, w), with f = -div(grad(ue))
        A, b = inner(Dot(Grad(u), Grad(w)) + w * Div(Grad(ue)), kind="system")
        Ar, br = inner(alpha * u * w, boundary=(1, "right"), kind="system")
        k = inner(w, Dot(Grad(ue), n), boundary=(1, "left"), kind="linear")
        h = inner(
            w, Dot(Grad(ue), n) + alpha * ue, boundary=(1, "right"), kind="linear"
        )
        S = A + Ar
        return V, S, S.solve(b + br + k + h)

    V, S, uh = solve(20)
    print(type(S).__name__, "with", len(S.tpmats), "terms")
    return V, alpha, ue, uh


@app.cell(hide_code=True)
def _(V, eta, jnp, lambdify, plt, ue, uh, xi):
    def plot_solution(N=60):
        X, Y = V.mesh(kind="uniform", N=(N, N))
        xc, yc = V.cartesian_mesh(kind="uniform", N=(N, N))
        uj = V.evaluate_mesh(uh, kind="uniform", N=(N, N))
        error = float(jnp.abs(uj - lambdify((xi, eta), ue)(X, Y)).max())
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.colorbar(ax.contourf(xc, yc, uj, levels=20), ax=ax)
        edges = [
            ((0, slice(None)), "k", "Dirichlet"),
            ((-1, slice(None)), "k", None),
            ((slice(None), 0), "C0", "flux"),
            ((slice(None), -1), "C3", "Robin"),
        ]
        for edge, color, label in edges:
            ax.plot(xc[edge], yc[edge], color=color, linewidth=3, label=label)
        ax.legend(loc="upper right")
        ax.set_aspect("equal")
        ax.set_xlim(-0.3, 4.3)
        ax.set_ylim(-0.3, 3.3)
        ax.set_title(f"Solution, max error {error:.1e}")
        return ax

    plot_solution()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Postprocessing

    The solution can be integrated as well, once it is wrapped in a `JAXFunction` $U$. Its total flux out of the domain equals the integral of its Laplacian, and the mean of the Robin condition on $\eta = 1$ matches that of the data $h$. An integrand of `inner(1, ...)` must hold a `JAXFunction`, so to integrate $h$ the exact solution is projected first.
    """)
    return


@app.cell
def _(C, Div, Dot, Grad, JAXFunction, V, alpha, inner, ue, uh):
    U = JAXFunction(uh, V, name="U")
    O = V.get_orthogonal()
    e = JAXFunction(ue, O, name="e")
    n = C.unit_normal

    print("total flux:           ", inner(1, Dot(Grad(U), n), boundary="all"))
    print("integral of Laplacian:", inner(1, Div(Grad(U))))
    print(
        "Robin, solution:      ",
        inner(1, Dot(Grad(U), n) + alpha * U, boundary=(1, "right")),
    )
    print(
        "Robin, data h:        ",
        inner(1, Dot(Grad(e), n) + alpha * e, boundary=(1, "right")),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Summary

    * `inner(..., boundary=...)` integrates over the ends of the non-periodic axes: `(axis, side)`, `axis`, `"all"` or a list of these, and `"left"`, `"right"` or `"all"` in 1D.
    * `C.unit_normal` is the outward unit normal, $\pm \mathbf{b}^i / |\mathbf{b}^i|$ on the ends of axis $i$, and the surface element is $\sqrt{g} \sqrt{g^{ii}} \prod_{j \ne i} dX^j$. Both follow from the metric of the coordinate system, also for curvilinear coordinates.
    * A boundary integral with test (and trial) functions has the same form as a domain integral, and the two are added to impose flux and Robin conditions weakly. We use Legendre for problems that are solved using integration by parts.
    * A smooth weight can go into the test function instead. On a mapped domain a power of $\sqrt{g}$, like $w = g v$ on the quadrilateral, can make the forms separable.
    * Without a test function, `inner(1, f)` returns the integral of `f` over the domain or the boundary, unweighted for every family. `f` must hold a `JAXFunction`, which gives the domain and the default number of quadrature points.
    * Boundary integrals of expressions that are nonlinear in a `JAXFunction` are not supported yet.
    """)
    return


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
