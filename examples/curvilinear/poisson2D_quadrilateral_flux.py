r"""
Solve Poisson's equation in a generic quadrilateral with a physical flux
(Neumann) condition on two of its edges.

The quadrilateral is the bilinear map of the reference square
(xi, eta) in [-1, 1]^2. Solve::

    -div(grad(u)) = f            in the quadrilateral,
    u = g                        on the edges xi = -1 and xi = 1,
    grad(u).n = h                on the edges eta = -1 and eta = 1,

where n is the outward unit normal. The edges of this quadrilateral are not
orthogonal, so n is not parallel to the covariant basis vector b_eta and the
flux involves both du/dxi and du/deta. A tensor product basis can only fix
du/deta (that is what "N" does), so the flux is imposed weakly instead.
Integrating by parts gives::

    (grad(u), grad(v)) = (f, v) + int_{eta=-1,1} h v ds,

with no condition on the eta axis of the trial or test space. The boundary
integral is ``inner(..., boundary=1)``, over both ends of axis 1, and ``C.unit_normal``
is the outward unit normal on each of them. Legendre, because the weak form
needs integration by parts without a weight.
"""

import os
import sys

import jax.numpy as jnp
import matplotlib.pyplot as plt
import sympy as sp
from jax import Array

from jaxfun.coordinates import get_CoordSys
from jaxfun.galerkin.arguments import TestFunction, TrialFunction
from jaxfun.galerkin.functionspace import FunctionSpace
from jaxfun.galerkin.inner import inner
from jaxfun.galerkin.Legendre import Legendre
from jaxfun.galerkin.tensorproductspace import TensorProduct
from jaxfun.operators import Div, Dot, Grad
from jaxfun.utils.common import lambdify, ulp

xi, eta = sp.symbols("xi,eta", real=True)


def bilinear_map(nodes, xi, eta):
    """Map the reference square [-1, 1]^2 onto the quadrilateral with given nodes."""
    nodes = [tuple(sp.nsimplify(c, rational=True) for c in p) for p in nodes]
    phi = (
        (1 - xi) * (1 - eta) / 4,
        (1 + xi) * (1 - eta) / 4,
        (1 + xi) * (1 + eta) / 4,
        (1 - xi) * (1 + eta) / 4,
    )
    return sp.Lambda(
        (xi, eta), tuple(sum(phi[i] * nodes[i][k] for i in range(4)) for k in range(2))
    )


nodes = ((0, 0), (4, 0), (3, 2), (0, 3))
C = get_CoordSys(
    "C",
    bilinear_map(nodes, xi, eta),
    assumptions=sp.Q.positive(xi + 1)
    & sp.Q.positive(1 - xi)
    & sp.Q.positive(eta + 1)
    & sp.Q.positive(1 - eta),
    symbolic_metric=True,
)

# Method of manufactured solution, with different flux data on the two edges
xi, eta = C.base_scalars()
ue = sp.sin(xi + sp.Rational(1, 2)) * sp.exp(sp.Rational(7, 10) * eta) + xi * eta**2

M = 24
bcsx = {"left": {"D": ue.subs(xi, -1)}, "right": {"D": ue.subs(xi, 1)}}
D0 = FunctionSpace(M, Legendre, bcsx, name="D0", fun_str="phi")
D1 = FunctionSpace(M, Legendre, name="D1", fun_str="psi")  # no condition
P1 = D1.get_testspace("GR")  # basis recombination, but still span(D1) = span(P1)
T = TensorProduct(D0, P1, system=C, name="T")

v = TestFunction(T, name="v")
u = TrialFunction(T, name="u")

w = v * C.sg**2
# (grad(u), grad(v)) - (f, v) with f = -div(grad(ue))
A, b = inner(Dot(Grad(u), Grad(w)) + w * Div(Grad(ue)), sparse=True, kind="system")
# int_{eta=-1,1} h v ds with h = grad(ue).n
bn = inner(w, Dot(Grad(ue), C.unit_normal), boundary=1, kind="linear")
assert isinstance(b, Array) and isinstance(bn, Array)  # one field

uh = A.solve(b + bn)

N = 100
xij, etaj = T.mesh(kind="uniform", N=(N, N))
xc, yc = T.cartesian_mesh(kind="uniform", N=(N, N))
uj = T.evaluate_mesh(uh, kind="uniform", N=(N, N))
uej = lambdify((xi, eta), ue)(xij, etaj)

error = jnp.abs(uj - uej).max()
if "PYTEST" in os.environ:
    assert error < ulp(1000)
    sys.exit(0)

print("Max error =", error)

f, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
c1 = ax1.contourf(xc, yc, uj)
plt.colorbar(c1, ax=ax1)
c2 = ax2.contourf(xc, yc, uej - uj)
plt.colorbar(c2, ax=ax2)
ax1.set_title("Jaxfun")
ax2.set_title("Error")
for ax in (ax1, ax2):
    ax.set_aspect("equal")
plt.show()
