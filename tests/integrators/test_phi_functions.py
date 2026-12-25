"""The phi functions of ETDRK4, for arguments where their closed form cancels."""

import jax.numpy as jnp
import mpmath
import numpy as np
import pytest

from jaxfun.galerkin import FunctionSpace, Legendre, TestFunction, TrialFunction
from jaxfun.integrators import ETDRK4
from jaxfun.integrators.etdrk4 import _phi1, _phi2, _phi3, _phi_matrices
from jaxfun.utils import ulp


def _exact(z: float, k: int) -> float:
    with mpmath.workdps(60):
        z = mpmath.mpf(z)
        if z == 0:
            return float(1 / mpmath.factorial(k))
        tail = mpmath.exp(z) - sum(z**j / mpmath.factorial(j) for j in range(k))
        return float(tail / z**k)


Z = [0.0, *(s * 10.0**e for s in (-1, 1) for e in range(-9, 1)), -0.9999, -30, -1e4]


@pytest.mark.parametrize(("k", "phi"), enumerate((_phi1, _phi2, _phi3), start=1))
def test_scalar_phi_functions(k: int, phi) -> None:
    z = np.asarray(jnp.asarray(Z, dtype=float))
    want = [_exact(float(x), k) for x in z]
    tol = float(ulp(20.0))
    np.testing.assert_allclose(np.asarray(phi(jnp.asarray(z))), want, rtol=tol)


def test_matrix_phi_functions() -> None:
    """A matrix with a null space, small and large eigenvalues, not symmetric."""
    d = np.array([0.0, -1e-6, -1e-3, -0.7, -25.0, -4e3])
    X = np.eye(6) + 0.3 * np.triu(np.ones((6, 6)), 1)
    half, full = _phi_matrices(X @ np.diag(d) @ np.linalg.inv(X))
    for scale, phis in ((0.5, half), (1.0, full)):
        for k, got in enumerate(phis):
            want = X @ np.diag([_exact(scale * x, k) for x in d]) @ np.linalg.inv(X)
            np.testing.assert_allclose(got, want, atol=1e-12)


def test_a_source_reaches_the_mean_mode_with_neumann_conditions() -> None:
    """u_t = u_xx + u^2 with u_x = 0 at both ends, from a constant: u = 1/(1 - t)."""
    bcs = {"left": {"N": 0}, "right": {"N": 0}}
    V = FunctionSpace(12, Legendre.Legendre, bcs=bcs, name="V")
    (x,), t = V.system.base_scalars(), V.system.base_time()
    v = TestFunction(V, name="v")
    u = TrialFunction(V, name="u", transient=True)
    integrator = ETDRK4(
        v * (u.diff(t) - u.diff(x, 2) - u**2), time=(0.0, 0.5), initial=1 + 0 * x
    )
    uh = integrator.solve(dt=0.01, steps=50, progress=False)
    assert jnp.allclose(V.evaluate(V.mesh(), uh), 2.0, rtol=1e-5)
