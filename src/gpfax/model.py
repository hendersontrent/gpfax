from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from jax.scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.stats import norm


class Forecast(NamedTuple):
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    cov: np.ndarray # Joint covariance of future observations


class GPForecaster:
    """Gaussian process whose kernel is the sum of the named terms.

    Inputs are t (n,) in days and Z (n, D) covariates. Kernels see a matrix
    with centred time in column 0 and standardised covariates in columns 1..D.
    """

    def __init__(self, terms, noise=0.3, prior_sd=1.0, epsilon=1e-6):
        self.terms = terms
        self.init = {"kernel": {name: k.init for name, k in terms.items()},
                     "log_noise": jnp.log(noise)}
        self.params = self.init
        self._theta0, self._unravel = ravel_pytree(self.init)
        self._prior_sd = prior_sd
        self._epsilon = epsilon
        self._loss_and_grad = jax.jit(jax.value_and_grad(self._loss))
        self._posterior = jax.jit(self._posterior_fn)

    def _k(self, p, a, b):
        return sum(k.fn(p["kernel"][name], a, b) for name, k in self.terms.items())

    def _factor(self, p, X, y):
        Ky = self._k(p, X, X) + (jnp.exp(2 * p["log_noise"]) + self._epsilon) * jnp.eye(len(X))
        L = jnp.linalg.cholesky(Ky)
        return L, solve_triangular(L, y, lower=True)

    def _loss(self, theta, X, y):
        """Compute the negative log marginal likelihood plus a log-normal prior (MAP)."""
        L, a = self._factor(self._unravel(theta), X, y)
        nll = (0.5 * a @ a + jnp.log(jnp.diag(L)).sum()
               + 0.5 * len(y) * jnp.log(2 * jnp.pi))
        return nll + 0.5 * jnp.sum(((theta - self._theta0) / self._prior_sd) ** 2)

    def _posterior_fn(self, p, X, y, Xs):
        L, a = self._factor(p, X, y)
        A = solve_triangular(L, self._k(p, X, Xs), lower=True)
        return A.T @ a, self._k(p, Xs, Xs) - A.T @ A

    def _inputs(self, t, Z):
        Z = np.asarray(Z, float).reshape(len(t), -1)
        return jnp.column_stack([np.asarray(t) - self.t_mean,
                                 (Z - self.z_mean) / self.z_std])

    def fit(self, t, Z, y, restarts=3, seed=0, warm_start=False):
        t, y = np.asarray(t, float), np.asarray(y, float)
        Z = np.asarray(Z, float).reshape(len(t), -1)
        if not (np.isfinite(t).all() and np.isfinite(Z).all() and np.isfinite(y).all()):
            raise ValueError("Training data contain NaN or inf; drop those rows first.")

        # Scaling uses training statistics only to keep test data unseen

        self.t_mean = t.mean()
        self.z_mean, z_std = Z.mean(0), Z.std(0)
        self.z_std = np.where(z_std > 0, z_std, 1.0)
        self.y_mean, self.y_std = y.mean(), y.std() or 1.0
        self.X = self._inputs(t, Z)
        self.y = jnp.asarray((y - self.y_mean) / self.y_std)

        def objective(theta):
            value, grad = self._loss_and_grad(jnp.asarray(theta), self.X, self.y)
            if not (np.isfinite(value) and np.isfinite(grad).all()):
                return 1e10, np.zeros_like(theta)  # Cholesky failed: reject step
            return float(value), np.asarray(grad)

        start = np.asarray(ravel_pytree(self.params)[0] if warm_start else self._theta0)
        rng = np.random.default_rng(seed)
        starts = [start] + [start + rng.normal(0, 0.5, start.shape)
                            for _ in range(restarts - 1)]
        results = [minimize(objective, s, jac=True, method="L-BFGS-B",
                            options={"maxiter": 200}) for s in starts]
        best = min(results, key=lambda r: r.fun)
        if best.fun >= 1e10:
            raise RuntimeError("Every restart failed; try a larger epsilon.")
        self.params, self.loss = self._unravel(jnp.asarray(best.x)), best.fun
        return self

    def predict(self, t_future, Z_future, level=0.95):
        """Compute prediction intervals for observations, given known covariates."""
        Xs = self._inputs(t_future, Z_future)
        if not np.isfinite(Xs).all():
            raise ValueError("Future inputs contain NaN or inf.")
        mean, cov = self._posterior(self.params, self.X, self.y, Xs)
        cov = cov + jnp.exp(2 * self.params["log_noise"]) * jnp.eye(len(Xs))
        mean = np.asarray(mean) * self.y_std + self.y_mean
        cov = np.asarray(cov) * self.y_std ** 2
        half = norm.ppf(0.5 + level / 2) * np.sqrt(np.diag(cov))
        return Forecast(mean, mean - half, mean + half, cov)

    def components(self, t_future, Z_future):
        """Compute the posterior mean of each term. These plus y_mean add up to the forecast."""
        Xs = self._inputs(t_future, Z_future)
        L, a = self._factor(self.params, self.X, self.y)
        alpha = solve_triangular(L.T, a, lower=False)
        return {name: np.asarray(k.fn(self.params["kernel"][name], Xs, self.X) @ alpha)
                * self.y_std for name, k in self.terms.items()}


def total_interval(fc, weights=None, level=0.95):
    """Calculate the interval for a weighted sum over the horizon using the full covariance."""
    w = np.ones(len(fc.mean)) if weights is None else np.asarray(weights, float)
    mean, sd = w @ fc.mean, np.sqrt(w @ fc.cov @ w)
    z = norm.ppf(0.5 + level / 2)
    return mean, mean - z * sd, mean + z * sd