from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class Kernel:
    init: Any # pytree of initial log-parameters
    fn: Callable # fn(params, A, B) -> matrix of shape (len(A), len(B))

    def __add__(self, other):
        return Kernel((self.init, other.init),
                      lambda p, a, b: self.fn(p[0], a, b) + other.fn(p[1], a, b))

    def __mul__(self, other):
        return Kernel((self.init, other.init),
                      lambda p, a, b: self.fn(p[0], a, b) * other.fn(p[1], a, b))


def scale(amp=1.0):
    """Constant kernel, amp**2. Use exactly one per product term."""
    return Kernel(jnp.log(amp),
                  lambda p, a, b: jnp.exp(2 * p) * jnp.ones((len(a), len(b))))


def linear(col):
    return Kernel((), lambda p, a, b: jnp.outer(a[:, col], b[:, col]))


def rbf(cols, ls=1.0):
    """Squared exponential with one length scale per column (ARD)."""
    cols = np.atleast_1d(cols)

    def fn(p, a, b):
        a, b = a[:, cols] / jnp.exp(p), b[:, cols] / jnp.exp(p)
        return jnp.exp(-0.5 * ((a[:, None] - b[None, :]) ** 2).sum(-1))

    return Kernel(jnp.full(len(cols), jnp.log(ls)), fn)


def periodic(col, period, ls=1.0):
    """Periodic kernel with fixed period."""
    def fn(p, a, b):
        d = a[:, col][:, None] - b[:, col][None, :]
        return jnp.exp(-2 * jnp.sin(jnp.pi * d / period) ** 2 / jnp.exp(2 * p))

    return Kernel(jnp.log(ls), fn)