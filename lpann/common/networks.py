"""
Neural network architectures for LP-ANN.

Two compact feed-forward (Flax) networks:
  * ObjectiveNet  f_theta(x_hat) -> recovered objective coefficients c*,
                  bounded to [C_MIN, C_MAX] via a scaled sigmoid output.
  * ConstraintNet g_phi(x_hat)   -> per-constraint slack fractions s in (0, 1),
                  used to build feasibility-preserving RHS  b* = A x_hat + s (.) slack0.

This module is identical for the small-scale and large-scale experiments,
so it lives in `lpann.common`.  The objective output bounds are read from the
caller-supplied `c_min` / `c_max` so the same architecture serves both suites.
"""
from __future__ import annotations
import flax.linen as nn


class ObjectiveNet(nn.Module):
    n_vars: int
    hidden: int = 64
    c_min: float = 1.0
    c_max: float = 200.0

    @nn.compact
    def __call__(self, ctx):
        x = nn.relu(nn.Dense(self.hidden)(ctx))
        x = nn.relu(nn.Dense(self.hidden)(x))
        return self.c_min + (self.c_max - self.c_min) * nn.sigmoid(nn.Dense(self.n_vars)(x))


class ConstraintNet(nn.Module):
    n_con: int
    hidden: int = 64

    @nn.compact
    def __call__(self, ctx):
        x = nn.relu(nn.Dense(self.hidden)(ctx))
        x = nn.relu(nn.Dense(self.hidden)(x))
        return nn.sigmoid(nn.Dense(self.n_con)(x))
