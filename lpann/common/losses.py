"""
Differentiable loss functions for the three-phase LP-ANN training procedure.

  * loss_c_fn    -- Phase 1 objective-recovery loss (squared objective gap,
                    normalised by n^2).
  * loss_b_fn    -- Phase 2 constraint-recovery loss (squared slack on the
                    constraints that the competitor solution violates).
  * feas_loss_fn -- auxiliary feasibility loss enforcing that x_hat stays
                    feasible while the RHS is tightened.

These definitions are identical across the small-scale and large-scale
experiments and are therefore shared via `lpann.common`.
"""
from __future__ import annotations
import jax.numpy as jnp


def loss_c_fn(params_c, model_c, ctx, x_hat_n, x_opt_n, N):
    c = model_c.apply(params_c, ctx)
    return (c @ (x_hat_n - x_opt_n)) ** 2 / (N * N)


def loss_b_fn(params_b, model_b, ctx, A_n, x_hat_n, Axhat_n, slack0_n, x_opt_n):
    s    = model_b.apply(params_b, ctx)
    Ax_n = A_n @ x_opt_n
    mask = (Ax_n > Axhat_n).astype(jnp.float32)
    return (s ** 2 * slack0_n ** 2 * mask).sum()


def feas_loss_fn(params_b, model_b, ctx, A_n, x_hat_n, Axhat_n, slack0_n):
    s   = model_b.apply(params_b, ctx)
    b_n = Axhat_n + s * slack0_n
    return jnp.relu(A_n @ x_hat_n - b_n).sum()
