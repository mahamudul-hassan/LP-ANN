"""
Forward optimisation oracle (Section 1) for the small-scale benchmark.

Solves  max c^T x  s.t.  A x <= b,  x >= 0,  x_j integer for j in I,
using PuLP with the CBC backend.  Also provides the gap / optimality
metric helpers used everywhere else.
"""
import numpy as np
import pulp
from pulp import (LpProblem, LpMaximize, LpMinimize, LpVariable,
                  lpDot, LpStatus, PULP_CBC_CMD)

from .config import C_MIN, C_MAX, OBJ_TOL, FEAS_TOL, SOLVER_TL


def solve_mip(c, A, b, var_types, time_limit=SOLVER_TL):
    prob = LpProblem("fwd", LpMaximize)
    xs   = [LpVariable(f"x{i}", lowBound=0,
                       cat="Integer" if var_types[i] == 'I' else "Continuous")
            for i in range(len(c))]
    prob += lpDot(c.tolist(), xs)
    for row, rhs in zip(A, b):
        prob += lpDot(row.tolist(), xs) <= float(rhs)
    prob.solve(PULP_CBC_CMD(msg=0, timeLimit=time_limit))
    if LpStatus[prob.status] == "Optimal":
        return np.array([float(v.varValue or 0.0) for v in xs], dtype=np.float32)
    return None


def _round_integer_vars(x, var_types):
    x_use = x.copy()
    for i, vt in enumerate(var_types):
        if vt == 'I':
            x_use[i] = round(x_use[i])
    return x_use


def _eval_obj(c, x, var_types):
    return float(c @ _round_integer_vars(x, var_types))


def compute_gap(c, x_hat, x_opt, var_types):
    if x_opt is None:
        return float('inf')
    return abs(_eval_obj(c, x_hat, var_types) - _eval_obj(c, x_opt, var_types))


def compute_gap_pct(c, x_hat, x_opt, var_types):
    gap   = compute_gap(c, x_hat, x_opt, var_types)
    obj_h = abs(_eval_obj(c, x_hat, var_types))
    return 100.0 * gap / max(obj_h, 1.0)


def is_optimal(x_hat, x_opt, c, A, b, var_types,
               obj_tol=OBJ_TOL, feas_tol=FEAS_TOL):
    if x_opt is None:
        return False
    fv  = float(np.maximum(A @ x_hat - b, 0).max())
    gap = compute_gap(c, x_hat, x_opt, var_types)
    return fv <= feas_tol and gap <= obj_tol
