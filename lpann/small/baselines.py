"""
Baseline inverse-optimisation methods (Sections 5 & 6) for comparison.

  * InverseASL          -- Augmented Subgradient Learning (InvOpt); recovers
                           c only, holds b fixed at b0 = 1.4 A x_hat.
  * InverseCuttingPlane -- polyhedral cutting-plane method; recovers c only.
Both are expected to fail to certify x_hat as optimal under 40% slack,
illustrating the structural necessity of joint (c, b) recovery.
"""
import time
import numpy as np
from scipy.optimize import minimize

from .config import C_MIN, C_MAX, OBJ_TOL, FEAS_TOL, SOLVER_TL
from .solver import (solve_mip, _round_integer_vars, _eval_obj,
                     compute_gap, compute_gap_pct, is_optimal)


class InverseASL:
    def __init__(self, A, b0, x_hat, var_types,
                 T_max=600, reg=0.5, verbose=False):
        self.A         = A.astype(np.float32)
        self.b0        = b0.astype(np.float32)
        self.x_hat     = x_hat.astype(np.float32)
        self.var_types = var_types
        self.T_max     = T_max
        self.reg       = reg
        self.verbose   = verbose
        self.N         = A.shape[1]
        self.history   = {'gap': [], 'gap_pct': []}

    def _fwd(self, c, tl=2):
        return solve_mip(c, self.A, self.b0, self.var_types, tl)

    def _fwd_lp(self, c, tl=2):
        return solve_mip(c, self.A, self.b0, ['C'] * self.N, tl)

    def fit(self):
        t0    = time.time()
        rng   = np.random.default_rng(789)
        c     = rng.uniform(C_MIN, C_MAX, self.N).astype(np.float32)
        c_ref = np.full(self.N, (C_MIN + C_MAX) / 2.0, np.float32)
        best_c   = c.copy()
        best_gap = float('inf')
        comp_set = [self.x_hat.copy()]

        for t in range(1, self.T_max + 1):
            x_lp = self._fwd_lp(c, tl=2)
            if x_lp is not None:
                comp_set.append(x_lp)
            if len(comp_set) > 40:
                comp_set = comp_set[-40:]

            grad = self.reg * (c - c_ref)
            for xk in comp_set:
                diff = xk - self.x_hat
                if float(c @ diff) > 0:
                    grad = grad + diff.astype(np.float32)

            loss_asl = self.reg * float(np.dot(c - c_ref, c - c_ref)) / 2.0
            for xk in comp_set:
                loss_asl += max(0.0, float(c @ (xk - self.x_hat)))
            g_sq  = max(float(np.dot(grad, grad)), 1e-8)
            alpha = min(loss_asl / g_sq, 5.0 / np.sqrt(t))
            c     = np.clip(c - alpha * grad, C_MIN, C_MAX).astype(np.float32)

            if t % 20 == 0 or t == self.T_max:
                xo = self._fwd(c, tl=3)
                if xo is not None:
                    xo_r = _round_integer_vars(xo, self.var_types)
                    gap  = compute_gap(c, self.x_hat, xo_r, self.var_types)
                    gp   = compute_gap_pct(c, self.x_hat, xo_r, self.var_types)
                    self.history['gap'].append(gap)
                    self.history['gap_pct'].append(gp)
                    if gap < best_gap:
                        best_gap = gap
                        best_c   = c.copy()
                    if gap <= OBJ_TOL:
                        break

        xo_f  = self._fwd(best_c, tl=SOLVER_TL)
        xo_fr = _round_integer_vars(xo_f, self.var_types) if xo_f is not None else None
        gap_f = compute_gap(best_c, self.x_hat, xo_fr, self.var_types)
        gp_f  = compute_gap_pct(best_c, self.x_hat, xo_fr, self.var_types)
        opt   = is_optimal(self.x_hat, xo_fr, best_c, self.A, self.b0, self.var_types)

        failure_reason = None
        if not opt:
            failure_reason = (
                f"ASL ran {self.T_max} iterations; gap={gap_f:.6f} ({gp_f:.6f}%). "
                "STRUCTURAL LIMIT: only c is adjusted; b stays fixed at b0=1.4*Ax̂. "
                "Joint (c,b) recovery is required to certify x̂ as optimal."
            )

        return {
            'c': best_c, 'b': self.b0.copy(), 'x_opt': xo_fr,
            'gap': gap_f, 'gap_pct': gp_f, 'optimal': opt,
            'obj_xhat': _eval_obj(best_c, self.x_hat, self.var_types),
            'obj_xopt': _eval_obj(best_c, xo_fr, self.var_types) if xo_fr is not None else float('nan'),
            'time': time.time() - t0,
            'recovers_c': True, 'recovers_b': False,
            'failure_reason': failure_reason,
            'history': self.history,
            'note': 'ASL (InvOpt): recovers c only; b fixed at b0; IP/MIP integer-rounded for gap',
        }


class InverseCuttingPlane:
    def __init__(self, A, b0, x_hat, var_types,
                 max_iter=80, verbose=False):
        self.A         = A.astype(np.float32)
        self.b0        = b0.astype(np.float32)
        self.x_hat     = x_hat.astype(np.float32)
        self.var_types = var_types
        self.max_iter  = max_iter
        self.verbose   = verbose
        self.N         = A.shape[1]
        self.history   = {'gap': [], 'gap_pct': []}

    def _solve_inverse_qp(self, cuts):
        N     = self.N
        c_ref = np.full(N, (C_MIN + C_MAX) / 2.0)
        cons  = [{'type': 'ineq',
                  'fun' : lambda c, d=(self.x_hat - xk): float(c @ d),
                  'jac' : lambda c, d=(self.x_hat - xk): d}
                 for xk in cuts]
        res = minimize(
            fun    = lambda c: 0.5 * float(np.dot(c - c_ref, c - c_ref)),
            jac    = lambda c: (c - c_ref),
            x0     = c_ref.copy(),
            method = 'SLSQP',
            bounds = [(C_MIN, C_MAX)] * N,
            constraints = cons,
            options = {'ftol': 1e-10, 'maxiter': 500, 'disp': False})
        if res.success or res.status in (0, 1, 9):
            return np.clip(res.x, C_MIN, C_MAX).astype(np.float32)
        return c_ref.astype(np.float32)

    def fit(self):
        t0      = time.time()
        rng     = np.random.default_rng(321)
        c       = np.full(self.N, (C_MIN + C_MAX) / 2.0, np.float32)
        cuts    = []
        best_c  = c.copy()
        best_gap = float('inf')

        for it in range(self.max_iter):
            xo = solve_mip(c, self.A, self.b0, self.var_types, time_limit=3)
            if xo is None:
                c = rng.uniform(C_MIN, C_MAX, self.N).astype(np.float32)
                continue

            xo_r = _round_integer_vars(xo, self.var_types)
            gap  = compute_gap(c, self.x_hat, xo_r, self.var_types)
            gp   = compute_gap_pct(c, self.x_hat, xo_r, self.var_types)
            self.history['gap'].append(gap)
            self.history['gap_pct'].append(gp)

            if gap < best_gap:
                best_gap = gap
                best_c   = c.copy()

            if gap <= OBJ_TOL:
                break

            if not any(np.allclose(xo_r, xk, atol=1e-3) for xk in cuts):
                cuts.append(xo_r)

            c = self._solve_inverse_qp(cuts)

        xo_f  = solve_mip(best_c, self.A, self.b0, self.var_types, SOLVER_TL)
        xo_fr = _round_integer_vars(xo_f, self.var_types) if xo_f is not None else None
        gap_f = compute_gap(best_c, self.x_hat, xo_fr, self.var_types)
        gp_f  = compute_gap_pct(best_c, self.x_hat, xo_fr, self.var_types)
        opt   = is_optimal(self.x_hat, xo_fr, best_c, self.A, self.b0, self.var_types)

        failure_reason = None
        if not opt:
            failure_reason = (
                f"Cutting-Plane ran {self.max_iter} iterations; gap={gap_f:.6f} ({gp_f:.6f}%). "
                "STRUCTURAL LIMIT: recovers c only; b fixed at b0=1.4*Ax̂."
            )

        return {
            'c': best_c, 'b': self.b0.copy(), 'x_opt': xo_fr,
            'gap': gap_f, 'gap_pct': gp_f, 'optimal': opt,
            'obj_xhat': _eval_obj(best_c, self.x_hat, self.var_types),
            'obj_xopt': _eval_obj(best_c, xo_fr, self.var_types) if xo_fr is not None else float('nan'),
            'time': time.time() - t0,
            'recovers_c': True, 'recovers_b': False,
            'failure_reason': failure_reason,
            'history': self.history,
            'note': 'Cutting-Plane (Pyomo): recovers c only; b fixed; IP/MIP integer-rounded for gap',
        }
