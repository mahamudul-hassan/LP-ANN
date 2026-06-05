"""
Baseline inverse-optimisation methods (Sections 5 & 6) for the large-scale
benchmark: ASL and the polyhedral cutting-plane method, both recovering c only
with b fixed at b0 (LP relaxation forward solves via HiGHS).
"""
import time
import numpy as np
from scipy.optimize import minimize

from .config import C_MIN, C_MAX, OBJ_TOL, FEAS_TOL
from .solver import (solve_mip, _eval_obj, compute_gap, compute_gap_pct,
                     is_optimal)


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

    def _fwd(self, c):
        """LP relaxation forward solve via HiGHS — no time limit."""
        return solve_mip(c, self.A, self.b0, self.var_types)

    def _fwd_lp(self, c):
        """LP relaxation (same as _fwd since all vars are Continuous)."""
        return solve_mip(c, self.A, self.b0, ['C'] * self.N)

    def fit(self):
        t0    = time.time()
        rng   = np.random.default_rng(789)
        c     = rng.uniform(C_MIN, C_MAX, self.N).astype(np.float32)
        c_ref = np.full(self.N, (C_MIN + C_MAX) / 2.0, np.float32)
        best_c   = c.copy()
        best_gap = float('inf')
        comp_set = [self.x_hat.copy()]

        for t in range(1, self.T_max + 1):
            x_lp = self._fwd_lp(c)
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
                xo = self._fwd(c)
                if xo is not None:
                    gap  = compute_gap(c, self.x_hat, xo, self.var_types)
                    gp   = compute_gap_pct(c, self.x_hat, xo, self.var_types)
                    self.history['gap'].append(gap)
                    self.history['gap_pct'].append(gp)
                    if gap < best_gap:
                        best_gap = gap
                        best_c   = c.copy()
                    if gap <= OBJ_TOL:
                        break

        xo_f  = self._fwd(best_c)
        gap_f = compute_gap(best_c, self.x_hat, xo_f, self.var_types)
        gp_f  = compute_gap_pct(best_c, self.x_hat, xo_f, self.var_types)
        opt   = is_optimal(self.x_hat, xo_f, best_c, self.A, self.b0, self.var_types)

        failure_reason = None
        if not opt:
            failure_reason = (
                f"ASL ran {self.T_max} iterations; gap={gap_f:.6f} ({gp_f:.6f}%). "
                "STRUCTURAL LIMIT: only c is adjusted; b stays fixed at b0=1.4*Ax^. "
                "Joint (c,b) recovery is required to certify x^ as optimal."
            )

        return {
            'c': best_c, 'b': self.b0.copy(), 'x_opt': xo_f,
            'gap': gap_f, 'gap_pct': gp_f, 'optimal': opt,
            'obj_xhat': _eval_obj(best_c, self.x_hat, self.var_types),
            'obj_xopt': _eval_obj(best_c, xo_f, self.var_types) if xo_f is not None else float('nan'),
            'time': time.time() - t0,
            'recovers_c': True, 'recovers_b': False,
            'failure_reason': failure_reason,
            'history': self.history,
            'note': ('ASL (InvOpt): recovers c only; b fixed at b0; '
                     'LP relaxation used for all solves (HiGHS)'),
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
            # LP relaxation forward solve via HiGHS — no time limit
            xo = solve_mip(c, self.A, self.b0, self.var_types)
            if xo is None:
                c = rng.uniform(C_MIN, C_MAX, self.N).astype(np.float32)
                continue

            gap  = compute_gap(c, self.x_hat, xo, self.var_types)
            gp   = compute_gap_pct(c, self.x_hat, xo, self.var_types)
            self.history['gap'].append(gap)
            self.history['gap_pct'].append(gp)

            if gap < best_gap:
                best_gap = gap
                best_c   = c.copy()
            if gap <= OBJ_TOL:
                break

            if not any(np.allclose(xo, xk, atol=1e-3) for xk in cuts):
                cuts.append(xo)
            c = self._solve_inverse_qp(cuts)

        xo_f  = solve_mip(best_c, self.A, self.b0, self.var_types)
        gap_f = compute_gap(best_c, self.x_hat, xo_f, self.var_types)
        gp_f  = compute_gap_pct(best_c, self.x_hat, xo_f, self.var_types)
        opt   = is_optimal(self.x_hat, xo_f, best_c, self.A, self.b0, self.var_types)

        failure_reason = None
        if not opt:
            failure_reason = (
                f"Cutting-Plane ran {self.max_iter} iterations; gap={gap_f:.6f} ({gp_f:.6f}%). "
                "STRUCTURAL LIMIT: recovers c only; b fixed at b0=1.4*Ax^. "
                "The polyhedral inverse set may be empty under 40% slack."
            )

        return {
            'c': best_c, 'b': self.b0.copy(), 'x_opt': xo_f,
            'gap': gap_f, 'gap_pct': gp_f, 'optimal': opt,
            'obj_xhat': _eval_obj(best_c, self.x_hat, self.var_types),
            'obj_xopt': _eval_obj(best_c, xo_f, self.var_types) if xo_f is not None else float('nan'),
            'time': time.time() - t0,
            'recovers_c': True, 'recovers_b': False,
            'failure_reason': failure_reason,
            'history': self.history,
            'note': ('Cutting-Plane: recovers c only; b fixed; '
                     'LP relaxation used for all solves (HiGHS)'),
        }
