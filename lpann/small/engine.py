"""
LP-ANN training engine (Section 4) for the small-scale benchmark.

`InverseMIPJAX` implements the three-phase alternating procedure
(objective recovery -> constraint recovery -> joint refinement) with a
JAX/Flax inner loop and a CBC forward oracle.
"""
import time, copy
import numpy as np
import jax
import jax.numpy as jnp
from jax import jit, lax, value_and_grad
import optax

from . import rng
from .config import C_MIN, C_MAX, OBJ_TOL, FEAS_TOL, SOLVER_TL
from ..common.networks import ObjectiveNet, ConstraintNet
from ..common.losses import loss_c_fn, loss_b_fn, feas_loss_fn
from .solver import (solve_mip, _round_integer_vars, _eval_obj,
                     compute_gap, compute_gap_pct, is_optimal)


class InverseMIPJAX:
    def __init__(self, A, b0, x_hat, var_types,
                 lr=3e-3, lr_p3=8e-4, grad_clip=1.0,
                 scan_chunk=50, hidden=64, verbose=False):
        self.verbose    = verbose
        self.var_types  = var_types
        self.scan_chunk = scan_chunk
        self._grad_clip = grad_clip
        self._lr_p3     = lr_p3

        slack0 = b0 - A @ x_hat
        if float(np.maximum(-slack0, 0).max()) > 1e-4:
            raise ValueError("x_hat violates b0.")

        self.A_np     = A.astype(np.float32)
        self.b0_np    = b0.astype(np.float32)
        self.x_hat_np = x_hat.astype(np.float32)
        self.N        = A.shape[1]
        self.M        = A.shape[0]

        self.x_scale = max(float(x_hat.max()), 1e-3)
        self.b_scale = max(float((A @ x_hat).max()), 1e-3)

        x_hat_n  = (x_hat     / self.x_scale).astype(np.float32)
        Axhat_n  = ((A@x_hat) / self.b_scale).astype(np.float32)
        slack0_n = (slack0    / self.b_scale).astype(np.float32)
        A_n      = (A * self.x_scale / self.b_scale).astype(np.float32)

        self.x_hat_n  = jnp.array(x_hat_n)
        self.Axhat_n  = jnp.array(Axhat_n)
        self.slack0_n = jnp.array(slack0_n)
        self.A_n      = jnp.array(A_n)
        self.ctx      = self.x_hat_n

        self.model_c  = ObjectiveNet(self.N, hidden, C_MIN, C_MAX)
        self.model_b  = ConstraintNet(self.M, hidden)
        _k0, k1, k2   = rng.split(3)
        self.params_c = self.model_c.init(k1, self.ctx)
        self.params_b = self.model_b.init(k2, self.ctx)

        self.best_gap      = float('inf')
        self.best_params_c = copy.deepcopy(self.params_c)
        self.best_params_b = copy.deepcopy(self.params_b)

        self.history = {'phase1_loss_c': [], 'phase2_loss_b': [],
                        'phase3_gap': [], 'phase3_gap_pct': [],
                        'phase3_round': []}

        self._init_optimisers(lr, lr_p3)
        self._build_compiled()

    def _make_tx(self, lr_val):
        return optax.chain(
            optax.clip_by_global_norm(self._grad_clip),
            optax.adam(lr_val))

    def _init_optimisers(self, lr, lr_p3):
        self.tx_c   = self._make_tx(lr)
        self.tx_b   = self._make_tx(lr)
        self.tx_c3  = self._make_tx(lr_p3)
        self.tx_b3  = self._make_tx(lr_p3)
        self.opt_c  = self.tx_c.init(self.params_c)
        self.opt_b  = self.tx_b.init(self.params_b)
        self.opt_c3 = self.tx_c3.init(self.params_c)
        self.opt_b3 = self.tx_b3.init(self.params_b)

    def _build_compiled(self):
        mc, mb      = self.model_c, self.model_b
        ctx         = self.ctx
        xhn         = self.x_hat_n
        An          = self.A_n
        Axhn        = self.Axhat_n
        s0n         = self.slack0_n
        N           = self.N
        tx_c        = self.tx_c
        tx_b        = self.tx_b
        tx_c3_local = self.tx_c3
        tx_b3_local = self.tx_b3

        @jit
        def scan_c(carry, x_opt_n):
            p, o = carry
            loss, g = value_and_grad(loss_c_fn)(p, mc, ctx, xhn, x_opt_n, N)
            u, o2 = tx_c.update(g, o, p)
            return (optax.apply_updates(p, u), o2), loss

        @jit
        def scan_b(carry, x_opt_n):
            p, o = carry
            loss, g = value_and_grad(loss_b_fn)(
                p, mb, ctx, An, xhn, Axhn, s0n, x_opt_n)
            u, o2 = tx_b.update(g, o, p)
            return (optax.apply_updates(p, u), o2), loss

        @jit
        def jc(p, o, x_opt_n):
            loss, g = value_and_grad(loss_c_fn)(p, mc, ctx, xhn, x_opt_n, N)
            u, o2 = tx_c3_local.update(g, o, p)
            return optax.apply_updates(p, u), o2, loss

        @jit
        def jb(p, o, x_opt_n):
            loss, g = value_and_grad(loss_b_fn)(
                p, mb, ctx, An, xhn, Axhn, s0n, x_opt_n)
            u, o2 = tx_b3_local.update(g, o, p)
            return optax.apply_updates(p, u), o2, loss

        @jit
        def jbf(p, o):
            loss, g = value_and_grad(feas_loss_fn)(
                p, mb, ctx, An, xhn, Axhn, s0n)
            u, o2 = tx_b3_local.update(g, o, p)
            return optax.apply_updates(p, u), o2, loss

        self._scan_c = scan_c
        self._scan_b = scan_b
        self._jc     = jc
        self._jb     = jb
        self._jbf    = jbf

    def _c_np(self):
        return np.array(self.model_c.apply(self.params_c, self.ctx))

    def _b_raw_np(self):
        s = self.model_b.apply(self.params_b, self.ctx)
        return np.array((self.Axhat_n + s * self.slack0_n) * self.b_scale)

    def _solve(self, c, b, tl=SOLVER_TL):
        return solve_mip(c, self.A_np, b, self.var_types, tl)

    def _to_norm(self, x_raw):
        return jnp.array((x_raw / self.x_scale).astype(np.float32))

    def _prefetch(self, c_np, b_np, n):
        sols = []
        last = np.zeros(self.N, np.float32)
        for i in range(n):
            if i % 20 == 0 and i > 0:
                c_np = self._c_np()
            sol = self._solve(c_np, b_np, tl=3)
            if sol is not None:
                last = (sol / self.x_scale).astype(np.float32)
            sols.append(last.copy())
        return jnp.array(np.stack(sols))

    def _try_update_best(self):
        c  = self._c_np()
        b  = self._b_raw_np()
        xo = self._solve(c, b, tl=3)
        if xo is None:
            return float('nan')
        fv  = float(np.maximum(self.A_np @ self.x_hat_np - b, 0).max())
        gap = compute_gap(c, self.x_hat_np, xo, self.var_types)
        if fv < FEAS_TOL and gap < self.best_gap:
            self.best_gap      = gap
            self.best_params_c = copy.deepcopy(self.params_c)
            self.best_params_b = copy.deepcopy(self.params_b)
        return gap

    def _run_scan(self, phase, xops_n):
        T     = xops_n.shape[0]
        chunk = min(self.scan_chunk, T)
        for i in range(T // chunk):
            xs = xops_n[i * chunk:(i + 1) * chunk]
            if phase == 'c':
                (self.params_c, self.opt_c), losses = lax.scan(
                    self._scan_c, (self.params_c, self.opt_c), xs)
                self.history['phase1_loss_c'].extend([float(losses[-1])] * chunk)
            else:
                (self.params_b, self.opt_b), losses = lax.scan(
                    self._scan_b, (self.params_b, self.opt_b), xs)
                self.history['phase2_loss_b'].extend([float(losses[-1])] * chunk)
        self._try_update_best()

    def train_phase1(self, n_steps=200):
        xops_n = self._prefetch(self._c_np(), self.b0_np, n_steps)
        self._run_scan('c', xops_n)
        self.c_locked = self._c_np()

    def train_phase2(self, n_steps=200):
        if not hasattr(self, 'c_locked'):
            self.c_locked = self._c_np()
        xops_n = self._prefetch(self.c_locked, self.b0_np, n_steps)
        self._run_scan('b', xops_n)
        self.opt_c3 = self.tx_c3.init(self.params_c)
        self.opt_b3 = self.tx_b3.init(self.params_b)

    def train_phase3(self, max_rounds=45, steps_c=12, steps_b=12, patience=8):
        p3_best_gap = float('inf')
        p3_params_c = copy.deepcopy(self.params_c)
        p3_params_b = copy.deepcopy(self.params_b)
        no_improve  = 0
        current_lr  = self._lr_p3

        for rnd in range(max_rounds):
            c_np = self._c_np()
            b_np = self._b_raw_np()
            xo   = self._solve(c_np, b_np)
            gap  = compute_gap(c_np, self.x_hat_np, xo, self.var_types)
            gp   = compute_gap_pct(c_np, self.x_hat_np, xo, self.var_types)

            self.history['phase3_gap'].append(min(gap, 9999))
            self.history['phase3_gap_pct'].append(min(gp, 100))
            self.history['phase3_round'].append(rnd + 1)

            if self.verbose:
                obj_h = _eval_obj(c_np, self.x_hat_np, self.var_types)
                print(f"    P3 round {rnd+1:3d}  obj(x̂)={obj_h:.4f}"
                      f"  gap={gap:.6f}  gap%={gp:.6f}%  best={self.best_gap:.6f}")

            if is_optimal(self.x_hat_np, xo, c_np, self.A_np, b_np, self.var_types):
                self._try_update_best()
                break

            if not np.isinf(gap) and gap < p3_best_gap - 1e-5:
                p3_best_gap = gap
                p3_params_c = copy.deepcopy(self.params_c)
                p3_params_b = copy.deepcopy(self.params_b)
                no_improve  = 0
                self._try_update_best()
            else:
                no_improve += 1

            if no_improve >= patience:
                self.params_c = copy.deepcopy(p3_params_c)
                self.params_b = copy.deepcopy(p3_params_b)
                current_lr   /= 2.0
                if current_lr < 1e-7:
                    break
                self.tx_c3  = self._make_tx(current_lr)
                self.tx_b3  = self._make_tx(current_lr)
                self.opt_c3 = self.tx_c3.init(self.params_c)
                self.opt_b3 = self.tx_b3.init(self.params_b)
                self._build_compiled()
                no_improve = 0

            b_frz = self._b_raw_np()
            for _ in range(steps_c):
                xo2 = self._solve(self._c_np(), b_frz, tl=2)
                if xo2 is not None:
                    self.params_c, self.opt_c3, _ = self._jc(
                        self.params_c, self.opt_c3, self._to_norm(xo2))

            c_frz = self._c_np()
            for _ in range(steps_b):
                xo2 = self._solve(c_frz, self._b_raw_np(), tl=2)
                if xo2 is None:
                    self.params_b, self.opt_b3, _ = self._jbf(
                        self.params_b, self.opt_b3)
                else:
                    self.params_b, self.opt_b3, _ = self._jb(
                        self.params_b, self.opt_b3, self._to_norm(xo2))

    def fit(self, p1=200, p2=200, p3_rounds=45,
            steps_c=12, steps_b=12, patience=8):
        t0 = time.time()
        self.train_phase1(p1)
        self.train_phase2(p2)
        self.train_phase3(p3_rounds, steps_c, steps_b, patience)
        elapsed = time.time() - t0

        self.params_c = copy.deepcopy(self.best_params_c)
        self.params_b = copy.deepcopy(self.best_params_b)

        c_f = self._c_np()
        b_f = self._b_raw_np()
        xo  = self._solve(c_f, b_f)
        gap = compute_gap(c_f, self.x_hat_np, xo, self.var_types)
        gp  = compute_gap_pct(c_f, self.x_hat_np, xo, self.var_types)
        opt = is_optimal(self.x_hat_np, xo, c_f, self.A_np, b_f, self.var_types)

        return {
            'c': c_f, 'b': b_f, 'b0': self.b0_np, 'x_opt': xo,
            'gap': gap, 'gap_pct': gp, 'optimal': opt,
            'obj_xhat': _eval_obj(c_f, self.x_hat_np, self.var_types),
            'obj_xopt': _eval_obj(c_f, xo, self.var_types) if xo is not None else float('nan'),
            'time': elapsed, 'best_gap': self.best_gap,
            'history': self.history,
            'recovers_c': True, 'recovers_b': True,
            'failure_reason': None,
        }
