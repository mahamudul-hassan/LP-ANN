"""
Experiment runner (Section 8): execute each method on each problem and
collect a flat record list for downstream CSV export and plotting.
"""
import time, traceback
import numpy as np

from .engine import InverseMIPJAX
from .baselines import InverseASL, InverseCuttingPlane


def run_one(prob, method_name, p1=200, p2=200, p3=45, sc=12, sb=12, pat=8,
            asl_T=600, cp_iter=80):
    pid = prob['id']
    A   = prob['A']
    b0  = prob['b0']
    xh  = prob['x_hat']
    vt  = prob['var_types']

    base = dict(problem_id=pid, problem_name=prob['name'],
                problem_type=prob['type'], n_vars=prob['n_vars'],
                n_cons=prob['n_cons'], method=method_name,
                reference=prob['reference'])
    try:
        if method_name == 'LP-ANN (Ours)':
            solver = InverseMIPJAX(A, b0, xh, vt,
                                   lr=3e-3, lr_p3=8e-4, grad_clip=1.0,
                                   scan_chunk=50, hidden=64, verbose=False)
            res = solver.fit(p1=p1, p2=p2, p3_rounds=p3,
                             steps_c=sc, steps_b=sb, patience=pat)
        elif method_name == 'ASL (InvOpt)':
            solver = InverseASL(A, b0, xh, vt, T_max=asl_T, verbose=False)
            res    = solver.fit()
        elif method_name == 'Cutting-Plane (Pyomo)':
            solver = InverseCuttingPlane(A, b0, xh, vt, max_iter=cp_iter, verbose=False)
            res    = solver.fit()
        else:
            raise ValueError(f"Unknown method: {method_name}")

        b_used = res['b']
        fv     = float(np.maximum(A @ xh - b_used, 0).max())

        base.update(dict(
            gap          = res['gap'],
            gap_pct      = res['gap_pct'],
            optimal      = res['optimal'],
            feas_violation = fv,
            solve_time_s = res['time'],
            recovers_c   = res['recovers_c'],
            recovers_b   = res['recovers_b'],
            obj_xhat     = res.get('obj_xhat', float('nan')),
            obj_xopt     = res.get('obj_xopt', float('nan')),
            note         = res.get('note', ''),
            failure_reason = res.get('failure_reason', ''),
            status       = 'success',
            full_result  = res))
    except Exception as e:
        print(f"    ERROR {pid} {method_name}: {e}")
        traceback.print_exc()
        base.update(dict(
            gap=float('nan'), gap_pct=float('nan'),
            optimal=False, feas_violation=float('nan'),
            solve_time_s=float('nan'), recovers_c=False, recovers_b=False,
            obj_xhat=float('nan'), obj_xopt=float('nan'),
            note=str(e), failure_reason=str(e),
            status='error', full_result=None))
    return base


def run_all(problems, verbose=True, **kwargs):
    methods = ['LP-ANN (Ours)', 'ASL (InvOpt)', 'Cutting-Plane (Pyomo)']
    records = []
    total   = len(problems) * len(methods)
    done    = 0

    HDR = (f"  {'#':>5s}  {'ID':<6s}  {'Method':<26s}  {'✓':>2s}  "
           f"{'Obj(x̂)':>12s}  {'Obj(x*)':>12s}  {'gap%':>12s}  {'gap(abs)':>12s}  {'t(s)':>5s}")
    SEP = "  " + "─" * 104
    if verbose:
        print(SEP)
        print(HDR)
        print(SEP)

    for prob in problems:
        for meth in methods:
            done += 1
            t0  = time.time()
            rec = run_one(prob, meth, **kwargs)
            el  = time.time() - t0

            if verbose:
                opt_s  = '✓' if rec['optimal'] else '✗'
                obj_h  = rec['obj_xhat']
                obj_o  = rec['obj_xopt']
                gap_a  = rec['gap']
                gp     = rec['gap_pct']
                oh_s   = f"{obj_h:12.4f}" if not np.isnan(obj_h)  else f"{'N/A':>12s}"
                oo_s   = f"{obj_o:12.4f}" if not np.isnan(obj_o)  else f"{'N/A':>12s}"
                ga_s   = f"{gap_a:12.6f}" if not np.isnan(gap_a)  else f"{'N/A':>12s}"
                gp_s   = f"{gp:11.6f}%" if not np.isnan(gp) and not np.isinf(gp) else f"{'N/A':>12s}"
                print(f"  [{done:3d}/{total}]  {prob['id']:<6s}  {meth:<26s}  "
                      f"{opt_s:>2s}  {oh_s}  {oo_s}  {gp_s}  {ga_s}  {el:5.0f}s")

            records.append(rec)

    if verbose:
        print(SEP)
        print(f"  gap% = 100×|c^T x̂ − c^T x*| / max(|c^T x̂|,1)   "
              f"[0% = x̂ IS optimal;  higher = worse]")
        print(SEP)

    return records
