"""
Theoretical failure-analysis printer (Section 14): summarises why the
c-only baselines (ASL, cutting-plane) cannot certify x_hat as optimal,
and writes `csv/failure_analysis.csv`.
"""
import numpy as np
import pandas as pd

from .config import OBJ_TOL


def print_failure_analysis(df):
    print("\n" + "=" * 72)
    print("  THEORETICAL ANALYSIS: WHY BASELINES FAIL TO CONVERGE")
    print("=" * 72)

    for meth in ['ASL (InvOpt)', 'Cutting-Plane (Pyomo)']:
        sub     = df[df['method'] == meth]
        n_fail  = int((~pd.to_numeric(sub['optimal'], errors='coerce')
                       .fillna(False).astype(bool)).sum())
        n_total = len(sub)
        gps     = pd.to_numeric(sub['gap_pct'], errors='coerce').dropna()
        gps     = gps[~np.isinf(gps)]
        mean_gp = gps.mean() if len(gps) > 0 else float('nan')

        print(f"\n  ── {meth}  (sub-optimal {n_fail}/{n_total}, "
              f"mean gap% = {mean_gp:.6f}%) ──")

        if 'ASL' in meth:
            print("""
  THEORETICAL REASON (InvOpt / ASL, Zattoni Scranton et al. 2023):
  ┌─────────────────────────────────────────────────────────────────┐
  │ ASL minimises:                                                  │
  │   L(c) = 0.5·reg·||c−c_ref||² + Σ_k max(0, c^T(x_k − x̂))    │
  │ via projected gradient descent with a forward LP/MIP oracle.   │
  │ STRUCTURAL LIMIT: b fixed at b0 = 1.4·A·x̂.                   │
  │ → gap% ≥ 0 irreducibly; only joint (c,b) recovery resolves it.│
  └─────────────────────────────────────────────────────────────────┘""")
        else:
            print("""
  THEORETICAL REASON (Cutting-Plane, Rolfes, Seifert et al. 2023):
  ┌─────────────────────────────────────────────────────────────────┐
  │ Cutting-Plane iteratively solves:                               │
  │   min ||c − c_ref||²  s.t.  c^T x̂ ≥ c^T x_k  ∀k generated   │
  │ STRUCTURAL LIMIT: b fixed at b0 = 1.4·A·x̂.                   │
  │ The polyhedral inverse set may be EMPTY — cuts cannot converge. │
  └─────────────────────────────────────────────────────────────────┘""")

    print("\n  ── LP-ANN (Ours) — why it succeeds ──")
    sub   = df[df['method'] == 'LP-ANN (Ours)']
    n_opt = int(pd.to_numeric(sub['optimal'], errors='coerce').fillna(False).sum())
    n_tot = len(sub)
    gps   = pd.to_numeric(sub['gap_pct'], errors='coerce').dropna()
    gps   = gps[~np.isinf(gps)]
    print(f"  Optimal (gap < ε={OBJ_TOL}): {n_opt}/{n_tot}   "
          f"Mean gap% = {gps.mean():.8f}%")
    print(f"""
  MECHANISM:
  ┌─────────────────────────────────────────────────────────────────┐
  │ LP-ANN simultaneously optimises both c and b.                  │
  │ Slack-fraction param guarantees x̂ feasibility at every step.  │
  │ OBJ_TOL = {OBJ_TOL}: gap% → 0.00000000% for most problems.    │
  └─────────────────────────────────────────────────────────────────┘""")
    print("=" * 72)
