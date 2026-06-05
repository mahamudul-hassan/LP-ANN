"""
Entry point for the small-scale (30-problem) benchmark.

Run with:  python -m lpann.small.main
Generates: csv/ results & summaries, plots/ 2D regions, convergence curves,
comparison figures and the performance heatmap.
"""
import os, time
import numpy as np
import pandas as pd

from .config import OBJ_TOL
from .problems import get_all_problems
from .runner import run_all
from .csv_io import save_all_csvs
from .viz import plot_2d_lp, plot_2d_ip, plot_2d_mip
from .convergence import plot_convergence
from .analysis import (plot_main_comparison, plot_optimality_and_gap,
                       plot_heatmap, plot_scalability)
from .failure import print_failure_analysis


def main():
    for _d in ['results', 'plots', 'csv']:
        os.makedirs(_d, exist_ok=True)
    print("\n" + "=" * 72)
    print("  LP-ANN INVERSE OPTIMISATION — v4 COMPLETE BENCHMARK (Plot Update)")
    print("  Baselines: ASL (InvOpt)  |  Cutting-Plane (Pyomo + CBC)")
    print("  IP/MIP gap: computed on ROUNDED integer vars (fair comparison)")
    print(f"  OBJ_TOL = {OBJ_TOL}  |  gap% = 100×|Δ|/max(|c^Tx̂|,1)  [0%=optimal]")
    print("=" * 72)

    print("\n[1] Generating 30 benchmark problems …")
    problems = get_all_problems()
    for pt in ['LP', 'IP', 'MIP']:
        n = sum(1 for p in problems if p['type'] == pt)
        print(f"    {pt}: {n} problems")

    print("\n[2] Running experiments (30 × 3 = 90 runs) …")
    print("    LP-ANN       : p1=300 p2=300 p3=45 sc/sb=50 patience=20")
    print("    ASL (InvOpt) : T=600, Polyak step, LP relax for gradient")
    print("    Cutting-Plane: max_iter=1000, SLSQP inverse QP + CBC forward")
    print()
    t0      = time.time()
    # Paper settings (Section 5.3). Set LPANN_QUICK=1 for a fast smoke run.
    if os.environ.get("LPANN_QUICK") == "1":
        budget = dict(p1=20, p2=20, p3=5, sc=3, sb=3, pat=3, asl_T=40, cp_iter=10)
        print("    [LPANN_QUICK=1] reduced budget — results will NOT match the paper")
    else:
        budget = dict(p1=300, p2=300, p3=45, sc=50, sb=50, pat=20,
                      asl_T=600, cp_iter=1000)
    records = run_all(problems, verbose=True, **budget)
    print(f"\n    Total elapsed: {time.time() - t0:.0f}s")

    print("\n[3] Saving CSV results (8 decimal places) …")
    df = save_all_csvs(records)

    print("\n[4] Summary table")
    print("-" * 80)
    print(f"  {'Method':<28s}  {'Opt':>5s}  {'MeanGap%':>14s}  "
          f"{'Med Gap%':>14s}  {'Min Gap%':>12s}  {'Time(s)':>8s}")
    print(f"  {'':28s}  {'':5s}  {'(0%=optimal)':>14s}  "
          f"{'(0%=optimal)':>14s}  {'':12s}")
    print("-" * 80)
    for meth in ['LP-ANN (Ours)', 'ASL (InvOpt)', 'Cutting-Plane (Pyomo)']:
        sub = df[df['method'] == meth]
        n_o = int(pd.to_numeric(sub['optimal'], errors='coerce').fillna(False).sum())
        gps = pd.to_numeric(sub['gap_pct'], errors='coerce').dropna()
        gps = gps[~np.isinf(gps)]
        print(f"  {meth:<28s}  {n_o:2d}/30  "
              f"{gps.mean():14.8f}  {gps.median():14.8f}  "
              f"{gps.min():12.8f}  "
              f"{pd.to_numeric(sub['solve_time_s'], errors='coerce').mean():8.1f}")
    print("-" * 80)
    print("  gap% = 100×|c^T x̂ − c^T x*| / max(|c^T x̂|, 1)   "
          "[0.00000000% = x̂ IS optimal]")

    print("\n[5] Generating 2D feasible region plots …")
    rec_dict = {r['problem_id']: r for r in records
                if r['method'] == 'LP-ANN (Ours)'}
    for prob in [p for p in problems if p['is_2d_viz']]:
        pid = prob['id']
        r   = rec_dict.get(pid)
        if r is None or r.get('full_result') is None:
            print(f"    Skipping {pid} (no result)")
            continue
        fr = r['full_result']
        if prob['type'] == 'LP':
            plot_2d_lp(prob, fr)
        elif prob['type'] == 'IP':
            plot_2d_ip(prob, fr)
        elif prob['type'] == 'MIP':
            plot_2d_mip(prob, fr)
        if fr.get('history'):
            plot_convergence(pid, prob['name'], fr['history'])

    print("\n[6] Generating analysis plots …")
    plot_main_comparison(df)
    plot_optimality_and_gap(df)
    plot_heatmap(df)
    plot_scalability(df)

    print_failure_analysis(df)

    print("\n" + "=" * 72)
    print("  ALL OUTPUTS SAVED")
    print("  csv/results_all.csv          — 90-row raw results (8 decimals)")
    print("  csv/summary_by_method.csv    — method-level statistics")
    print("  csv/summary_by_type.csv      — type × method statistics")
    print("  csv/failure_analysis.csv     — failure reasons with obj values")
    print("  plots/feasible_lp_LP01.*     — 2D LP region + math formulation box")
    print("  plots/feasible_ip_IP01.*     — 2D IP region + math formulation box")
    print("  plots/feasible_mip_MIP01.*   — MIP: LP relax + strips + math box")
    print("  plots/convergence_*.*        — training convergence curves")
    print("  plots/main_comparison.*      — gap% bar/box/scatter")
    print("  plots/optimality_and_gap.*   — optimality rates + mean gap%")
    print("  plots/heatmap.*              — 30×3 performance heatmap")
    print("  plots/scalability.*          — time vs problem size")
    print("=" * 72 + "\n")
    return df, records, problems


if __name__ == '__main__':
    main()
