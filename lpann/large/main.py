"""
Entry point for the large-scale (9-problem) benchmark.

Run with:  python -m lpann.large.main
"""
import os, sys, time
import numpy as np
import pandas as pd
import highspy

from .config import OBJ_TOL
from .solver import solve_mip
from .problems import get_all_problems
from .runner import run_all
from .csv_io import save_all_csvs
from .formulations import save_formulations_txt
from .viz import plot_2d_lp, plot_2d_ip, plot_2d_mip
from .convergence import plot_convergence
from .analysis import (plot_main_comparison, plot_optimality_and_gap,
                       plot_heatmap, plot_scalability, plot_problem_sizes)
from .failure import print_failure_analysis


def main():
    for _d in ['results', 'plots', 'csv', 'txt']:
        os.makedirs(_d, exist_ok=True)
    print("\n" + "=" * 72)
    print("  LP-ANN INVERSE OPTIMISATION — v4 LARGE-SCALE BENCHMARK")
    print("  Solver: HiGHS (highspy)  [replaces PuLP/CBC]")
    print("  9 Well-Known Problems: 3 LP | 3 IP | 3 MIP")
    print("  Scales: ~100 vars | ~500 vars | ~1000 vars")
    print("  Baselines: ASL (InvOpt)  |  Cutting-Plane (Pyomo + HiGHS)")
    print("  Solver: LP relaxation throughout; no time limits; exact LP optimum")
    print(f"  OBJ_TOL = {OBJ_TOL}  |  gap% = 100x|Delta|/max(|c^Tx^|,1)  [0%=optimal]")
    print("=" * 72)

    # Verify HiGHS is functional before starting
    try:
        _test = solve_mip(
            np.array([1.0, 1.0]),
            np.array([[1.0, 1.0]]),
            np.array([2.0]),
            ['C', 'C'])
        assert _test is not None, "HiGHS test solve returned None"
        print(f"  HiGHS self-test: OK  (version {highspy.Highs().version()})\n")
    except Exception as e:
        print(f"  ERROR: HiGHS self-test failed: {e}")
        sys.exit(1)

    print("[1] Generating 9 large-scale benchmark problems ...")
    problems = get_all_problems()
    for pt in ['LP', 'IP', 'MIP']:
        ps = [p for p in problems if p['type'] == pt]
        for p in ps:
            n_nz = int((p['A'] != 0).sum())
            dens = 100.0 * n_nz / (p['n_vars'] * p['n_cons'])
            print(f"    {p['id']}: {p['n_vars']:5d} vars x {p['n_cons']:5d} cons  "
                  f"nnz={n_nz:7d}  density={dens:5.1f}%  ref: {p['reference']}")

    print("\n[2] Running experiments (9 x 3 = 27 runs) ...")
    print("    LP-ANN       : p1=300 p2=300 p3=45 sc/sb=50 patience=20")
    print("    ASL (InvOpt) : T=600, Polyak step, LP oracle (HiGHS, no time limit)")
    print("    Cutting-Plane: max_iter=1000, SLSQP inverse QP + HiGHS LP (no time limit)")
    print("    NOTE: Large problems (1000 vars) may take significant wall time.")
    print()
    t0      = time.time()
    # Paper settings (Section 6). Set LPANN_QUICK=1 for a fast smoke run.
    if os.environ.get("LPANN_QUICK") == "1":
        budget = dict(p1=10, p2=10, p3=3, sc=2, sb=2, pat=2, asl_T=30, cp_iter=10)
        print("    [LPANN_QUICK=1] reduced budget — results will NOT match the paper")
    else:
        budget = dict(p1=300, p2=300, p3=45, sc=50, sb=50, pat=20,
                      asl_T=600, cp_iter=1000)
    records = run_all(problems, verbose=True, **budget)
    print(f"\n    Total elapsed: {time.time() - t0:.0f}s")

    print("\n[3] Saving CSV results (8 decimal places) ...")
    df = save_all_csvs(records)

    print("\n[3b] Saving mathematical formulations (TXT + CSV) ...")
    txt_path, csv_form_path = save_formulations_txt(problems, records)

    print("\n[4] Summary table")
    print("-" * 90)
    print(f"  {'Method':<28s}  {'Opt':>4s}  {'MeanGap%':>14s}  "
          f"{'Med Gap%':>14s}  {'Min Gap%':>12s}  {'Time(s)':>8s}")
    print(f"  {'':28s}  {'':4s}  {'(0%=optimal)':>14s}  "
          f"{'(0%=optimal)':>14s}  {'':12s}")
    print("-" * 90)
    for meth in ['LP-ANN (Ours)', 'ASL (InvOpt)', 'Cutting-Plane (Pyomo)']:
        sub = df[df['method'] == meth]
        n_o = int(pd.to_numeric(sub['optimal'], errors='coerce').fillna(False).sum())
        gps = pd.to_numeric(sub['gap_pct'], errors='coerce').dropna()
        gps = gps[~np.isinf(gps)]
        print(f"  {meth:<28s}  {n_o:2d}/9  "
              f"{gps.mean():14.8f}  {gps.median():14.8f}  "
              f"{gps.min():12.8f}  "
              f"{pd.to_numeric(sub['solve_time_s'], errors='coerce').mean():8.1f}")
    print("-" * 90)
    print("  gap% = 100x|c^T x^ - c^T x*| / max(|c^T x^|, 1)   "
          "[0.00000000% = x^ IS optimal; LP relaxation; HiGHS]")

    print("\n[5] 2D feasible region plots (skipped — no 2D problems in large-scale suite)")
    rec_dict = {r['problem_id']: r for r in records
                if r['method'] == 'LP-ANN (Ours)'}
    print("\n    Generating convergence plots for LP-ANN ...")
    for prob in problems:
        pid = prob['id']
        r   = rec_dict.get(pid)
        if r is None or r.get('full_result') is None:
            print(f"    Skipping {pid} (no result)")
            continue
        fr = r['full_result']
        if fr.get('history'):
            plot_convergence(pid, prob['name'], fr['history'])

    print("\n[6] Generating analysis plots ...")
    plot_problem_sizes(problems)
    plot_main_comparison(df)
    plot_optimality_and_gap(df)
    plot_heatmap(df)
    plot_scalability(df)

    print_failure_analysis(df)

    print("\n" + "=" * 72)
    print("  ALL OUTPUTS SAVED")
    print("  csv/results_all.csv              -- 27-row raw results (8 decimals)")
    print("  csv/summary_by_method.csv        -- method-level statistics")
    print("  csv/summary_by_type.csv          -- type x method statistics")
    print("  csv/failure_analysis.csv         -- failure reasons with obj values")
    print("  txt/formulations_all.txt         -- ALL 9 problems: initial + learned")
    print("                                      formulations, x_hat, A, b0, c*, b*,")
    print("                                      gap(abs), gap%, optimal flag")
    print("  txt/formulations_all.csv         -- same data, flat CSV (one row/problem)")
    print("  plots/problem_sizes.*            -- bar chart of 9 problem sizes")
    print("  plots/convergence_LP01-MIP03.*   -- training convergence curves")
    print("  plots/main_comparison.*          -- gap% bar/box/scatter (9 problems)")
    print("  plots/optimality_and_gap.*       -- optimality rates + mean gap%")
    print("  plots/heatmap.*                  -- 9x3 performance heatmap")
    print("  plots/scalability.*              -- time vs problem size (log scale)")
    print("=" * 72 + "\n")
    return df, records, problems


if __name__ == '__main__':
    main()
