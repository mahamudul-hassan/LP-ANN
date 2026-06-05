"""
CSV export (Section 13): writes the 90-row raw results plus method-level and
type-level summary tables (8 decimal places) to the `csv/` directory.
"""
import os
import numpy as np
import pandas as pd


def save_all_csvs(records, savedir='csv'):
    cols = ['problem_id', 'problem_name', 'problem_type', 'n_vars', 'n_cons',
            'method', 'recovers_c', 'recovers_b',
            'obj_xhat', 'obj_xopt',
            'gap', 'gap_pct',
            'optimal', 'feas_violation', 'solve_time_s',
            'reference', 'note', 'failure_reason', 'status']
    rows = [{c: r.get(c, '') for c in cols} for r in records]
    df   = pd.DataFrame(rows, columns=cols)

    float_cols = ['obj_xhat', 'obj_xopt', 'gap', 'gap_pct',
                  'feas_violation', 'solve_time_s']
    for fc in float_cols:
        df[fc] = df[fc].apply(
            lambda x: f'{x:.8f}'
            if isinstance(x, (float, np.floating)) and np.isfinite(x)
            else x)

    df.to_csv(f'{savedir}/results_all.csv', index=False)
    print(f"  Saved: {savedir}/results_all.csv ({len(df)} rows)")

    df2 = pd.read_csv(f'{savedir}/results_all.csv')

    summ = []
    for meth in df2['method'].unique():
        sub    = df2[df2['method'] == meth]
        sub_gp = pd.to_numeric(sub['gap_pct'], errors='coerce').dropna()
        sub_gp = sub_gp[~np.isinf(sub_gp)]
        summ.append({
            'method'         : meth,
            'n_problems'     : len(sub),
            'n_optimal'      : int(pd.to_numeric(sub['optimal'], errors='coerce').fillna(0).sum()),
            'optimality_pct' : round(100 * pd.to_numeric(sub['optimal'], errors='coerce').fillna(0).mean(), 4),
            'gap_pct_mean'   : f'{sub_gp.mean():.8f}'   if len(sub_gp) > 0 else 'nan',
            'gap_pct_median' : f'{sub_gp.median():.8f}' if len(sub_gp) > 0 else 'nan',
            'gap_pct_min'    : f'{sub_gp.min():.8f}'    if len(sub_gp) > 0 else 'nan',
            'gap_pct_max'    : f'{sub_gp.max():.8f}'    if len(sub_gp) > 0 else 'nan',
            'time_mean_s'    : round(pd.to_numeric(sub['solve_time_s'], errors='coerce').mean(), 4),
            'recovers_b'     : str(sub['recovers_b'].any()),
            'gap%_note'      : '100×|c^Tx̂−c^Tx*|/max(|c^Tx̂|,1)  [0%=optimal]',
        })
    pd.DataFrame(summ).to_csv(f'{savedir}/summary_by_method.csv', index=False)
    print(f"  Saved: {savedir}/summary_by_method.csv")

    type_summ = []
    for pt in ['LP', 'IP', 'MIP']:
        for meth in df2['method'].unique():
            sub = df2[(df2['problem_type'] == pt) & (df2['method'] == meth)]
            if not len(sub):
                continue
            gps = pd.to_numeric(sub['gap_pct'], errors='coerce').dropna()
            gps = gps[~np.isinf(gps)]
            type_summ.append({
                'problem_type'  : pt, 'method': meth,
                'n_problems'    : len(sub),
                'n_optimal'     : int(pd.to_numeric(sub['optimal'], errors='coerce').fillna(0).sum()),
                'optimality_pct': round(100 * pd.to_numeric(sub['optimal'], errors='coerce').fillna(0).mean(), 4),
                'gap_pct_mean'  : f'{gps.mean():.8f}'   if len(gps) > 0 else 'nan',
                'gap_pct_median': f'{gps.median():.8f}' if len(gps) > 0 else 'nan',
                'time_mean_s'   : round(pd.to_numeric(sub['solve_time_s'], errors='coerce').mean(), 4),
            })
    pd.DataFrame(type_summ).to_csv(f'{savedir}/summary_by_type.csv', index=False)
    print(f"  Saved: {savedir}/summary_by_type.csv")

    fa_rows = []
    for r in records:
        fr = r.get('failure_reason', '')
        if fr and not r.get('optimal', False):
            fa_rows.append({
                'problem_id'    : r['problem_id'],
                'problem_type'  : r['problem_type'],
                'method'        : r['method'],
                'obj_xhat'      : f"{r.get('obj_xhat', float('nan')):.4f}",
                'obj_xopt'      : f"{r.get('obj_xopt', float('nan')):.4f}",
                'gap_abs'       : f"{r['gap']:.8f}" if np.isfinite(r.get('gap', float('nan'))) else 'inf',
                'gap_pct'       : f"{r['gap_pct']:.8f}%" if np.isfinite(r.get('gap_pct', float('nan'))) else 'inf',
                'failure_reason': fr,
            })
    pd.DataFrame(fa_rows).to_csv(f'{savedir}/failure_analysis.csv', index=False)
    print(f"  Saved: {savedir}/failure_analysis.csv")

    return df2
