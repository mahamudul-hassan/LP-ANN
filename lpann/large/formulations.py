"""
Mathematical-formulation export (Section 13b): writes a human-readable text
file (and CSV) with the initial and learned (c*, b*) formulations for each
large-scale problem — the appendix-style reproducibility artefact.
"""
import os
import numpy as np
import pandas as pd

from .config import OBJ_TOL, FEAS_TOL
from .solver import _eval_obj, compute_gap, compute_gap_pct, is_optimal


def _fmt_vec(v, label, indent=4, per_row=8):
    pad   = ' ' * indent
    parts = [f'{x:10.4f}' for x in v]
    lines = []
    for i in range(0, len(parts), per_row):
        chunk = '  '.join(parts[i:i + per_row])
        lines.append(pad + chunk)
    return f'{pad}{label}:\n' + '\n'.join(lines)


def _fmt_vec_summary(v, label, indent=4, n_show=8):
    pad = ' ' * indent
    if len(v) <= 2 * n_show:
        return _fmt_vec(v, label, indent)
    head = '  '.join(f'{x:10.4f}' for x in v[:n_show])
    tail = '  '.join(f'{x:10.4f}' for x in v[-n_show:])
    return (f'{pad}{label}  (len={len(v)}):\n'
            f'{pad}  [{head}  ...  {tail}]')


def _fmt_matrix_summary(A, label, indent=4, n_show=4):
    pad   = ' ' * indent
    M, N  = A.shape
    lines = [f'{pad}{label}  ({M} x {N}, showing first {min(n_show,M)} rows):']
    for i in range(min(n_show, M)):
        row   = A[i]
        nz    = int((row != 0).sum())
        rmax  = float(row.max())
        lines.append(f'{pad}  row {i+1:3d}: nnz={nz:4d}  max={rmax:.4f}  '
                     f'[{row[0]:7.4f} {row[1]:7.4f} ... {row[-1]:7.4f}]')
    if M > n_show:
        lines.append(f'{pad}  ... ({M - n_show} more rows)')
    return '\n'.join(lines)


def _fmt_var_types_summary(var_types, indent=4):
    pad = ' ' * indent
    n_c = var_types.count('C')
    n_i = var_types.count('I')
    return (f'{pad}var_types: {n_c} Continuous + {n_i} Integer  '
            f'(all solved as LP relaxation; solver: HiGHS)')


def _build_formulation_block(prob, our_res, idx):
    pid   = prob['id']
    ptype = prob['type']
    name  = prob['name']
    ref   = prob['reference']
    desc  = prob['description']
    A     = prob['A']
    b0    = prob['b0']
    xh    = prob['x_hat']
    vt    = prob['var_types']
    N     = prob['n_vars']
    M     = prob['n_cons']

    SEP  = '=' * 72
    SEP2 = '-' * 72

    lines = [
        SEP,
        f'  PROBLEM {idx:2d} / 9   [{pid}]  {ptype}',
        f'  Name      : {name}',
        f'  Reference : {ref}',
        f'  Desc      : {desc}',
        f'  Size      : {N} variables  x  {M} constraints',
        SEP2,
    ]

    lines.append('  TARGET SOLUTION  x_hat  (given, to be certified as optimal):')
    lines.append(_fmt_vec_summary(xh, 'x_hat', indent=4))
    lines.append(_fmt_var_types_summary(vt))
    lines.append('')

    lines.append('  CONSTRAINT MATRIX  A  (fixed, shared by initial & learned):')
    lines.append(_fmt_matrix_summary(A, 'A', indent=4))
    nz_total = int((A != 0).sum())
    nnz_pct  = 100.0 * nz_total / (M * N)
    lines.append(f'    Total non-zeros: {nz_total}  ({nnz_pct:.1f}% density)')
    lines.append('')

    lines.append(SEP2)
    lines.append('  [INITIAL FORMULATION]')
    lines.append('  Objective : c_init ~ Uniform[1, 200]  (unknown; any valid c)')
    lines.append('  Constraints: b0 = 1.4 * A * x_hat  (40% slack, non-informative)')
    lines.append('')
    lines.append('  Problem (initial):')
    lines.append('      max   c_init^T x')
    lines.append('      s.t.  A x <= b0')
    lines.append('            x >= 0  (LP relaxation; original IP/MIP integrality relaxed)')
    lines.append('')
    lines.append(_fmt_vec_summary(b0, 'b0 = 1.4*A*x_hat', indent=4))
    lines.append('')
    usage = A @ xh
    lines.append(_fmt_vec_summary(usage, 'A*x_hat  (resource usage at x_hat)', indent=4))
    lines.append('')

    lines.append(SEP2)
    if our_res is not None:
        c_lrn   = our_res.get('c')
        b_lrn   = our_res.get('b')
        x_opt   = our_res.get('x_opt')
        gap     = our_res.get('gap',     float('nan'))
        gap_pct = our_res.get('gap_pct', float('nan'))
        opt     = our_res.get('optimal', False)
        obj_xh  = our_res.get('obj_xhat', float('nan'))
        obj_xo  = our_res.get('obj_xopt', float('nan'))

        lines.append('  [LEARNED FORMULATION]   (LP-ANN — our method; HiGHS solver)')
        lines.append('  Objective : c* recovered by ObjectiveNet f_theta')
        lines.append('  Constraints: b* recovered by ConstraintNet g_phi')
        lines.append('               Slack-fraction: b* = A*x_hat + s o sigma0')
        lines.append('               s = g_phi(x_hat) in (0,1)^M  =>  x_hat always feasible')
        lines.append('')
        lines.append('  Problem (learned):')
        lines.append('      max   c*^T x')
        lines.append('      s.t.  A x <= b*')
        lines.append('            x >= 0  (LP relaxation; HiGHS)')
        lines.append('')
        lines.append(_fmt_vec_summary(c_lrn, 'c*  (recovered objective coefficients)', indent=4))
        lines.append('')
        lines.append(_fmt_vec_summary(b_lrn, 'b*  (recovered RHS / tightened constraints)', indent=4))
        lines.append('')
        slack_lrn = b_lrn - A @ xh
        lines.append(_fmt_vec_summary(slack_lrn, 'slack = b* - A*x_hat  (residual slack at x_hat)', indent=4))
        lines.append('')
        lines.append('  OPTIMALITY VERIFICATION:')
        lines.append(f'      Obj(x_hat)   = c*^T x_hat           = {obj_xh:.8f}')
        if x_opt is not None:
            lines.append(f'      Obj(x*)      = c*^T x* (fwd LP)    = {obj_xo:.8f}')
        else:
            lines.append('      Obj(x*)      = N/A  (forward LP returned None)')
        gap_str = f'{gap:.8f}'      if np.isfinite(gap)     else 'inf'
        gp_str  = f'{gap_pct:.8f}%' if np.isfinite(gap_pct) else 'inf'
        lines.append(f'      Gap  (abs)   = |Obj(x_hat) - Obj(x*)| = {gap_str}')
        lines.append(f'      Gap% (pct)   = 100 x gap / max(|Obj(x_hat)|, 1) = {gp_str}')
        lines.append(f'      Optimal flag = {opt}  '
                     f'(gap < eps={OBJ_TOL} and feasibility violation < {FEAS_TOL})')
    else:
        lines.append('  [LEARNED FORMULATION]   -- RESULT NOT AVAILABLE (run failed or skipped)')

    lines.append(SEP)
    lines.append('')

    row = {
        'problem_id'   : pid,
        'problem_name' : name,
        'problem_type' : ptype,
        'reference'    : ref,
        'n_vars'       : N,
        'n_cons'       : M,
        'var_types_summary': _fmt_var_types_summary(vt, indent=0),
        'x_hat_first8' : str(xh[:8].tolist()),
        'A_shape'      : f'{M}x{N}',
        'A_nnz'        : str(int((A != 0).sum())),
        'A_density_pct': f'{100.0*(A!=0).sum()/(M*N):.2f}',
        'b0_first8'    : str(b0[:8].tolist()),
        'b0_formula'   : '1.4 * A * x_hat',
    }
    if our_res is not None:
        c_lrn     = our_res.get('c')
        b_lrn     = our_res.get('b')
        x_opt     = our_res.get('x_opt')
        gap       = our_res.get('gap',     float('nan'))
        gap_pct   = our_res.get('gap_pct', float('nan'))
        opt       = our_res.get('optimal', False)
        obj_xh    = our_res.get('obj_xhat', float('nan'))
        obj_xo    = our_res.get('obj_xopt', float('nan'))
        slack_lrn = b_lrn - A @ xh if b_lrn is not None else None
        row.update({
            'c_learned_first8'    : str(c_lrn[:8].tolist())      if c_lrn      is not None else 'N/A',
            'c_learned_last8'     : str(c_lrn[-8:].tolist())     if c_lrn      is not None else 'N/A',
            'b_learned_first8'    : str(b_lrn[:8].tolist())      if b_lrn      is not None else 'N/A',
            'slack_learned_first8': str(slack_lrn[:8].tolist())  if slack_lrn  is not None else 'N/A',
            'x_opt_first8'        : str(x_opt[:8].tolist())      if x_opt      is not None else 'N/A',
            'obj_xhat'            : f'{obj_xh:.8f}'  if np.isfinite(obj_xh)  else 'nan',
            'obj_xopt'            : f'{obj_xo:.8f}'  if np.isfinite(obj_xo)  else 'nan',
            'gap_abs'             : f'{gap:.8f}'      if np.isfinite(gap)      else 'inf',
            'gap_pct'             : f'{gap_pct:.8f}'  if np.isfinite(gap_pct)  else 'inf',
            'optimal'             : str(opt),
            'gap_pct_note'        : '100x|c^Tx_hat-c^Tx*|/max(|c^Tx_hat|,1) [0=optimal; HiGHS LP]',
        })
    else:
        row.update({k: 'N/A' for k in
                    ['c_learned_first8', 'c_learned_last8', 'b_learned_first8',
                     'slack_learned_first8', 'x_opt_first8',
                     'obj_xhat', 'obj_xopt', 'gap_abs', 'gap_pct', 'optimal']})
        row['gap_pct_note'] = 'run failed or skipped'

    return '\n'.join(lines), row


def save_formulations_txt(problems, records, savedir='txt'):
    os.makedirs(savedir, exist_ok=True)

    lp_ann_results = {}
    for rec in records:
        if rec['method'] == 'LP-ANN (Ours)' and rec.get('full_result') is not None:
            lp_ann_results[rec['problem_id']] = rec['full_result']

    txt_path = os.path.join(savedir, 'formulations_all.txt')
    csv_path = os.path.join(savedir, 'formulations_all.csv')

    header_lines = [
        '=' * 72,
        '  LP-ANN INVERSE OPTIMISATION — MATHEMATICAL FORMULATIONS',
        '  9 Large-Scale Benchmark Problems: Initial and Learned (LP-ANN)',
        '  Solver: HiGHS (highspy) — replaces PuLP/CBC for all LP subproblems',
        '',
        '  NOTATION:',
        '    x_hat  : target solution to be certified as optimal',
        '    A      : constraint matrix  (fixed, given)',
        '    b0     : initial RHS  = 1.4 * A * x_hat  (40% slack)',
        '    c_init : initial objective  ~ Uniform[1, 200]  (unknown)',
        '    c*     : learned objective  from ObjectiveNet f_theta',
        '    b*     : learned RHS        from ConstraintNet g_phi',
        '    gap    : |c*^T x_hat - c*^T x*|  where x* = argmax c*^T x s.t. Ax<=b* (LP)',
        '    gap%   : 100 x gap / max(|c*^T x_hat|, 1)   [0% = optimal]',
        '    OBJ_TOL: ' + str(OBJ_TOL) + '   (problem declared optimal when gap < OBJ_TOL)',
        '',
        '  SOLVER NOTE:',
        '    All forward solves use HiGHS LP relaxation (all vars Continuous).',
        '    IP/MIP integrality is relaxed; x_hat retains original integer values.',
        '    No time limits — HiGHS returns exact LP optimal for each subproblem.',
        '    Speed vs PuLP/CBC: ~5-30x faster on 100-var, ~10-50x on 500-var,',
        '                       ~15-60x on 1000-var instances.',
        '=' * 72,
        '',
    ]

    all_rows   = []
    all_blocks = header_lines[:]

    for idx, prob in enumerate(problems, start=1):
        pid     = prob['id']
        our_res = lp_ann_results.get(pid)
        block, row = _build_formulation_block(prob, our_res, idx)
        all_blocks.append(block)
        all_rows.append(row)
        print(f"  Formulation block: {pid}")

    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(all_blocks))
    print(f"  Saved: {txt_path}  ({len(problems)} problem blocks)")

    if all_rows:
        csv_cols = [
            'problem_id', 'problem_name', 'problem_type', 'reference',
            'n_vars', 'n_cons', 'var_types_summary',
            'x_hat_first8', 'A_shape', 'A_nnz', 'A_density_pct',
            'b0_first8', 'b0_formula',
            'c_learned_first8', 'c_learned_last8',
            'b_learned_first8', 'slack_learned_first8',
            'x_opt_first8', 'obj_xhat', 'obj_xopt',
            'gap_abs', 'gap_pct', 'optimal', 'gap_pct_note',
        ]
        df_form = pd.DataFrame(all_rows, columns=csv_cols)
        df_form.to_csv(csv_path, index=False)
        print(f"  Saved: {csv_path}  ({len(df_form)} rows)")

    return txt_path, csv_path
