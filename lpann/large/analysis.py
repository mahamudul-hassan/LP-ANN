"""
Cross-problem analysis & comparison plots (Section 12), including the extra
problem-size plot used in the large-scale study.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

from .plotstyle import PAL


def plot_main_comparison(df, savedir='plots'):
    methods = ['LP-ANN (Ours)', 'ASL (InvOpt)', 'Cutting-Plane (Pyomo)']
    colors  = [PAL['ours'], PAL['asl'], PAL['cp']]
    markers = ['o', 's', '^']

    fig = plt.figure(figsize=(18, 14))
    gs  = gridspec.GridSpec(2, 2, hspace=0.48, wspace=0.38)
    ax_bar  = fig.add_subplot(gs[0, :])
    ax_box  = fig.add_subplot(gs[1, 0])
    ax_scat = fig.add_subplot(gs[1, 1])

    pids  = df[df['method'] == methods[0]]['problem_id'].tolist()
    x_pos = np.arange(len(pids));  w = 0.27

    for mi, (meth, col) in enumerate(zip(methods, colors)):
        sub = df[df['method'] == meth].set_index('problem_id')
        gaps_pct = []
        for pid in pids:
            gp = sub.loc[pid, 'gap_pct'] if pid in sub.index else 100.0
            gp = 100.0 if np.isinf(gp) or np.isnan(gp) else min(float(gp), 100.0)
            gaps_pct.append(gp)
        ax_bar.bar(x_pos + mi * w, gaps_pct, width=w, label=meth,
                   color=col, alpha=0.82, edgecolor='white', linewidth=0.5, zorder=3)

    ax_bar.set_yscale('symlog', linthresh=0.01)
    ax_bar.axhline(0, color='green', linewidth=1.0, linestyle='--',
                   alpha=0.7, label='0% = optimal')
    ax_bar.set_xticks(x_pos + w)
    ax_bar.set_xticklabels(pids, rotation=45, ha='right', fontsize=9)
    ax_bar.set_ylabel('Optimality Gap%  [0% = optimal, higher = worse -- symlog scale]',
                      fontsize=11)
    ax_bar.set_title(
        '(a)  Percentage Optimality Gap per Problem and Method\n'
        '     gap% = 100 x |c^T x^ - c^T x*| / max(|c^T x^|, 1)   [full decimal precision]',
        fontsize=12, fontweight='bold', pad=8)
    ax_bar.legend(fontsize=9.5, loc='upper right', ncol=4)

    type_col = {'LP': '#EBF5FB', 'IP': '#EAFAF1', 'MIP': '#FEF9E7'}
    for pid, xp in zip(pids, x_pos):
        pt = df[df['problem_id'] == pid]['problem_type'].iloc[0]
        ax_bar.axvspan(xp - 0.05, xp + 3 * w + 0.05,
                       facecolor=type_col.get(pt, 'white'), alpha=0.28, zorder=0)
    p_patches = [mpatches.Patch(color=v, alpha=0.5, label=k)
                 for k, v in type_col.items()]
    leg2 = ax_bar.legend(handles=p_patches, fontsize=8.5, loc='upper left',
                          title='Problem type')
    ax_bar.add_artist(leg2)
    ax_bar.set_facecolor('#F8F9FA')

    ptypes   = ['LP', 'IP', 'MIP']
    box_data = [];  box_lbl = [];  box_col = []
    for pt in ptypes:
        for meth, col in zip(methods, colors):
            vals = df[(df['problem_type'] == pt) & (df['method'] == meth)]['gap_pct'].dropna()
            vals = vals[~np.isinf(vals)].clip(upper=100.0)
            box_data.append(vals.tolist())
            box_lbl.append(f'{pt}\n{meth.split()[0]}')
            box_col.append(col)
    bp = ax_box.boxplot(box_data, patch_artist=True, notch=False, widths=0.6,
                        medianprops=dict(color='white', linewidth=2),
                        flierprops=dict(marker='o', markersize=3, alpha=0.5))
    for patch, col in zip(bp['boxes'], box_col):
        patch.set(facecolor=col, alpha=0.75)
    ax_box.set_yscale('symlog', linthresh=0.01)
    ax_box.axhline(0, color='green', linewidth=0.9, linestyle='--', alpha=0.6)
    ax_box.set_xticks(range(1, len(box_lbl) + 1))
    ax_box.set_xticklabels(box_lbl, fontsize=7.5)
    ax_box.set_ylabel('Gap% (0% = optimal) -- symlog', fontsize=11)
    ax_box.set_title('(b)  Gap% Distribution by Type x Method',
                     fontsize=11, fontweight='bold')
    ax_box.set_facecolor('#F8F9FA')
    hndls = [mpatches.Patch(color=c, alpha=0.8, label=m)
             for m, c in zip(methods, colors)]
    ax_box.legend(handles=hndls, fontsize=8.5, loc='upper right')

    for meth, col, mk in zip(methods, colors, markers):
        sub = df[df['method'] == meth]
        gp  = sub['gap_pct'].clip(upper=100).fillna(100)
        t   = sub['solve_time_s'].clip(upper=600).fillna(600)
        ax_scat.scatter(t, gp, color=col, marker=mk, s=60, alpha=0.78,
                        edgecolors='white', linewidths=0.6, label=meth, zorder=5)
    ax_scat.set_xscale('log')
    ax_scat.set_yscale('symlog', linthresh=0.01)
    ax_scat.axhline(0, color='green', linewidth=0.9, linestyle='--', alpha=0.6)
    ax_scat.set_xlabel('Wall-Clock Time (s, log)', fontsize=11)
    ax_scat.set_ylabel('Gap% (lower = better)', fontsize=11)
    ax_scat.set_title('(c)  Efficiency: Time vs. Gap%',
                      fontsize=11, fontweight='bold')
    ax_scat.legend(fontsize=9);  ax_scat.set_facecolor('#F8F9FA')

    plt.savefig(f'{savedir}/main_comparison.pdf', dpi=300)
    plt.savefig(f'{savedir}/main_comparison.png', dpi=300)
    plt.close();  print("  Saved: main_comparison")


def plot_optimality_and_gap(df, savedir='plots'):
    methods = ['LP-ANN (Ours)', 'ASL (InvOpt)', 'Cutting-Plane (Pyomo)']
    ptypes  = ['LP', 'IP', 'MIP']
    colors  = [PAL['ours'], PAL['asl'], PAL['cp']]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    x = np.arange(len(ptypes));  w = 0.25

    for mi, (meth, col) in enumerate(zip(methods, colors)):
        rates = []
        for pt in ptypes:
            sub = df[(df['method'] == meth) & (df['problem_type'] == pt)]
            rates.append(100.0 * sub['optimal'].mean() if len(sub) > 0 else 0.0)
        ax1.bar(x + mi * w, rates, width=w, label=meth,
                color=col, alpha=0.85, edgecolor='white', zorder=3)
        for xp, r in zip(x + mi * w, rates):
            ax1.text(xp, r + 1.5, f'{r:.0f}%', ha='center', va='bottom',
                     fontsize=9, fontweight='bold', color=col)

    ax1.set_xticks(x + w);  ax1.set_xticklabels(ptypes, fontsize=12)
    ax1.set_ylim(0, 118);   ax1.set_ylabel('Optimality Rate (%)', fontsize=12)
    ax1.set_title('(a) Optimality Achievement Rate\n(gap < eps=0.001)',
                  fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10);  ax1.set_facecolor('#F8F9FA')
    ax1.axhline(100, color='gray', linewidth=0.8, linestyle='--', alpha=0.5)

    for mi, (meth, col) in enumerate(zip(methods, colors)):
        means = []
        for pt in ptypes:
            sub = df[(df['method'] == meth) & (df['problem_type'] == pt)]
            gps = sub['gap_pct'].dropna()
            gps = gps[~np.isinf(gps)]
            means.append(float(gps.mean()) if len(gps) > 0 else 100.0)
        ax2.bar(x + mi * w, means, width=w, label=meth,
                color=col, alpha=0.85, edgecolor='white', zorder=3)
        for xp, mv in zip(x + mi * w, means):
            ax2.text(xp, mv + 0.02, f'{mv:.4f}', ha='center', va='bottom',
                     fontsize=8, color=col)

    ax2.set_xticks(x + w);  ax2.set_xticklabels(ptypes, fontsize=12)
    ax2.set_ylabel('Mean Gap% (0% = optimal, full decimals)', fontsize=11)
    ax2.set_title('(b) Mean Percentage Gap\nby Problem Type & Method',
                  fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10);  ax2.set_facecolor('#F8F9FA')
    ax2.set_yscale('symlog', linthresh=0.001)

    plt.tight_layout()
    plt.savefig(f'{savedir}/optimality_and_gap.pdf', dpi=300)
    plt.savefig(f'{savedir}/optimality_and_gap.png', dpi=300)
    plt.close();  print("  Saved: optimality_and_gap")


def plot_heatmap(df, savedir='plots'):
    methods = ['LP-ANN (Ours)', 'ASL (InvOpt)', 'Cutting-Plane (Pyomo)']
    pids    = sorted(df['problem_id'].unique())
    mat     = np.full((len(pids), len(methods)), np.nan)

    for pi, pid in enumerate(pids):
        for mi, meth in enumerate(methods):
            sub = df[(df['problem_id'] == pid) & (df['method'] == meth)]
            if len(sub) > 0:
                gp = float(sub['gap_pct'].values[0]) if not (
                    np.isnan(float(sub['gap_pct'].values[0])) or
                    np.isinf(float(sub['gap_pct'].values[0]))) else 100.0
                mat[pi, mi] = np.log10(max(gp, 1e-6) + 1e-6)

    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        'opt', ['#1A5276', '#2E86C1', '#85C1E9', '#F9E79F', '#E74C3C'], N=256)

    fig, ax = plt.subplots(figsize=(7, 8))
    im = ax.imshow(mat, aspect='auto', cmap=cmap,
                   vmin=np.log10(1e-5), vmax=np.log10(102))
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([m.split()[0] for m in methods], fontsize=11, fontweight='bold')
    ax.set_yticks(range(len(pids)));  ax.set_yticklabels(pids, fontsize=9)

    for pi in range(len(pids)):
        for mi in range(len(methods)):
            sub = df[(df['problem_id'] == pids[pi]) & (df['method'] == methods[mi])]
            if len(sub) > 0:
                gp  = sub['gap_pct'].values[0]
                opt = sub['optimal'].values[0]
                try:
                    gp_f = float(gp)
                    txt  = 'OK' if opt else f'{gp_f:.4f}%'
                except (ValueError, TypeError):
                    txt = 'N/A'
                color = 'white' if (mat[pi, mi] > 0.8 or np.isnan(mat[pi, mi])) else 'black'
                ax.text(mi, pi, txt, ha='center', va='center',
                        fontsize=7.5, color=color,
                        fontweight='bold' if opt else 'normal')

    cbar = fig.colorbar(im, ax=ax, shrink=0.4, pad=0.02)
    cbar.set_label('log10(gap%+eps)  [dark=better, 0%=optimal]', fontsize=10)
    ax.set_title('Performance Heatmap: Gap% (full decimals)\n'
                 '(OK=optimal  0%=optimal  darker=better)',
                 fontsize=12, fontweight='bold')
    ax.axhline(2.5, color='white', linewidth=2.5)
    ax.axhline(5.5, color='white', linewidth=2.5)
    for yc, lbl in [(1.0, 'LP'), (4.0, 'IP'), (7.0, 'MIP')]:
        ax.text(2.62, yc, lbl, fontsize=13, color='white',
                fontweight='bold', va='center', ha='left', rotation=90)

    plt.tight_layout()
    plt.savefig(f'{savedir}/heatmap.pdf', dpi=300)
    plt.savefig(f'{savedir}/heatmap.png', dpi=300)
    plt.close();  print("  Saved: heatmap")


def plot_scalability(df, savedir='plots'):
    methods = ['LP-ANN (Ours)', 'ASL (InvOpt)', 'Cutting-Plane (Pyomo)']
    colors  = [PAL['ours'], PAL['asl'], PAL['cp']]
    markers = ['o', 's', '^']
    ptypes  = ['LP', 'IP', 'MIP']

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, pt in zip(axes, ptypes):
        for meth, col, mk in zip(methods, colors, markers):
            sub = df[(df['method'] == meth) & (df['problem_type'] == pt)]
            if not len(sub):
                continue
            size = sub['n_vars'] * sub['n_cons']
            ax.scatter(size,
                       sub['solve_time_s'].clip(upper=6000).fillna(6000),
                       color=col, marker=mk, s=75, alpha=0.82,
                       edgecolors='white', linewidths=0.7,
                       label=meth, zorder=5)
        ax.set_xlabel('Problem Size (N × M)', fontsize=11)
        ax.set_title(f'{pt} Problems', fontsize=11, fontweight='bold')
        ax.set_facecolor('#F8F9FA')
        ax.set_xscale('log')
        if ax is axes[0]:
            ax.set_ylabel('Wall-Clock Time (s)', fontsize=11)
            ax.legend(fontsize=8.5)

    fig.suptitle('Scalability: Wall-Clock Time vs. Problem Size (N × M)\n'
                 'LP01/IP01/MIP01 ≈ 100 vars  |  LP02/IP02/MIP02 ≈ 500 vars  |  '
                 'LP03/IP03/MIP03 ≈ 1000 vars',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{savedir}/scalability.pdf', dpi=300)
    plt.savefig(f'{savedir}/scalability.png', dpi=300)
    plt.close();  print("  Saved: scalability")


def plot_problem_sizes(problems, savedir='plots'):
    pids   = [p['id']    for p in problems]
    nvars  = [p['n_vars'] for p in problems]
    ncons  = [p['n_cons'] for p in problems]
    ptypes = [p['type']   for p in problems]

    type_col = {'LP': PAL['ours'], 'IP': PAL['asl'], 'MIP': PAL['cp']}
    bar_cols  = [type_col[t] for t in ptypes]

    x = np.arange(len(pids));  w = 0.38
    fig, ax = plt.subplots(figsize=(10, 4.5))
    b1 = ax.bar(x - w/2, nvars, width=w, label='Variables (N)',
                color=bar_cols, alpha=0.85, edgecolor='white')
    b2 = ax.bar(x + w/2, ncons, width=w, label='Constraints (M)',
                color=bar_cols, alpha=0.50, edgecolor='white')
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                f'{int(bar.get_height())}', ha='center', va='bottom',
                fontsize=7.5, fontweight='bold')
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                f'{int(bar.get_height())}', ha='center', va='bottom', fontsize=7.5)

    ax.set_xticks(x);  ax.set_xticklabels(pids, fontsize=9)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Problem Sizes — 9 Large-Scale Benchmark Problems\n'
                 '(3 LP: 100/500/1000 vars;  3 IP: 100/500/1000 vars;  '
                 '3 MIP: 100/500/1000 vars)',
                 fontsize=12, fontweight='bold')
    handles = ([mpatches.Patch(color=type_col[t], alpha=0.85, label=f'{t} problems')
                for t in ['LP', 'IP', 'MIP']] +
               [mpatches.Patch(color='gray', alpha=0.85, label='Variables (solid)'),
                mpatches.Patch(color='gray', alpha=0.45, label='Constraints (faded)')])
    ax.legend(handles=handles, fontsize=8.5, loc='upper left')
    ax.set_facecolor('#F8F9FA')
    ax.set_yscale('log')

    plt.tight_layout()
    plt.savefig(f'{savedir}/problem_sizes.pdf', dpi=300)
    plt.savefig(f'{savedir}/problem_sizes.png', dpi=300)
    plt.close();  print("  Saved: problem_sizes")
