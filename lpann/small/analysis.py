"""
Cross-problem analysis & comparison plots (Section 12): main gap
comparison, optimality-rate / mean-gap bars, performance heatmap, and the
time-vs-size scalability scatter.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

from .plotstyle import PAL, DISTINCT_COLORS, _bold_ticks


def plot_main_comparison(df, savedir='plots'):
    methods = ['LP-ANN (Ours)', 'ASL (InvOpt)', 'Cutting-Plane (Pyomo)']
    # UPDATED: maximally distinguishable — navy / red / orange
    colors  = [DISTINCT_COLORS[0], DISTINCT_COLORS[1], DISTINCT_COLORS[2]]
    markers = ['o', 's', '^']

    fig = plt.figure(figsize=(20, 15))
    gs  = gridspec.GridSpec(2, 2, hspace=0.52, wspace=0.40)
    ax_bar  = fig.add_subplot(gs[0, :])
    ax_box  = fig.add_subplot(gs[1, 0])
    ax_scat = fig.add_subplot(gs[1, 1])

    pids  = df[df['method'] == methods[0]]['problem_id'].tolist()
    x_pos = np.arange(len(pids));  w = 0.27

    # (a) Grouped bar
    for mi, (meth, col) in enumerate(zip(methods, colors)):
        sub = df[df['method'] == meth].set_index('problem_id')
        gaps_pct = []
        for pid in pids:
            gp = sub.loc[pid, 'gap_pct'] if pid in sub.index else 100.0
            gp = 100.0 if np.isinf(gp) or np.isnan(gp) else min(float(gp), 100.0)
            gaps_pct.append(gp)
        ax_bar.bar(x_pos + mi * w, gaps_pct, width=w, label=meth,
                   color=col, alpha=0.88, edgecolor='white',
                   linewidth=0.6, zorder=3)

    ax_bar.set_yscale('symlog', linthresh=0.01)
    ax_bar.axhline(0, color='#27AE60', linewidth=1.6, linestyle='--',
                   alpha=0.75, label='0% = optimal')
    ax_bar.set_xticks(x_pos + w)
    ax_bar.set_xticklabels(pids, rotation=55, ha='right',
                            fontsize=11, fontweight='bold')
    ax_bar.set_ylabel(
        'Optimality Gap%  [0% = optimal, higher = worse — symlog scale]',
        fontsize=13, fontweight='bold')
    ax_bar.set_title(
        r'(a)  Percentage Optimality Gap per Problem and Method'  '\n'
        r'     gap% $= 100 \times |\mathbf{c}^\top\hat{\mathbf{x}} - \mathbf{c}^\top\mathbf{x}^*|'
        r'\,/\,\max(|\mathbf{c}^\top\hat{\mathbf{x}}|,\,1)$   [full decimal precision]',
        fontsize=13, fontweight='bold', pad=9)
    leg = ax_bar.legend(fontsize=11, loc='upper right', ncol=4)
    for t in leg.get_texts(): t.set_fontweight('bold')

    type_col = {'LP': '#D6EAF8', 'IP': '#D5F5E3', 'MIP': '#FEF9E7'}  # UPDATED: darker
    for pid, xp in zip(pids, x_pos):
        pt = df[df['problem_id'] == pid]['problem_type'].iloc[0]
        ax_bar.axvspan(xp - 0.05, xp + 3 * w + 0.05,
                       facecolor=type_col.get(pt, 'white'), alpha=0.40, zorder=0)
    p_patches = [mpatches.Patch(color=v, alpha=0.7, label=k)
                 for k, v in type_col.items()]
    leg2 = ax_bar.legend(handles=p_patches, fontsize=11, loc='upper left',
                          title='Problem type')
    leg2.get_title().set_fontweight('bold')
    for t in leg2.get_texts(): t.set_fontweight('bold')
    ax_bar.add_artist(leg2)
    ax_bar.set_facecolor('#F0F4F8')
    for lbl in ax_bar.get_yticklabels():
        lbl.set_fontweight('bold'); lbl.set_fontsize(12)

    # (b) Box plot
    ptypes   = ['LP', 'IP', 'MIP']
    box_data = [];  box_lbl = [];  box_col = []
    for pt in ptypes:
        for meth, col in zip(methods, colors):
            vals = df[(df['problem_type'] == pt) & (df['method'] == meth)]['gap_pct'].dropna()
            vals = vals[~np.isinf(vals)].clip(upper=100.0)
            box_data.append(vals.tolist())
            box_lbl.append(f'{pt}\n{meth.split()[0]}')
            box_col.append(col)
    bp = ax_box.boxplot(box_data, patch_artist=True, notch=False, widths=0.62,
                        medianprops=dict(color='white', linewidth=2.5),
                        flierprops=dict(marker='o', markersize=4, alpha=0.6),
                        whiskerprops=dict(linewidth=1.8),
                        capprops=dict(linewidth=1.8),
                        boxprops=dict(linewidth=1.8))
    for patch, col in zip(bp['boxes'], box_col):
        patch.set(facecolor=col, alpha=0.80)
    ax_box.set_yscale('symlog', linthresh=0.01)
    ax_box.axhline(0, color='#27AE60', linewidth=1.4, linestyle='--', alpha=0.7)
    ax_box.set_xticks(range(1, len(box_lbl) + 1))
    ax_box.set_xticklabels(box_lbl, fontsize=11, fontweight='bold')
    ax_box.set_ylabel('Gap% (0% = optimal) — symlog', fontsize=13, fontweight='bold')
    ax_box.set_title('(b)  Gap% Distribution by Type × Method',
                     fontsize=13, fontweight='bold')
    ax_box.set_facecolor('#F0F4F8')
    hndls = [mpatches.Patch(color=c, alpha=0.85, label=m)
             for m, c in zip(methods, colors)]
    leg = ax_box.legend(handles=hndls, fontsize=11, loc='upper right')
    for t in leg.get_texts(): t.set_fontweight('bold')
    for lbl in ax_box.get_yticklabels():
        lbl.set_fontweight('bold'); lbl.set_fontsize(12)

    # (c) Time vs gap% scatter
    for meth, col, mk in zip(methods, colors, markers):
        sub = df[df['method'] == meth]
        gp  = sub['gap_pct'].clip(upper=100).fillna(100)
        t   = sub['solve_time_s'].clip(upper=600).fillna(600)
        ax_scat.scatter(t, gp, color=col, marker=mk, s=80, alpha=0.85,
                        edgecolors='white', linewidths=0.8,
                        label=meth, zorder=5)
    ax_scat.set_xscale('log')
    ax_scat.set_yscale('symlog', linthresh=0.01)
    ax_scat.axhline(0, color='#27AE60', linewidth=1.4, linestyle='--', alpha=0.7)
    ax_scat.set_xlabel('Wall-Clock Time (s, log)', fontsize=13, fontweight='bold')
    ax_scat.set_ylabel('Gap% (lower = better)', fontsize=13, fontweight='bold')
    ax_scat.set_title('(c)  Efficiency: Time vs. Gap%',
                      fontsize=13, fontweight='bold')
    leg = ax_scat.legend(fontsize=11)
    for t in leg.get_texts(): t.set_fontweight('bold')
    ax_scat.set_facecolor('#F0F4F8')
    _bold_ticks(ax_scat)

    plt.savefig(f'{savedir}/main_comparison.pdf', dpi=300)
    plt.savefig(f'{savedir}/main_comparison.png', dpi=300)
    plt.close();  print("  Saved: main_comparison")


def plot_optimality_and_gap(df, savedir='plots'):
    methods = ['LP-ANN (Ours)', 'ASL (InvOpt)', 'Cutting-Plane (Pyomo)']
    ptypes  = ['LP', 'IP', 'MIP']
    # UPDATED: navy / red / orange — all well-separated
    colors  = [DISTINCT_COLORS[0], DISTINCT_COLORS[1], DISTINCT_COLORS[2]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6))
    x = np.arange(len(ptypes));  w = 0.25

    for mi, (meth, col) in enumerate(zip(methods, colors)):
        rates = []
        for pt in ptypes:
            sub = df[(df['method'] == meth) & (df['problem_type'] == pt)]
            rates.append(100.0 * sub['optimal'].mean() if len(sub) > 0 else 0.0)
        ax1.bar(x + mi * w, rates, width=w, label=meth,
                color=col, alpha=0.88, edgecolor='white', zorder=3,
                linewidth=0.6)
        for xp, r in zip(x + mi * w, rates):
            ax1.text(xp, r + 1.5, f'{r:.0f}%', ha='center', va='bottom',
                     fontsize=11, fontweight='bold', color=col)

    ax1.set_xticks(x + w);  ax1.set_xticklabels(ptypes, fontsize=13, fontweight='bold')
    ax1.set_ylim(0, 122);   ax1.set_ylabel('Optimality Rate (%)', fontsize=14, fontweight='bold')
    ax1.set_title('(a) Optimality Achievement Rate\n(gap < ε=0.001)',
                  fontsize=13, fontweight='bold')
    leg = ax1.legend(fontsize=12)
    for t in leg.get_texts(): t.set_fontweight('bold')
    ax1.set_facecolor('#F0F4F8')
    ax1.axhline(100, color='gray', linewidth=1.0, linestyle='--', alpha=0.5)
    _bold_ticks(ax1)

    for mi, (meth, col) in enumerate(zip(methods, colors)):
        means = []
        for pt in ptypes:
            sub = df[(df['method'] == meth) & (df['problem_type'] == pt)]
            gps = sub['gap_pct'].dropna()
            gps = gps[~np.isinf(gps)]
            means.append(float(gps.mean()) if len(gps) > 0 else 100.0)
        ax2.bar(x + mi * w, means, width=w, label=meth,
                color=col, alpha=0.88, edgecolor='white', zorder=3,
                linewidth=0.6)
        for xp, mv in zip(x + mi * w, means):
            ax2.text(xp, mv + 0.02, f'{mv:.4f}', ha='center', va='bottom',
                     fontsize=9.5, fontweight='bold', color=col)

    ax2.set_xticks(x + w);  ax2.set_xticklabels(ptypes, fontsize=13, fontweight='bold')
    ax2.set_ylabel('Mean Gap% (0% = optimal, full decimals)', fontsize=13, fontweight='bold')
    ax2.set_title('(b) Mean Percentage Gap\nby Problem Type & Method',
                  fontsize=13, fontweight='bold')
    leg = ax2.legend(fontsize=12)
    for t in leg.get_texts(): t.set_fontweight('bold')
    ax2.set_facecolor('#F0F4F8')
    ax2.set_yscale('symlog', linthresh=0.001)
    _bold_ticks(ax2)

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
    # UPDATED: lighter colormap — white for best (optimal), light yellow for
    # mid range, light salmon for worst; all light so BLACK text is readable
    cmap = LinearSegmentedColormap.from_list(
        'opt_light',
        ['#FFFFFF',   # 0% gap → pure white
         '#D6EAF8',   # very small gap → light blue
         '#FDEBD0',   # medium gap → light orange
         '#FADBD8',   # large gap → light pink/red
         '#C0392B'],  # worst → deep red (only at extremes)
        N=256)

    fig, ax = plt.subplots(figsize=(8, 14))
    im = ax.imshow(mat, aspect='auto', cmap=cmap,
                   vmin=np.log10(1e-5), vmax=np.log10(102))
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([m.split()[0] for m in methods],
                       fontsize=13, fontweight='bold')
    ax.set_yticks(range(len(pids)))
    ax.set_yticklabels(pids, fontsize=10, fontweight='bold')

    # ALL cell text: numerical gap% only — no Unicode symbols
    # Optimal cells show "0.0000%" (their actual gap value), not a symbol
    for pi in range(len(pids)):
        for mi in range(len(methods)):
            sub = df[(df['problem_id'] == pids[pi]) & (df['method'] == methods[mi])]
            if len(sub) > 0:
                gp = sub['gap_pct'].values[0]
                try:
                    gp_f = float(gp)
                    if not (np.isnan(gp_f) or np.isinf(gp_f)):
                        txt = f'{gp_f:.4f}%'
                    else:
                        txt = 'N/A'
                except (ValueError, TypeError):
                    txt = 'N/A'
                ax.text(mi, pi, txt, ha='center', va='center',
                        fontsize=9, color='black', fontweight='bold')

    cbar = fig.colorbar(im, ax=ax, shrink=0.4, pad=0.02)
    cbar.set_label('log₁₀(gap%+ε)  [white=optimal, darker=worse]',
                   fontsize=11, fontweight='bold')
    for t in cbar.ax.get_yticklabels():
        t.set_fontweight('bold'); t.set_fontsize(11)

    ax.set_title('Performance Heatmap: Gap% (full decimals)\n'
                 '(✓=optimal  0%=optimal  white=best)',
                 fontsize=13, fontweight='bold')
    ax.axhline(9.5,  color='#2C3E50', linewidth=2.8)
    ax.axhline(19.5, color='#2C3E50', linewidth=2.8)
    for yc, lbl in [(4.5, 'LP'), (14.5, 'IP'), (24.5, 'MIP')]:
        ax.text(2.62, yc, lbl, fontsize=14, color='#2C3E50',
                fontweight='bold', va='center', ha='left', rotation=90)

    plt.tight_layout()
    plt.savefig(f'{savedir}/heatmap.pdf', dpi=300)
    plt.savefig(f'{savedir}/heatmap.png', dpi=300)
    plt.close();  print("  Saved: heatmap")


def plot_scalability(df, savedir='plots'):
    methods = ['LP-ANN (Ours)', 'ASL (InvOpt)', 'Cutting-Plane (Pyomo)']
    # UPDATED: navy / red / orange — maximally distinguishable
    colors  = [DISTINCT_COLORS[0], DISTINCT_COLORS[1], DISTINCT_COLORS[2]]
    markers = ['o', 's', '^']
    ptypes  = ['LP', 'IP', 'MIP']

    # UPDATED: each subplot uses distinct subplot-level line colors too
    subplot_line_colors = [
        [DISTINCT_COLORS[0], DISTINCT_COLORS[1], DISTINCT_COLORS[2]],  # LP
        [DISTINCT_COLORS[0], DISTINCT_COLORS[1], DISTINCT_COLORS[2]],  # IP
        [DISTINCT_COLORS[0], DISTINCT_COLORS[1], DISTINCT_COLORS[2]],  # MIP
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0), sharey=True)
    for ax, pt, scols in zip(axes, ptypes, subplot_line_colors):
        for meth, col, mk in zip(methods, scols, markers):
            sub = df[(df['method'] == meth) & (df['problem_type'] == pt)]
            if not len(sub):
                continue
            size = sub['n_vars'] * sub['n_cons']
            ax.scatter(size,
                       sub['solve_time_s'].clip(upper=600).fillna(600),
                       color=col, marker=mk, s=100, alpha=0.88,
                       edgecolors='white', linewidths=0.9,
                       label=meth, zorder=5)
        ax.set_xlabel('Problem Size ($N \\times M$)', fontsize=13, fontweight='bold')
        ax.set_title(f'{pt} Problems', fontsize=13, fontweight='bold')
        ax.set_facecolor('#F0F4F8')
        _bold_ticks(ax)
        if ax is axes[0]:
            ax.set_ylabel('Wall-Clock Time (s)', fontsize=13, fontweight='bold')
            leg = ax.legend(fontsize=11)
            for t in leg.get_texts(): t.set_fontweight('bold')

    fig.suptitle('Scalability: Wall-Clock Time vs. Problem Size ($N \\times M$)',
                 fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{savedir}/scalability.pdf', dpi=300)
    plt.savefig(f'{savedir}/scalability.png', dpi=300)
    plt.close();  print("  Saved: scalability")
