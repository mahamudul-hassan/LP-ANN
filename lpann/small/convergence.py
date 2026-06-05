"""
Training-convergence plots (Section 11): Phase 1 objective loss, Phase 2
constraint loss, and Phase 3 optimality-gap evolution for a single problem.
"""
import numpy as np
import matplotlib.pyplot as plt

from .config import OBJ_TOL
from .plotstyle import DISTINCT_COLORS, _bold_ticks


def plot_convergence(prob_id, prob_name, history, savedir='plots'):
    from matplotlib.lines import Line2D   # for clean legend handles

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0))
    fig.suptitle(f'Training Convergence — {prob_name} ({prob_id})',
                 fontsize=15, fontweight='bold')

    # ── Phase 1: ObjectiveNet loss ────────────────────────────────────────
    ax = axes[0]
    lc = history.get('phase1_loss_c', [])
    if lc:
        ax.semilogy(range(1, len(lc) + 1), lc,
                    color=DISTINCT_COLORS[0], linewidth=3.0)
    ax.set_xlabel('Gradient Step', fontsize=14, fontweight='bold')
    ax.set_ylabel(r'$\mathcal{L}_c$ (log scale)', fontsize=14, fontweight='bold')
    ax.set_title('Phase 1: ObjectiveNet Loss', fontsize=13, fontweight='bold')
    # Explicit Line2D handle — bypasses log-scale distortion in legend icon
    handle_c = Line2D([0], [0], color=DISTINCT_COLORS[0], linewidth=3.0,
                      label=r'$\mathcal{L}_c$')
    leg = ax.legend(handles=[handle_c], fontsize=12, handlelength=2.2,
                    handleheight=1.0)
    for t in leg.get_texts(): t.set_fontweight('bold')
    ax.set_facecolor('#F0F4F8')
    _bold_ticks(ax)

    # ── Phase 2: ConstraintNet loss ───────────────────────────────────────
    ax = axes[1]
    lb = history.get('phase2_loss_b', [])
    if lb:
        ax.semilogy(range(1, len(lb) + 1), lb,
                    color=DISTINCT_COLORS[2], linewidth=3.0)
    ax.set_xlabel('Gradient Step', fontsize=14, fontweight='bold')
    ax.set_ylabel(r'$\mathcal{L}_b$ (log scale)', fontsize=14, fontweight='bold')
    ax.set_title('Phase 2: ConstraintNet Loss', fontsize=13, fontweight='bold')
    # Explicit Line2D handle
    handle_b = Line2D([0], [0], color=DISTINCT_COLORS[2], linewidth=3.0,
                      label=r'$\mathcal{L}_b$')
    leg = ax.legend(handles=[handle_b], fontsize=12, handlelength=2.2,
                    handleheight=1.0)
    for t in leg.get_texts(): t.set_fontweight('bold')
    ax.set_facecolor('#F0F4F8')
    _bold_ticks(ax)

    # ── Phase 3: Optimality gap ───────────────────────────────────────────
    ax  = axes[2]
    g3  = history.get('phase3_gap', [])
    gp3 = history.get('phase3_gap_pct', [])
    r3  = history.get('phase3_round', [])
    if g3 and r3:
        ax2 = ax.twinx()
        ax.plot(r3, g3,
                color=DISTINCT_COLORS[1], linewidth=3.0,
                marker='o', markersize=5)
        ax2.plot(r3, gp3,
                 color=DISTINCT_COLORS[3], linewidth=2.5,
                 linestyle='-.', marker='s', markersize=4)
        ax.axhline(OBJ_TOL, color='#566573', linewidth=1.4,
                   linestyle='--', alpha=0.7)
        ax.set_xlabel('Phase 3 Round', fontsize=14, fontweight='bold')
        ax.set_ylabel(r'|$c^\top\hat{x} - c^\top x^*$| (abs)',
                      fontsize=13, fontweight='bold')
        ax2.set_ylabel('Gap%',
                       color=DISTINCT_COLORS[3], fontsize=13, fontweight='bold')
        ax.set_title('Phase 3: Optimality Gap', fontsize=13, fontweight='bold')
        # Explicit Line2D handles — no log-scale distortion
        h1 = Line2D([0], [0], color=DISTINCT_COLORS[1], linewidth=3.0,
                    marker='o', markersize=5, label=r'Gap $\Delta$ (abs)')
        h2 = Line2D([0], [0], color=DISTINCT_COLORS[3], linewidth=2.5,
                    linestyle='-.', marker='s', markersize=4, label='Gap%')
        h3 = Line2D([0], [0], color='#566573', linewidth=1.4,
                    linestyle='--', label=f'epsilon={OBJ_TOL}')
        leg1 = ax.legend(handles=[h1, h3], fontsize=11, loc='upper right',
                         handlelength=2.5)
        leg2 = ax2.legend(handles=[h2], fontsize=11, loc='lower right',
                          handlelength=2.5)
        for t in leg1.get_texts() + leg2.get_texts(): t.set_fontweight('bold')
        for lbl in ax2.get_yticklabels():
            lbl.set_fontweight('bold'); lbl.set_fontsize(13)
    ax.set_facecolor('#F0F4F8')
    _bold_ticks(ax)

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(f'{savedir}/convergence_{prob_id}.{ext}', dpi=300)
    plt.close()
    print(f"  Saved: convergence_{prob_id}")
