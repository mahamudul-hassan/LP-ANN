"""
Training-convergence plots (Section 11) for the large-scale benchmark.
"""
import numpy as np
import matplotlib.pyplot as plt

from .config import OBJ_TOL
from .plotstyle import PAL


def plot_convergence(prob_id, prob_name, history, savedir='plots'):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    fig.suptitle(f'Training Convergence -- {prob_name} ({prob_id})',
                 fontsize=13, fontweight='bold')

    ax = axes[0]
    lc = history.get('phase1_loss_c', [])
    if lc:
        ax.semilogy(range(1, len(lc) + 1), lc, color=PAL['ours'],
                    linewidth=1.8, label='L_c')
    ax.set_xlabel('Gradient Step');  ax.set_ylabel('L_c (log scale)')
    ax.set_title('Phase 1: ObjectiveNet Loss', fontsize=11)
    ax.legend(fontsize=9);  ax.set_facecolor('#F8F9FA')

    ax = axes[1]
    lb = history.get('phase2_loss_b', [])
    if lb:
        ax.semilogy(range(1, len(lb) + 1), lb, color=PAL['con_lrn'],
                    linewidth=1.8, label='L_b')
    ax.set_xlabel('Gradient Step');  ax.set_ylabel('L_b (log scale)')
    ax.set_title('Phase 2: ConstraintNet Loss', fontsize=11)
    ax.legend(fontsize=9);  ax.set_facecolor('#F8F9FA')

    ax  = axes[2]
    g3  = history.get('phase3_gap', [])
    gp3 = history.get('phase3_gap_pct', [])
    r3  = history.get('phase3_round', [])
    if g3 and r3:
        ax2 = ax.twinx()
        l1, = ax.plot(r3, g3, color=PAL['xhat'], linewidth=1.8,
                      marker='o', markersize=4, label='Gap Delta (abs)')
        l2, = ax2.plot(r3, gp3, color=PAL['cp'], linewidth=1.4,
                       linestyle='-.', marker='s', markersize=3, label='Gap%')
        ax.axhline(OBJ_TOL, color='gray', linewidth=1.0,
                   linestyle='--', alpha=0.7, label=f'eps={OBJ_TOL}')
        ax.set_xlabel('Phase 3 Round')
        ax.set_ylabel('|c^T x^ - c^T x*| (abs)')
        ax2.set_ylabel('Gap% = 100x|Delta|/max(|c^T x^|,1)', color=PAL['cp'])
        ax.set_title('Phase 3: Optimality Gap', fontsize=11)
        ax.legend([l1], [l1.get_label()], fontsize=8.5, loc='upper right')
        ax2.legend([l2], [l2.get_label()], fontsize=8.0, loc='lower right')
    ax.set_facecolor('#F8F9FA')

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(f'{savedir}/convergence_{prob_id}.{ext}', dpi=300)
    plt.close()
    print(f"  Saved: convergence_{prob_id}")
