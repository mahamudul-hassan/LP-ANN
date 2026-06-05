"""
Math-formulation string builders (Section 9): render LP / IP / MIP
learned formulations into LaTeX-ish text panels shown inside the 2D plots.
"""
import numpy as np


def _math_panel_lp(prob, b0, c_lrn, b_lrn):
    A = prob['A']
    lines_init = [
        r'$\mathbf{Initial:}$',
        r'$\max\ \mathbf{c}_0^\top \mathbf{x}$',
        r'$\text{s.t.}$',
    ]
    for k in range(len(b0)):
        row = A[k]
        lines_init.append(
            f'  ${row[0]:.1f}x_1 + {row[1]:.1f}x_2 \\leq {b0[k]:.2f}$')
    lines_init += [r'$\mathbf{x} \geq \mathbf{0}$',
                   r'$\mathbf{c}_0 \sim \mathrm{Uniform}[1,200]$']

    lines_lrn = [
        r'$\mathbf{Learned:}$',
        r'$\max\ \mathbf{c}^{*\top} \mathbf{x}$',
        r'$\text{s.t.}$',
    ]
    for k in range(len(b_lrn)):
        row = A[k]
        lines_lrn.append(
            f'  ${row[0]:.1f}x_1 + {row[1]:.1f}x_2 \\leq {b_lrn[k]:.2f}$')
    lines_lrn += [r'$\mathbf{x} \geq \mathbf{0}$',
                  f'$\\mathbf{{c}}^* = [{c_lrn[0]:.1f},\\ {c_lrn[1]:.1f}]$']
    return '\n'.join(lines_init), '\n'.join(lines_lrn)


def _math_panel_ip(prob, b0, c_lrn, b_lrn):
    A = prob['A']
    lines_init = [
        r'$\mathbf{Initial\ (IP):}$',
        r'$\max\ \mathbf{c}_0^\top \mathbf{x}$',
        r'$\text{s.t.}$',
    ]
    for k in range(min(len(b0), 4)):
        row = A[k]
        lines_init.append(
            f'  ${row[0]:.1f}x_1 + {row[1]:.1f}x_2 \\leq {b0[k]:.2f}$')
    lines_init.append(r'$\mathbf{x} \in \mathbb{Z}_{\geq 0}^N$')
    lines_init.append(r'$\mathbf{b}_0 = 1.4\,A\hat{\mathbf{x}}$')

    lines_lrn = [
        r'$\mathbf{Learned\ (IP):}$',
        r'$\max\ \mathbf{c}^{*\top} \mathbf{x}$',
        r'$\text{s.t.}$',
    ]
    for k in range(min(len(b_lrn), 4)):
        row = A[k]
        lines_lrn.append(
            f'  ${row[0]:.1f}x_1 + {row[1]:.1f}x_2 \\leq {b_lrn[k]:.2f}$')
    lines_lrn.append(r'$\mathbf{x} \in \mathbb{Z}_{\geq 0}^N$')
    lines_lrn.append(f'$\\mathbf{{c}}^* = [{c_lrn[0]:.1f},\\ {c_lrn[1]:.1f}]$')
    return '\n'.join(lines_init), '\n'.join(lines_lrn)


def _math_panel_mip(prob, b0, c_lrn, b_lrn):
    A = prob['A']
    lines_init = [
        r'$\mathbf{Initial\ (MIP):}$',
        r'$\max\ \mathbf{c}_0^\top \mathbf{x}$',
        r'$\text{s.t.}$',
    ]
    for k in range(min(len(b0), 3)):
        row = A[k]
        lines_init.append(
            f'  ${row[0]:.1f}x_1 + {row[1]:.1f}x_2 \\leq {b0[k]:.2f}$')
    lines_init.append(r'$x_1 \in \mathbb{R}_{\geq 0},\ x_2 \in \mathbb{Z}_{\geq 0}$')
    lines_init.append(r'$\mathbf{b}_0 = 1.4\,A\hat{\mathbf{x}}$')

    lines_lrn = [
        r'$\mathbf{Learned\ (MIP):}$',
        r'$\max\ \mathbf{c}^{*\top} \mathbf{x}$',
        r'$\text{s.t.}$',
    ]
    for k in range(min(len(b_lrn), 3)):
        row = A[k]
        lines_lrn.append(
            f'  ${row[0]:.1f}x_1 + {row[1]:.1f}x_2 \\leq {b_lrn[k]:.2f}$')
    lines_lrn.append(r'$x_1 \in \mathbb{R}_{\geq 0},\ x_2 \in \mathbb{Z}_{\geq 0}$')
    lines_lrn.append(f'$\\mathbf{{c}}^* = [{c_lrn[0]:.1f},\\ {c_lrn[1]:.1f}]$')
    return '\n'.join(lines_init), '\n'.join(lines_lrn)


def _add_math_box(ax, text, loc='lower right', fontsize=9.5):
    # UPDATED: larger fontsize (9.5), bold weight, thicker border
    props = dict(boxstyle='round,pad=0.5', facecolor='#FFFDE7',
                 edgecolor='#B7950B', alpha=0.93, linewidth=1.6)
    locs = {
        'lower right': ((0.98, 0.02), 'right',  'bottom'),
        'lower left' : ((0.02, 0.02), 'left',   'bottom'),
        'upper right': ((0.98, 0.98), 'right',  'top'),
        'upper left' : ((0.02, 0.98), 'left',   'top'),
    }
    xy, ha, va = locs.get(loc, locs['lower right'])
    ax.text(xy[0], xy[1], text, transform=ax.transAxes,
            fontsize=fontsize, ha=ha, va=va, bbox=props,
            fontweight='bold',          # UPDATED: bold
            zorder=20, linespacing=1.6)
