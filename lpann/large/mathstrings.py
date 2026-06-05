"""
Math-formulation string builders (Section 9) for the large-scale 2D panels.
"""
import numpy as np


def _math_panel_lp(prob, b0, c_lrn, b_lrn):
    A = prob['A']
    lines_init = ['Initial:', 'max c_0^T x', 's.t.']
    for k in range(min(len(b0), 3)):
        lines_init.append(f'  row {k+1}: sum(A[{k}]*x) <= {b0[k]:.2f}')
    lines_init += [f'  ... ({prob["n_cons"]} constraints total)',
                   'x >= 0', 'c_0 ~ Uniform[1,200]']

    lines_lrn = ['Learned:', 'max c*^T x', 's.t.']
    for k in range(min(len(b_lrn), 3)):
        lines_lrn.append(f'  row {k+1}: sum(A[{k}]*x) <= {b_lrn[k]:.2f}')
    lines_lrn += [f'  ... ({prob["n_cons"]} constraints total)',
                  'x >= 0',
                  f'c*[0]={c_lrn[0]:.1f} ... c*[{len(c_lrn)-1}]={c_lrn[-1]:.1f}']
    return '\n'.join(lines_init), '\n'.join(lines_lrn)


def _math_panel_ip(prob, b0, c_lrn, b_lrn):
    return _math_panel_lp(prob, b0, c_lrn, b_lrn)


def _math_panel_mip(prob, b0, c_lrn, b_lrn):
    return _math_panel_lp(prob, b0, c_lrn, b_lrn)


def _add_math_box(ax, text, loc='lower right', fontsize=7.0):
    props = dict(boxstyle='round,pad=0.4', facecolor='#FFFDE7',
                 edgecolor='#B7950B', alpha=0.90, linewidth=1.1)
    locs = {
        'lower right': ((0.98, 0.02), 'right',  'bottom'),
        'lower left' : ((0.02, 0.02), 'left',   'bottom'),
        'upper right': ((0.98, 0.98), 'right',  'top'),
        'upper left' : ((0.02, 0.98), 'left',   'top'),
    }
    xy, ha, va = locs.get(loc, locs['lower right'])
    ax.text(xy[0], xy[1], text, transform=ax.transAxes,
            fontsize=fontsize, ha=ha, va=va, bbox=props,
            zorder=20, linespacing=1.5)
