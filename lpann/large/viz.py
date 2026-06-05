"""
2D feasible-region visualisations (Section 10) for the large-scale benchmark.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon as MplPolygon
from scipy.spatial import ConvexHull

from .plotstyle import PAL
from .solver import solve_mip
from .mathstrings import (_math_panel_lp, _math_panel_ip, _math_panel_mip,
                          _add_math_box)


def _feasible_verts_2d(A, b, x_max=25):
    A2 = np.vstack([A, [[-1, 0], [0, -1]]])
    b2 = np.concatenate([b, [0., 0.]])
    verts = []
    for i in range(len(b2)):
        for j in range(i + 1, len(b2)):
            try:
                x = np.linalg.solve(A2[[i, j]], b2[[i, j]])
                if (x >= -1e-6).all() and (A2 @ x <= b2 + 1e-6).all():
                    verts.append(np.clip(x, 0, x_max))
            except np.linalg.LinAlgError:
                pass
    if len(verts) < 3:
        return None
    verts = np.array(verts)
    try:
        hull = ConvexHull(verts)
        return verts[hull.vertices]
    except Exception:
        return verts


def _obj_contours(ax, c, xlim, ylim, n=6, alpha=0.35):
    x1g, x2g = np.meshgrid(np.linspace(*xlim, 200), np.linspace(*ylim, 200))
    Z = c[0] * x1g + c[1] * x2g
    ax.contour(x1g, x2g, Z, levels=n, colors=PAL['obj'],
               linewidths=0.7, alpha=alpha, linestyles='--')


def _add_polygon(ax, verts, facecolor, edgecolor, alpha=0.45, lw=2.0, zorder=2):
    if verts is None or len(verts) < 3:
        return
    try:
        hull = ConvexHull(verts)
        poly = plt.Polygon(verts[hull.vertices], closed=True,
                           facecolor=facecolor, edgecolor=edgecolor,
                           alpha=alpha, linewidth=lw, zorder=zorder)
        ax.add_patch(poly)
    except Exception:
        pass


def _draw_constraint_lines(ax, A, b, xlim, ylim, color, ls='-'):
    x1v = np.linspace(0, xlim[1] * 1.1, 300)
    for k, (row, rhs) in enumerate(zip(A, b)):
        a1, a2 = row[0], row[1]
        lbl = f'C{k+1}: {a1:.1f}*x1+{a2:.1f}*x2<={rhs:.1f}'
        if a2 > 1e-6:
            x2v  = (rhs - a1 * x1v) / a2
            mask = (x2v >= -0.1) & (x2v <= ylim[1] * 1.1)
            ax.plot(x1v[mask], x2v[mask], color=color,
                    linewidth=1.4, linestyle=ls, alpha=0.85,
                    label=lbl, zorder=3)
        elif a1 > 1e-6:
            ax.axvline(rhs / a1, color=color, linewidth=1.4,
                       linestyle=ls, alpha=0.85, label=lbl, zorder=3)


def plot_2d_lp(prob, our_res, savedir='plots'):
    A  = prob['A'];  b0 = prob['b0']
    xh = prob['x_hat'];  cs = our_res['c'];  bs = our_res['b']
    x1m = max(float(b0.max() / max(A[:, 0].max(), 1e-3)) * 1.2,
              float(xh[0]) * 2.5)
    x2m = max(float(b0.max() / max(A[:, 1].max(), 1e-3)) * 1.2,
              float(xh[1]) * 2.5)
    xlim = (0, x1m);  ylim = (0, x2m)
    xo_init = solve_mip(cs, A, b0, prob['var_types'])
    xo_lrn  = solve_mip(cs, A, bs, prob['var_types'])
    txt_init, txt_lrn = _math_panel_lp(prob, b0, cs, bs)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True)
    fig.suptitle(
        f'LP Feasible Region Evolution -- {prob["name"]} ({prob["id"]})\n'
        'b_0 (initial, loose) --> b* (learned, tight)',
        fontsize=13, fontweight='bold')

    for ax, b_use, title, fill, edge, ls, xo_show, txt in zip(
            axes, [b0, bs],
            ['Initial Region (b_0 = 1.4*A*x_hat)', 'Learned Region (b*)'],
            [PAL['init'], PAL['learn']],
            [PAL['con_init'], PAL['con_lrn']],
            ['--', '-'],
            [xo_init, xo_lrn],
            [txt_init, txt_lrn]):

        verts = _feasible_verts_2d(A[:2], b_use[:2])
        _add_polygon(ax, verts, fill, edge)
        _draw_constraint_lines(ax, A[:2], b_use[:2], xlim, ylim, edge, ls)
        _obj_contours(ax, cs[:2], xlim, ylim)
        ax.scatter(*xh[:2], s=220, c=PAL['xhat'], marker='*', zorder=10,
                   edgecolors='white', linewidths=0.8, label='x_hat (target)')
        if xo_show is not None and not np.allclose(xo_show[:2], xh[:2], atol=0.5):
            ax.scatter(*xo_show[:2], s=120, c=PAL['xopt'], marker='D',
                       zorder=9, edgecolors='white', linewidths=0.8,
                       label='x* (competitor)')
        _add_math_box(ax, txt, loc='lower right', fontsize=6.8)
        ax.set_xlim(*xlim);  ax.set_ylim(*ylim)
        ax.set_xlabel('x1', fontsize=12);  ax.set_ylabel('x2', fontsize=12)
        ax.set_title(title, fontsize=11.5, pad=6)
        ax.legend(fontsize=8.0, loc='upper right', framealpha=0.92)
        ax.set_facecolor('#F8F9FA')

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(f'{savedir}/feasible_lp_{prob["id"]}.{ext}', dpi=300)
    plt.close()
    print(f"  Saved: feasible_lp_{prob['id']}")


def plot_2d_ip(prob, our_res, savedir='plots'):
    A  = prob['A'];  b0 = prob['b0']
    xh = prob['x_hat'];  cs = our_res['c'];  bs = our_res['b']
    x1m = int(max(float(b0.max() / max(A[:, 0].max(), 1e-3)) * 1.3,
                  float(xh[0]) + 5))
    x2m = int(max(float(b0.max() / max(A[:, 1].max(), 1e-3)) * 1.3,
                  float(xh[1]) + 5))
    xlim = (0, x1m);  ylim = (0, x2m)
    xo_init = solve_mip(cs, A, b0, prob['var_types'])
    txt_init, txt_lrn = _math_panel_ip(prob, b0, cs, bs)

    def _int_pts(b_use):
        pts = []
        for x1 in range(x1m + 1):
            for x2 in range(x2m + 1):
                xv = np.array([x1, x2], np.float32)
                if (A[:2] @ xv <= b_use[:2] + 1e-6).all():
                    pts.append([x1, x2])
        return np.array(pts) if pts else np.empty((0, 2))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True)
    fig.suptitle(
        f'IP Integer Feasible Region Evolution -- {prob["name"]} ({prob["id"]})\n'
        'b_0 (initial) --> b* (learned)',
        fontsize=13, fontweight='bold')

    for ax, b_use, title, fill, edge, is_init, txt in zip(
            axes, [b0, bs],
            ['Initial (b_0): feasible integer points',
             'Learned (b*): tightened region'],
            [PAL['init'], PAL['learn']],
            [PAL['con_init'], PAL['con_lrn']],
            [True, False],
            [txt_init, txt_lrn]):

        verts = _feasible_verts_2d(A[:2], b_use[:2])
        _add_polygon(ax, verts, fill, edge, alpha=0.20)
        pts = _int_pts(b_use)
        if pts.shape[0] > 0:
            ax.scatter(pts[:, 0], pts[:, 1], s=65, c=fill,
                       edgecolors=edge, linewidths=0.9, zorder=5,
                       label='Feasible integer points', alpha=0.85)
        _obj_contours(ax, cs[:2], xlim, ylim)
        ax.scatter(*xh[:2], s=220, c=PAL['xhat'], marker='*', zorder=10,
                   edgecolors='white', linewidths=0.8, label='x_hat (target)')
        if is_init and xo_init is not None and not np.allclose(xo_init[:2], xh[:2], atol=0.5):
            ax.scatter(*xo_init[:2], s=130, c=PAL['xopt'], marker='D',
                       zorder=9, edgecolors='white', linewidths=0.8,
                       label='x* (competitor, b_0)')
        _add_math_box(ax, txt, loc='lower right', fontsize=6.8)
        ax.set_xlim(-0.5, x1m + 0.5);  ax.set_ylim(-0.5, x2m + 0.5)
        ax.set_xlabel('x1', fontsize=12);  ax.set_ylabel('x2', fontsize=12)
        ax.set_title(title, fontsize=11.5, pad=6)
        ax.set_xticks(range(x1m + 1));  ax.set_yticks(range(x2m + 1))
        ax.legend(fontsize=8.0, loc='upper right', framealpha=0.92)
        ax.set_facecolor('#F8F9FA')

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(f'{savedir}/feasible_ip_{prob["id"]}.{ext}', dpi=300)
    plt.close()
    print(f"  Saved: feasible_ip_{prob['id']}")


def plot_2d_mip(prob, our_res, savedir='plots'):
    A  = prob['A'];  b0 = prob['b0']
    xh = prob['x_hat'];  cs = our_res['c'];  bs = our_res['b']
    x1m = max(float(b0[0] / max(A[:, 0].max(), 1e-3)) * 1.4,
              float(xh[0]) + 5)
    x2m = int(max(float(b0[0] / max(A[:, 1].max(), 1e-3)) * 1.1,
                  float(xh[1]) + 4))
    xlim   = (0, x1m);  ylim = (-0.5, x2m + 0.5)
    x2_vals = list(range(x2m + 1))
    xo_init = solve_mip(cs, A, b0, prob['var_types'])
    txt_init, txt_lrn = _math_panel_mip(prob, b0, cs, bs)

    def _mip_strips(b_use):
        slices = {}
        for x2 in x2_vals:
            lo = 0.0;  hi = x1m;  ok = True
            for j in range(min(len(b_use), 4)):
                rhs = b_use[j] - A[j, 1] * x2
                if A[j, 0] > 1e-8:
                    hi = min(hi, rhs / A[j, 0])
                elif A[j, 0] < -1e-8:
                    if rhs / A[j, 0] > x1m:
                        ok = False;  break
                elif rhs < -1e-8:
                    ok = False;  break
            if ok and hi >= lo:
                slices[x2] = (lo, min(hi, x1m))
        return slices

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), sharey=True)
    fig.suptitle(
        f'MIP Feasible Region Evolution -- {prob["name"]} ({prob["id"]})\n'
        'x1: continuous, x2: integer  |  b_0 --> b*',
        fontsize=12, fontweight='bold')

    for ax, b_use, title, fill_mip, edge_mip, fill_lp, is_init, txt in zip(
            axes, [b0, bs],
            ['Initial (b_0): LP relax + MIP strips',
             'Learned (b*): tightened LP + MIP'],
            [PAL['init'], PAL['learn']],
            [PAL['con_init'], PAL['con_lrn']],
            [PAL['lp_relax'], '#FDEBD0'],
            [True, False],
            [txt_init, txt_lrn]):

        lp_verts = _feasible_verts_2d(A[:2], b_use[:2])
        _add_polygon(ax, lp_verts, fill_lp, edge_mip, alpha=0.25, lw=1.2, zorder=1)
        slices = _mip_strips(b_use)
        for x2, (lo, hi) in slices.items():
            ax.add_patch(plt.Rectangle(
                (lo, x2 - 0.30), hi - lo, 0.60,
                facecolor=fill_mip, edgecolor=edge_mip,
                alpha=0.62, linewidth=1.3, zorder=3))
            ax.plot([lo, hi], [x2, x2], color=edge_mip,
                    linewidth=2.2, alpha=0.92, zorder=4)
        _draw_constraint_lines(ax, A[:2], b_use[:2], xlim, ylim, edge_mip,
                               ls='--' if is_init else '-')
        _obj_contours(ax, cs[:2], xlim, ylim, n=7)
        ax.scatter(xh[0], xh[1], s=220, c=PAL['xhat'], marker='*',
                   zorder=10, edgecolors='white', linewidths=0.8,
                   label='x_hat (target)')
        if is_init and xo_init is not None and not np.allclose(xo_init[:2], xh[:2], atol=0.5):
            ax.scatter(xo_init[0], xo_init[1], s=130, c=PAL['xopt'],
                       marker='D', zorder=9, edgecolors='white', linewidths=0.8,
                       label='x* (competitor, b_0)')

        lp_patch  = mpatches.Patch(facecolor=fill_lp,  edgecolor=edge_mip,
                                    alpha=0.55, label='LP relax. region')
        mip_patch = mpatches.Patch(facecolor=fill_mip, edgecolor=edge_mip,
                                    alpha=0.75, label='MIP feasible strips')
        _add_math_box(ax, txt, loc='lower right', fontsize=6.8)
        ax.set_xlim(*xlim);  ax.set_ylim(*ylim)
        ax.set_xlabel('x1 (continuous)', fontsize=12)
        ax.set_ylabel('x2 (integer)',     fontsize=12)
        ax.set_yticks(x2_vals)
        ax.set_title(title, fontsize=11.5, pad=6)
        handles, labels = ax.get_legend_handles_labels()
        handles += [lp_patch, mip_patch]
        labels  += ['LP relax. region', 'MIP feasible strips']
        ax.legend(handles, labels, fontsize=7.5, loc='upper right', framealpha=0.92)
        ax.set_facecolor('#F8F9FA')

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(f'{savedir}/feasible_mip_{prob["id"]}.{ext}', dpi=300)
    plt.close()
    print(f"  Saved: feasible_mip_{prob['id']}")
