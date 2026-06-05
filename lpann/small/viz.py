"""
2D feasible-region visualisations (Section 10) for the LP01 / IP01 / MIP01
problems: initial region (b0) versus learned region (b*), objective
contours, the target x_hat, and an embedded math-formulation box.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon as MplPolygon
from scipy.spatial import ConvexHull

from .plotstyle import PAL, _bold_ticks
from .solver import solve_mip, _round_integer_vars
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


def _obj_contours(ax, c, xlim, ylim, n=6, alpha=0.45):
    # UPDATED: slightly thicker, more visible contours
    x1g, x2g = np.meshgrid(np.linspace(*xlim, 200), np.linspace(*ylim, 200))
    Z = c[0] * x1g + c[1] * x2g
    ax.contour(x1g, x2g, Z, levels=n, colors=PAL['obj'],
               linewidths=1.0, alpha=alpha, linestyles='--')


def _add_polygon(ax, verts, facecolor, edgecolor, alpha=0.55, lw=2.5, zorder=2):
    # UPDATED: default alpha raised from 0.45 → 0.55, lw from 2.0 → 2.5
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
    # UPDATED: linewidth raised to 2.2
    x1v = np.linspace(0, xlim[1] * 1.1, 300)
    for k, (row, rhs) in enumerate(zip(A, b)):
        a1, a2 = row[0], row[1]
        lbl = f'$C_{k+1}$: {a1:.1f}$x_1$+{a2:.1f}$x_2\\leq${rhs:.1f}'
        if a2 > 1e-6:
            x2v  = (rhs - a1 * x1v) / a2
            mask = (x2v >= -0.1) & (x2v <= ylim[1] * 1.1)
            ax.plot(x1v[mask], x2v[mask], color=color,
                    linewidth=2.2, linestyle=ls, alpha=0.92,
                    label=lbl, zorder=3)
        elif a1 > 1e-6:
            ax.axvline(rhs / a1, color=color, linewidth=2.2,
                       linestyle=ls, alpha=0.92, label=lbl, zorder=3)


# ── Helper: apply bold ticks to an axes ──────────────────────────────────────
# ── LP 2D plot ────────────────────────────────────────────────────────────────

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

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), sharey=True)
    fig.suptitle(
        f'LP Feasible Region Evolution — {prob["name"]} ({prob["id"]})\n'
        r'$\mathbf{b}_0$ (initial, loose) $\longrightarrow$ '
        r'$\mathbf{b}^*$ (learned, tight)',
        fontsize=15, fontweight='bold')

    # UPDATED: init uses medium blue fill/edge; learned uses medium green
    for ax, b_use, title, fill, edge, ls, xo_show, txt in zip(
            axes, [b0, bs],
            [r'Initial Region ($\mathbf{b}_0 = 1.4\,A\hat{\mathbf{x}}$)',
             r'Learned Region ($\mathbf{b}^*$)'],
            [PAL['init'], PAL['learn']],          # darker fills
            [PAL['con_init'], PAL['con_lrn']],
            ['--', '-'],
            [xo_init, xo_lrn],
            [txt_init, txt_lrn]):

        verts = _feasible_verts_2d(A, b_use)
        _add_polygon(ax, verts, fill, edge, alpha=0.55)    # UPDATED: alpha=0.55
        _draw_constraint_lines(ax, A, b_use, xlim, ylim, edge, ls)
        _obj_contours(ax, cs, xlim, ylim)

        ax.scatter(*xh, s=260, c=PAL['xhat'], marker='*', zorder=10,
                   edgecolors='white', linewidths=1.0,
                   label=r'$\hat{\mathbf{x}}$ (target)')
        if xo_show is not None and not np.allclose(xo_show, xh, atol=0.5):
            ax.scatter(*xo_show[:2], s=150, c=PAL['xopt'], marker='D',
                       zorder=9, edgecolors='white', linewidths=1.0,
                       label=r'$\mathbf{x}^*$ (competitor)')

        _add_math_box(ax, txt, loc='lower right', fontsize=9.5)
        ax.set_xlim(*xlim);  ax.set_ylim(*ylim)
        # UPDATED: bold axis labels
        ax.set_xlabel('$x_1$', fontsize=14, fontweight='bold')
        ax.set_ylabel('$x_2$', fontsize=14, fontweight='bold')
        ax.set_title(title, fontsize=13, fontweight='bold', pad=7)
        leg = ax.legend(fontsize=12, loc='upper right', framealpha=0.93)
        for text in leg.get_texts():
            text.set_fontweight('bold')
        ax.set_facecolor('#F0F4F8')   # UPDATED: slightly darker background
        _bold_ticks(ax)

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(f'{savedir}/feasible_lp_{prob["id"]}.{ext}', dpi=300)
    plt.close()
    print(f"  Saved: feasible_lp_{prob['id']}")


# ── IP 2D plot ────────────────────────────────────────────────────────────────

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
                if (A @ xv <= b_use + 1e-6).all():
                    pts.append([x1, x2])
        return np.array(pts) if pts else np.empty((0, 2))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), sharey=True)
    fig.suptitle(
        f'IP Integer Feasible Region Evolution — {prob["name"]} ({prob["id"]})\n'
        r'$\mathbf{b}_0$ (initial) $\longrightarrow$ $\mathbf{b}^*$ (learned)',
        fontsize=15, fontweight='bold')

    for ax, b_use, title, fill, edge, is_init, txt in zip(
            axes, [b0, bs],
            [r'Initial ($\mathbf{b}_0$): feasible integer points',
             r'Learned ($\mathbf{b}^*$): tightened region'],
            [PAL['init'], PAL['learn']],
            [PAL['con_init'], PAL['con_lrn']],
            [True, False],
            [txt_init, txt_lrn]):

        verts = _feasible_verts_2d(A, b_use)
        _add_polygon(ax, verts, fill, edge, alpha=0.30)   # UPDATED: raised alpha

        pts = _int_pts(b_use)
        if pts.shape[0] > 0:
            ax.scatter(pts[:, 0], pts[:, 1], s=90, c=fill,
                       edgecolors=edge, linewidths=1.2, zorder=5,
                       label='Feasible integer points', alpha=0.92)

        _obj_contours(ax, cs, xlim, ylim)
        ax.scatter(*xh, s=260, c=PAL['xhat'], marker='*', zorder=10,
                   edgecolors='white', linewidths=1.0,
                   label=r'$\hat{\mathbf{x}}$ (target)')
        if is_init and xo_init is not None and not np.allclose(xo_init, xh, atol=0.5):
            xo_r = _round_integer_vars(xo_init, prob['var_types'])
            ax.scatter(*xo_r[:2], s=160, c=PAL['xopt'], marker='D',
                       zorder=9, edgecolors='white', linewidths=1.0,
                       label=r'$\mathbf{x}^*$ (competitor, $\mathbf{b}_0$)')

        _add_math_box(ax, txt, loc='lower right', fontsize=9.5)
        ax.set_xlim(-0.5, x1m + 0.5);  ax.set_ylim(-0.5, x2m + 0.5)
        ax.set_xlabel('$x_1$ (integer)', fontsize=14, fontweight='bold')
        ax.set_ylabel('$x_2$ (integer)', fontsize=14, fontweight='bold')
        ax.set_title(title, fontsize=13, fontweight='bold', pad=7)
        ax.set_xticks(range(x1m + 1));  ax.set_yticks(range(x2m + 1))
        leg = ax.legend(fontsize=12, loc='upper right', framealpha=0.93)
        for text in leg.get_texts():
            text.set_fontweight('bold')
        ax.set_facecolor('#F0F4F8')
        _bold_ticks(ax)

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(f'{savedir}/feasible_ip_{prob["id"]}.{ext}', dpi=300)
    plt.close()
    print(f"  Saved: feasible_ip_{prob['id']}")


# ── MIP 2D plot ───────────────────────────────────────────────────────────────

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
            for j in range(len(b_use)):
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

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6), sharey=True)
    fig.suptitle(
        f'MIP Feasible Region Evolution — {prob["name"]} ({prob["id"]})\n'
        r'$x_1$: continuous, $x_2$: integer  |  '
        r'Light shade = LP relaxation,  Strips = MIP feasible set  |  '
        r'$\mathbf{b}_0 \longrightarrow \mathbf{b}^*$',
        fontsize=13, fontweight='bold')

    # UPDATED: more saturated LP relax fills
    for ax, b_use, title, fill_mip, edge_mip, fill_lp, is_init, txt in zip(
            axes, [b0, bs],
            [r'Initial ($\mathbf{b}_0$): LP relax + MIP strips',
             r'Learned ($\mathbf{b}^*$): tightened LP + MIP'],
            [PAL['init'], PAL['learn']],
            [PAL['con_init'], PAL['con_lrn']],
            ['#AED6F1', '#A9DFBF'],   # UPDATED: noticeably darker LP relax fills
            [True, False],
            [txt_init, txt_lrn]):

        # Layer 1: LP relaxation
        lp_verts = _feasible_verts_2d(A, b_use)
        _add_polygon(ax, lp_verts, fill_lp, edge_mip,
                     alpha=0.40, lw=1.6, zorder=1)  # UPDATED: alpha 0.25→0.40

        # Layer 2: MIP feasible strips
        slices = _mip_strips(b_use)
        for x2, (lo, hi) in slices.items():
            ax.add_patch(plt.Rectangle(
                (lo, x2 - 0.32), hi - lo, 0.64,
                facecolor=fill_mip, edgecolor=edge_mip,
                alpha=0.72, linewidth=1.6, zorder=3))   # UPDATED: alpha 0.62→0.72
            ax.plot([lo, hi], [x2, x2], color=edge_mip,
                    linewidth=2.6, alpha=0.95, zorder=4) # UPDATED: thicker

        _draw_constraint_lines(ax, A, b_use, xlim, ylim, edge_mip,
                               ls='--' if is_init else '-')
        _obj_contours(ax, cs, xlim, ylim, n=7)

        ax.scatter(xh[0], xh[1], s=260, c=PAL['xhat'], marker='*',
                   zorder=10, edgecolors='white', linewidths=1.0,
                   label=r'$\hat{\mathbf{x}}$ (target)')
        if is_init and xo_init is not None and not np.allclose(xo_init, xh, atol=0.5):
            xo_r = _round_integer_vars(xo_init, prob['var_types'])
            ax.scatter(xo_r[0], xo_r[1], s=160, c=PAL['xopt'],
                       marker='D', zorder=9, edgecolors='white', linewidths=1.0,
                       label=r'$\mathbf{x}^*$ (competitor, $\mathbf{b}_0$)')

        lp_patch  = mpatches.Patch(facecolor=fill_lp,  edgecolor=edge_mip,
                                    alpha=0.65, label='LP relax. region')
        mip_patch = mpatches.Patch(facecolor=fill_mip, edgecolor=edge_mip,
                                    alpha=0.85, label='MIP feasible strips')
        _add_math_box(ax, txt, loc='lower right', fontsize=9.5)

        ax.set_xlim(*xlim);  ax.set_ylim(*ylim)
        ax.set_xlabel('$x_1$ (continuous)', fontsize=14, fontweight='bold')
        ax.set_ylabel('$x_2$ (integer)',     fontsize=14, fontweight='bold')
        ax.set_yticks(x2_vals)
        ax.set_title(title, fontsize=13, fontweight='bold', pad=7)
        handles, labels = ax.get_legend_handles_labels()
        handles += [lp_patch, mip_patch]
        labels  += ['LP relax. region', 'MIP feasible strips']
        leg = ax.legend(handles, labels, fontsize=11, loc='upper right', framealpha=0.93)
        for text in leg.get_texts():
            text.set_fontweight('bold')
        ax.set_facecolor('#F0F4F8')
        _bold_ticks(ax)

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(f'{savedir}/feasible_mip_{prob["id"]}.{ext}', dpi=300)
    plt.close()
    print(f"  Saved: feasible_mip_{prob['id']}")
