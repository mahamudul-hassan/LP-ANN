"""
Matplotlib style and colour palettes for the small-scale benchmark plots.

Importing this module applies the global rcParams (large bold serif fonts,
thick lines, 300-dpi savefig) exactly as in the original script, and exposes
the `PAL` and `DISTINCT_COLORS` palettes used throughout the plotting modules.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family'       : 'serif',
    'font.size'         : 13,
    'font.weight'       : 'bold',
    'axes.titlesize'    : 15,
    'axes.titleweight'  : 'bold',
    'axes.labelsize'    : 14,
    'axes.labelweight'  : 'bold',
    'xtick.labelsize'   : 13,
    'ytick.labelsize'   : 13,
    'xtick.major.width' : 1.6,
    'ytick.major.width' : 1.6,
    'legend.fontsize'   : 12,
    'legend.framealpha' : 0.93,
    'legend.edgecolor'  : '#333333',
    'savefig.dpi'       : 300,
    'savefig.bbox'      : 'tight',
    'axes.grid'         : True,
    'grid.alpha'        : 0.35,
    'grid.linestyle'    : '--',
    'axes.spines.top'   : False,
    'axes.spines.right' : False,
    'lines.linewidth'   : 2.8,
})

PAL = {
    'ours'    : '#1B4F72',
    'asl'     : '#C0392B',
    'cp'      : '#E67E22',
    'init'    : '#5DADE2',
    'learn'   : '#27AE60',
    'lp_relax': '#F39C12',
    'xhat'    : '#E74C3C',
    'xopt'    : '#8E44AD',
    'obj'     : '#566573',
    'con_init': '#1A6EA6',
    'con_lrn' : '#1A7A40',
}

DISTINCT_COLORS = [
    '#1B4F72', '#C0392B', '#E67E22', '#27AE60',
    '#8E44AD', '#16A085', '#F39C12', '#2C3E50',
]


def _bold_ticks(ax):
    """Make all tick labels bold and larger (shared plotting helper)."""
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight('bold')
        lbl.set_fontsize(13)
