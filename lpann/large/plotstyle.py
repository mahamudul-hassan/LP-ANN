"""
Matplotlib style and palette for the large-scale benchmark plots
(lighter serif fonts, thinner lines) — matches the original `Model_large.py`.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family'      : 'serif',
    'font.size'        : 11,
    'axes.titlesize'   : 13,
    'axes.titleweight' : 'bold',
    'axes.labelsize'   : 12,
    'xtick.labelsize'  : 10,
    'ytick.labelsize'  : 10,
    'legend.fontsize'  : 9.5,
    'legend.framealpha': 0.9,
    'savefig.dpi'      : 300,
    'savefig.bbox'     : 'tight',
    'axes.grid'        : True,
    'grid.alpha'       : 0.3,
    'grid.linestyle'   : '--',
    'axes.spines.top'  : False,
    'axes.spines.right': False,
    'lines.linewidth'  : 1.8,
})

PAL = {
    'ours'    : '#1B4F72',
    'asl'     : '#C0392B',
    'cp'      : '#D35400',
    'init'    : '#AED6F1',
    'learn'   : '#A9DFBF',
    'lp_relax': '#FAD7A0',
    'xhat'    : '#E74C3C',
    'xopt'    : '#8E44AD',
    'obj'     : '#7F8C8D',
    'con_init': '#2E86C1',
    'con_lrn' : '#1E8449',
}
