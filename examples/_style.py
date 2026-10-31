"""Shared plotting style for the example scripts (validated categorical order, quiet chrome)."""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

# categorical slots 1-3 (validated all-pairs, light mode): blue, orange, aqua
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, MUTED, GRID, AXIS = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
SURFACE = '#fcfcfb'

# sequential: single blue hue, light -> dark (magnitudes: counts, images)
SEQ = LinearSegmentedColormap.from_list('pp_seq', ['#f3f7fd', '#cde2fb', '#86b6ef', '#3987e5',
                                                   '#1c5cab', '#0d366b'])
# diverging: blue <-> red, neutral gray midpoint (polarity around g2 = 1)
DIV = LinearSegmentedColormap.from_list('pp_div', ['#0d366b', '#3987e5', '#cde2fb', '#f0efec',
                                                   '#f6c7c2', '#e34948', '#8f1d1d'])

OUT = os.path.join(os.path.dirname(__file__), '..', 'doc', 'source', '_static', 'examples')
DATA = os.environ.get('PP_DATA', '/run/user/1000/gvfs/smb-share:server=172.29.0.1,share=data/Exp')


def setup():
    plt.rcParams.update({
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
        'axes.edgecolor': AXIS, 'axes.linewidth': 0.8, 'axes.labelcolor': INK2,
        'axes.titlecolor': INK, 'axes.titlesize': 11, 'axes.titleweight': 'bold',
        'axes.titlelocation': 'left', 'axes.labelsize': 9.5,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
        'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
        'lines.linewidth': 2.0, 'legend.frameon': False, 'legend.fontsize': 8.5,
        'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans',
        'image.origin': 'lower', 'image.interpolation': 'nearest',
    })


def g2norm(vmax):
    """Diverging normalisation centred on g2 = 1."""
    return TwoSlopeNorm(vmin=0, vcenter=1, vmax=max(vmax, 1.5))


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('wrote', os.path.normpath(path))


def need(path):
    """Exit quietly when the lab data share is not available."""
    if not os.path.exists(path):
        raise SystemExit('data not found: %s (set PP_DATA to the Exp folder)' % path)
    return path
