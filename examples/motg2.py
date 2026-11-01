"""
Wavevector-multiplexed quantum memory: Stokes and anti-Stokes photons of a cold-atom
ensemble on a camera - the analysis behind the 2017 paper (repository ``motg2``, figures
made with photocorr ``g2-ebar.py``).

The camera images the far field, so a position is a transverse wavevector.  A write
photon (Stokes, S) and its read partner (anti-Stokes, AS) have opposite wavevectors:
(1) raw S-AS coincidences are anti-correlated, without any background subtraction;
(2) the cross-correlation g2 between small cells of S and AS (one cell ~ one mode) is
large only for coupled modes - the multimode capacity of the memory.

Data: ``QM-old/1703 testy MOTa/15 05/pom{1..5}-sr0.dat`` (+ ``.xml``), ~10^7 frames.
Run:  python examples/motg2.py      (PP_DATA = path of the Exp folder)
"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter

import photonpacket as pp
from _style import setup, save, need, DATA, SEQ, BLUE, ORANGE, INK, INK2, SURFACE

setup()
pp.settings.verbose = 0
folder = need(os.path.join(DATA, 'QM-old', '1703 testy MOTa', '15 05'))
fs = pp.fsconcat([pp.io.read(f) for f in sorted(glob.glob(os.path.join(folder, 'pom*-sr0.dat')))])
fs.delframes(20)                                       # as in the original analysis
print('%d frames, %.3f photons per frame' % (fs.Nframes, fs.mean()))

S_CENTRE, AS_CENTRE = (109, 248), (100, 562)          # (row, column) of the S and AS fields

# --- (1) raw coincidences in large regions: momentum anti-correlation ----------------------
half = (45, 45)
S = pp.rect2(S_CENTRE, half).getframeseries(fs, reshape=True)
AS = pp.rect2(AS_CENTRE, half).getframeseries(fs, reshape=True)
coinc_rows = pp.accum.accumcoinc2d(S, AS, axis=0)       # S row vs AS row, columns summed over
coinc_cols = pp.accum.accumcoinc2d(S, AS, axis=1)       # S column vs AS column
print('%d S-AS coincidences in the large regions' % coinc_cols.sum())

# --- (2) g2 between 5x5 px cells, as in g2-ebar.py --------------------------------------------
# cells slide along the columns; 21 pairs of rows, stepped in opposite directions in S and
# AS (the partners are anti-correlated in the rows), are averaged
n_cells, cell = 100, 5
g2_runs = []
for j in range(21):
    rs, ras = S_CENTRE[0] + 4 * (j - 10), AS_CENTRE[0] - 4 * (j - 10)
    strips = [pp.rect((r - 3, c - n_cells // 2 - 3), (r + 3, c + n_cells // 2 + 3)).getframeseries(fs, reshape=True)
              for r, c in ((rs, S_CENTRE[1]), (ras, AS_CENTRE[1]))]
    coinc, acc, _ = pp.g2map(strips[0], strips[1], binsize=1, col=1)
    box = lambda m: uniform_filter(m.astype(float), cell, mode='constant')[3:3 + n_cells, 3:3 + n_cells]
    with np.errstate(invalid='ignore', divide='ignore'):
        g2_runs.append(box(coinc) / box(acc))
g2_runs = np.array(g2_runs)
g2 = np.nanmean(g2_runs, axis=0)
# along the columns the partners sit at the same cell (the imaging mirrors one field)
diag = np.diag(g2)
off = g2[np.abs(np.subtract.outer(np.arange(n_cells), np.arange(n_cells))) > 15]
print('g2 between coupled cells: mean %.0f (max %.0f); cells > 15 px apart: mean %.2f'
      % (np.nanmean(diag), np.nanmax(diag), np.nanmean(off)))

# --- figure 1: the two fields --------------------------------------------------------------------
img = fs.accumframes()
fig, ax = plt.subplots(figsize=(7.5, 2.6))
ax.imshow(img, cmap=SEQ, vmax=np.percentile(img, 99.8), aspect='auto')
for (r, c), col, name in ((S_CENTRE, ORANGE, 'Stokes (write)'), (AS_CENTRE, INK, 'anti-Stokes (read)')):
    ax.add_patch(plt.Rectangle((c - half[1], r - half[0]), 2 * half[1], 2 * half[0], fill=False,
                               ec=col, lw=1.5))
    ax.text(c, r + half[0] + 6, name, ha='center', va='bottom', color=INK, fontsize=8.5,
            bbox=dict(fc=SURFACE, ec='none', alpha=0.85, pad=1.5))
ax.set_xlabel('column (px)')
ax.set_ylabel('row (px)')
ax.set_title('Accumulated photons, %.1e frames' % fs.Nframes)
ax.grid(False)
save(fig, 'motg2_image.png')

# --- figure 2: raw coincidences --------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.5))
for ax, m, lab in ((axs[0], coinc_cols, 'column'), (axs[1], coinc_rows, 'row')):
    im = ax.imshow(m, cmap=SEQ)
    ax.set_xlabel('anti-Stokes %s (px)' % lab)
    ax.set_ylabel('Stokes %s (px)' % lab)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8).set_label('coincidences', color=INK2)
fig.suptitle('Stokes-anti-Stokes coincidences, no background subtracted', x=0.02, ha='left',
             fontsize=11, fontweight='bold')
fig.tight_layout()
save(fig, 'motg2_coincidences.png')

# --- figure 3: mode-resolved g2 -----------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.4), gridspec_kw={'width_ratios': [1, 1.25]})
ext = [-n_cells / 2, n_cells / 2, -n_cells / 2, n_cells / 2]
im = axs[0].imshow(np.log10(np.clip(g2, 1, None)), cmap=SEQ, extent=ext, vmin=0)
axs[0].set_xlabel('anti-Stokes cell (px)')
axs[0].set_ylabel('Stokes cell (px)')
axs[0].set_title('$g^{(2)}$ between cells', fontsize=10)
axs[0].grid(False)
cb = fig.colorbar(im, ax=axs[0], shrink=0.85)
cb.set_ticks([0, 1, 2])
cb.set_ticklabels(['1', '10', '100'])
cb.set_label('$g^{(2)}$', color=INK2)
x = np.arange(n_cells) - n_cells / 2
lo, hi = np.nanpercentile(g2_runs[:, np.arange(n_cells), np.arange(n_cells)], [16, 84], axis=0)
axs[1].fill_between(x, lo, hi, color=BLUE, alpha=0.2, lw=0)
axs[1].plot(x, diag, color=BLUE)
axs[1].axhline(1, color=INK2, lw=1, ls='--')
axs[1].set_yscale('log')
axs[1].set_xlabel('cell position (px), Stokes = anti-Stokes')
axs[1].set_ylabel('$g^{(2)}$ of coupled cells')
axs[1].set_title('Coupled cells (band: spread of 21 row pairs)', fontsize=10)
fig.tight_layout()
save(fig, 'motg2_g2.png')
