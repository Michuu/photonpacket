"""
Where are the correlated photons? A g2 map of write and read photons from a cold-atom
memory - the pre-EPR analysis of the first photocorr repository (``g2map_mot.py``,
``histogram_mot.py``, April-May 2017).

Write (Stokes) and read (anti-Stokes) photons from a magneto-optical trap are imaged on
one camera.  Fixing a small reference region on the write photons, the cross-correlation
g2 with a disc scanned over the read photons reveals the partner mode.  The original
script computed one region selection per scanned position (2500 of them, in a process
pool); :func:`photonpacket.g2_region_map` does the whole frame in one pass.

All metadata of this early file is in its name (``-fs250x450-nf1000k-tw10.00u-...``).

Data: ``QM-old/1703 testy MOTa/11 04/pom1-{maloFotonow,wiecejFotonow}-...-sr0.dat``
(few and more photons per frame).
Run:  python examples/mot_g2map.py      (PP_DATA = path of the Exp folder)
"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np

import photonpacket as pp
from _style import setup, save, need, DATA, SEQ, DIV, BLUE, ORANGE, INK, INK2, MUTED, g2norm

setup()
pp.settings.verbose = 0
folder = need(os.path.join(DATA, 'QM-old', '1703 testy MOTa', '11 04'))
write = pp.circle(5, (150, 92))                    # reference region on the write photons
read = pp.circle(5, (165, 380))                    # the read region of the original analysis

runs = {}
for label, key in (('few photons', 'maloFotonow'), ('more photons', 'wiecejFotonow')):
    fs = pp.io.read(glob.glob(os.path.join(folder, 'pom1-%s-*-sr0.dat' % key))[0])
    w, r = write.getframeseries(fs), read.getframeseries(fs)
    runs[label] = dict(fs=fs, w=w, r=r, g2=pp.stat2d.g2(w, r, uncert=True))
    md = fs.metadata
    print('%s: %d frames (file name says nf=%d), %.2f photons/frame, g2(write, read) = %s' % (
        label, fs.Nframes, md.nframes, fs.mean(), runs[label]['g2']))

# the map needs statistics: use the high-flux run (hundreds of write-read coincidences)
fs = runs['more photons']['fs']
g2, mean = pp.g2_region_map(fs, write, radius=5, min_mean=5e-4)
zoom = (slice(135, 196), slice(345, 416))
peak = np.unravel_index(np.nanargmax(g2[zoom]), g2[zoom].shape)
peak = (peak[0] + zoom[0].start, peak[1] + zoom[1].start)
print('map: maximum g2 %.2f at %s, map at the read region %.2f' % (np.nanmax(g2[zoom]), peak, g2[165, 380]))


def circle(ax, c, rad, col, **kw):
    t = np.linspace(0, 2 * np.pi, 80)
    ax.plot(c[1] + rad * np.sin(t), c[0] + rad * np.cos(t), color=col, lw=1.8, **kw)


# --- figure 1: accumulated photons with the two regions ---------------------------------
img = fs.accumframes()
fig, ax = plt.subplots(figsize=(7.5, 4.0))
ax.imshow(img, cmap=SEQ, vmax=np.percentile(img, 99.7))
circle(ax, (150, 92), 5, ORANGE)
circle(ax, (165, 380), 5, INK)
ax.annotate('write reference', (92, 150), xytext=(200, 225), color=INK2, fontsize=8.5,
            arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
ax.annotate('read', (380, 165), xytext=(250, 200), color=INK2, fontsize=8.5,
            arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
ax.set_xlabel('x (px)')
ax.set_ylabel('y (px)')
ax.set_title('Write (left) and read (right) photons, %d frames' % fs.Nframes)
ax.grid(False)
save(fig, 'mot_image.png')

# --- figure 2: g2 with the write reference, whole frame and around the read region ------
norm = g2norm(2.2)
fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.6), gridspec_kw={'width_ratios': [1.6, 1]})
im = axs[0].imshow(g2, cmap=DIV, norm=norm)
circle(axs[0], (150, 92), 5, ORANGE)
axs[0].set_title('g2 with the write reference')
axs[1].imshow(g2[zoom], cmap=DIV, norm=norm,
              extent=[zoom[1].start - .5, zoom[1].stop - .5, zoom[0].start - .5, zoom[0].stop - .5])
circle(axs[1], (165, 380), 5, INK, ls='--')
axs[1].set_title('around the read region')
for ax in axs:
    ax.set_xlabel('x (px)')
    ax.grid(False)
axs[0].set_ylabel('y (px)')
cb = fig.colorbar(im, ax=axs, shrink=0.85, extend='max')
cb.set_label('$g^{(2)}$ (1 = uncorrelated)', color=INK2)
save(fig, 'mot_g2map.png')

# --- figure 3: joint photon numbers (few photons) and g2 of both runs -----------------------
fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.5), gridspec_kw={'width_ratios': [1, 1.1]})
few = runs['few photons']
p = pp.hist2d.fromfs(few['w'], few['r']).gethist(normed=True)[:3, :3]
ax = axs[0]
ax.imshow(np.log10(np.maximum(p, 1e-9)), cmap=SEQ, vmin=-7, vmax=0)
for (i, j), v in np.ndenumerate(p):
    ax.text(j, i, '%.1e' % v if v else '0', ha='center', va='center', fontsize=8.5,
            color='white' if v > 1e-2 else INK2)
ax.set_xticks(range(3))
ax.set_yticks(range(3))
ax.set_xlabel('read photons $n_r$')
ax.set_ylabel('write photons $n_w$')
ax.set_title('Joint photon numbers (few photons)', fontsize=10)
ax.grid(False)
ax = axs[1]
labels = list(runs)
vals = [runs[k]['g2'] for k in labels]
ax.errorbar(range(2), [v.n for v in vals], yerr=[v.s for v in vals], fmt='o', color=BLUE, ms=7, capsize=4)
for x, v in enumerate(vals):
    ax.annotate('%.2f ± %.2f' % (v.n, v.s), (x, v.n), xytext=(10, 0), textcoords='offset points',
                va='center', color=INK2, fontsize=8.5)
ax.axhline(1, color=MUTED, lw=1, ls='--')
ax.set_xticks(range(2))
ax.set_xticklabels(['%s\n%.2f photons/frame' % (k, runs[k]['fs'].mean()) for k in labels])
ax.set_xlim(-0.5, 1.9)
ax.set_ylim(0, None)
ax.set_ylabel('$g^{(2)}_{wr}$')
ax.set_title('Write-read correlation vs photon flux', fontsize=10)
ax.grid(axis='x', visible=False)
fig.tight_layout()
save(fig, 'mot_joint.png')
