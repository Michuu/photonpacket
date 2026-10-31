"""
EPR correlations of photon pairs on a camera - the final analysis of the 2017 EPR
experiment (photocorr ``epr-final.py``), reproduced with photonpacket.

Near field (nf) photon pairs are correlated in position, far field (ff) pairs are
anti-correlated in momentum.  Two circular regions select the two arms, the second
arm is corrected for magnification/rotation, frames with exactly one photon per arm
are kept, and the coincidences are histogrammed in sum / difference coordinates
together with the accidental background.

Data: ``QM-old/1707 EPR MOT/19 09/{nf1,ff1}-sr0.dat`` (+ ``.xml``).
Run:  python examples/epr_camera.py      (PP_DATA = path of the Exp folder)
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import photonpacket as pp
from _style import setup, save, need, DATA, SEQ, BLUE, ORANGE, INK2

setup()
pp.settings.verbose = 0
folder = need(os.path.join(DATA, 'QM-old', '1707 EPR MOT', '19 09'))

fields = {
    # name: (file, region centres, compensation transforms of arm 2, signs)
    'near field': ('nf1-sr0.dat', [(100, 255), (100, 965)],
                   [(1.05, 0, 0, 1.26, 0, 0), (np.cos(.015), np.sin(.015), -np.sin(.015), np.cos(.015), 0, 0)],
                   (-1, 1)),
    'far field': ('ff1-sr0.dat', [(100, 190), (100, 825)], [(1.0, 0, 0, 0.84, 0, 0)], (1, -1)),
}

results = {}
for name, (fn, centres, transforms, signs) in fields.items():
    fs = pp.io.read(os.path.join(folder, fn))
    arms = [pp.circle(100, c).getframeseries(fs, reshape=True) for c in centres]
    for t in transforms:
        arms[1].transform(t)
    one = (arms[0].N == 1) & (arms[1].N == 1)              # exactly one photon in each arm
    a, b = arms[0][one], arms[1][one]
    coinc = pp.accum.coinchist(a, b, signs)
    acc = pp.accum.acchist(a.accumframes(), b.accumframes(), signs, Nframes=a.Nframes)
    results[name] = dict(fs=fs, centres=centres, coinc=coinc, acc=acc, n=int(one.sum()))
    print('%s: %d frames, %d with one photon per arm' % (name, fs.Nframes, one.sum()))

# --- figure 1: accumulated image with the two regions ---------------------------
fig, axs = plt.subplots(2, 1, figsize=(8, 3.6), sharex=True)
for ax, (name, r) in zip(axs, results.items()):
    img = r['fs'].accumframes()
    ax.imshow(img, cmap=SEQ, aspect='auto', vmax=np.percentile(img, 99.5))
    for c, col in zip(r['centres'], (BLUE, ORANGE)):
        t = np.linspace(0, 2 * np.pi, 100)
        ax.plot(c[1] + 100 * np.sin(t), c[0] + 100 * np.cos(t), color=col, lw=1.5)
    ax.set_title('%s - accumulated photons, %d frames' % (name, r['fs'].Nframes))
    ax.set_ylabel('y (px)')
    ax.grid(False)
axs[1].set_xlabel('x (px)')
fig.tight_layout()
save(fig, 'epr_images.png')

# --- figure 2: coincidences minus accidentals in sum / difference coordinates ----
fig, axs = plt.subplots(1, 2, figsize=(8, 3.8))
labels = {'near field': ('$y_1 - y_2$', '$x_1 + x_2$'), 'far field': ('$y_1 + y_2$', '$x_1 - x_2$')}
for ax, (name, r) in zip(axs, results.items()):
    net = r['coinc'] - r['acc']
    cy, cx = np.unravel_index(np.argmax(net), net.shape)
    win = net[max(cy - 40, 0):cy + 41, max(cx - 40, 0):cx + 41]
    im = ax.imshow(win, cmap=SEQ, vmin=0, extent=[-40.5, 40.5, -40.5, 40.5])
    ax.set_title(name)
    ax.set_xlabel(labels[name][1] + ' (px, centred)')
    ax.set_ylabel(labels[name][0] + ' (px, centred)')
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label('coincidences - accidentals', color=INK2)
fig.suptitle('Photon-pair correlations: position (NF) and momentum anti-correlation (FF)',
             x=0.02, ha='left', fontsize=11, fontweight='bold')
fig.tight_layout()
save(fig, 'epr_correlations.png')
