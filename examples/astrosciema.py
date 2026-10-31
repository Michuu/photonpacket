"""
Resolving two point sources closer than their image width with two-photon interference -
the final analysis of photocorr-astrosciema (``post-analysis-sequence1.py``, 2018).

Photon pairs in the |11> state from two sources separated by ``epsilon`` (in units of the
spot width) are imaged by a camera at four positions.  Coincidences between photons
seen at different outputs ("cross") and at the same pair of outputs ("auto") depend on
epsilon through the two-photon interference; a Poissonian maximum-likelihood fit of the
2-D coincidence maps estimates it.  The scan steps through 5 separations.

Preprocessing (as in the original ``preprocess.py``): frames with more than 5 photons and
the 50 frames after any detection are dropped, frames with at least 2 photons are kept.
It reads 12 GB once and caches the result (``PP_CACHE``, default ``~/.cache/photonpacket``).

Data: ``QOptics/1017 astrosciema/1111 astro1/sekw3-sr*.dat`` (+ ``.xml``).
Run:  python examples/astrosciema.py      (PP_DATA = path of the Exp folder)
"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import xlogy

import photonpacket as pp
from _style import setup, save, need, DATA, SEQ, BLUE, ORANGE, INK, INK2, MUTED

setup()
pp.settings.verbose = 0
src = need(os.path.join(DATA, 'QOptics', '1017 astrosciema', '1111 astro1'))
cache = os.environ.get('PP_CACHE', os.path.expanduser('~/.cache/photonpacket/astrosciema'))
os.makedirs(cache, exist_ok=True)

# --- preprocessing (cached) --------------------------------------------------------------
scan = pp.io.scan(src, 'sekw3')
runs = {}
for sr, path in scan:
    out = os.path.join(cache, 'sekw3-sr%d.npz' % sr)
    if not os.path.exists(out):
        fs = pp.io.read(path)
        fs.delframes(5)
        fs.delsubsequent(50)
        fs[fs.N >= 2].store(out)
    runs[sr] = pp.loadfs(out)
print(scan, '->', sum(f.Nframes for f in runs.values()), 'frames with >= 2 photons')

# --- model of the original analysis (pure |11> state, mode 1) ------------------------------
SIGMA, V = 7.8, 0.92


def u(x, a, sigma):
    return np.exp(-(x - a / 2.0) ** 2 / (4.0 * sigma ** 2)) / (2.0 * np.pi * sigma ** 2) ** 0.25


def precel11(X, eps, r, sigma=SIGMA, V=V):
    """2-D shape of cross (left half) and auto (right half) coincidences."""
    x, y = np.meshgrid(X, X)
    s, a = r * sigma, 2.0 * sigma * eps
    p, m = u(x, a - s, sigma), u(x, -a - s, sigma)
    q, n = u(y, a - s, sigma), u(y, -a - s, sigma)
    out = []
    for sign in (-1, 1):                                    # cross: -V, auto: +V
        c = (0.5 * (p ** 2 * n ** 2 + q ** 2 * m ** 2) + sign * V * p * q * m * n
             + 0.5 * (m ** 2 * q ** 2 + n ** 2 * p ** 2) + sign * V * m * n * p * q
             + 0.5 * (p ** 2 * q ** 2 + q ** 2 * p ** 2) + sign * V * p * q * p * q
             + 0.5 * (m ** 2 * n ** 2 + n ** 2 * m ** 2) + sign * V * m * n * m * n)
        out.append(0.125 * np.abs(c))
    return np.hstack(out)


def hessian(f, x, h=1e-3):
    """numerical Hessian (central differences) - the observed Fisher information of -log L"""
    x = np.asarray(x, float)
    H = np.empty((len(x), len(x)))
    for i in range(len(x)):
        for j in range(len(x)):
            d = np.zeros((4, len(x)))
            d[:, i] += h * np.array([1, 1, -1, -1])
            d[:, j] += h * np.array([1, -1, 1, -1])
            v = [f(x + dd) for dd in d]
            H[i, j] = (v[0] - v[1] - v[2] + v[3]) / (4 * h * h)
    return H


def nll(params, X, samp):
    model = np.abs(precel11(X, *params)) * samp.sum()
    return -np.sum(-model + xlogy(samp, model))


# --- coincidence maps for every scan point --------------------------------------------------
regions = [pp.rect2((10, c), (10, 30)) for c in (92, 261, 363, 531)]
points = []
for k, i in enumerate((3, 8, 13, 18, 23)):
    steps = {(i - d) % 25 for d in range(4)}
    fs = pp.fsconcat([runs[sr] for sr in sorted(runs) if (sr - 30) % 25 in steps])
    arms = [reg.getframeseries(fs, reshape=True) for reg in regions]
    n = np.array([a.N for a in arms])
    keep = (n == 1).any(0) & (n.sum(0) == 2)                # exactly two photons, in different arms
    arms = [a[keep] for a in arms]
    m = lambda a, b: pp.accum.accumcoinc2d(arms[a], arms[b], axis=1).astype(float)
    cross = m(0, 2) + m(0, 3) + m(1, 2) + m(1, 3)
    auto = 2 * (m(0, 1) + m(2, 3))
    samp = np.hstack([cross, auto])
    X = np.arange(cross.shape[0]) - cross.shape[0] // 2
    res = minimize(nll, (0.1, 0.0), args=(X, samp), method='Nelder-Mead', options={'xatol': 1e-6, 'fatol': 1e-6})
    err = np.sqrt(np.linalg.inv(hessian(lambda q: nll(q, X, samp), res.x))[0, 0])
    points.append(dict(expected=(k + 1) / 8.65, eps=abs(res.x[0]), err=err, cross=cross, auto=auto,
                       fit=precel11(X, *res.x) * samp.sum(), n=int(samp.sum())))
    print('separation %d: epsilon = %.3f +- %.3f (set %.3f), %d coincidences'
          % (k, abs(res.x[0]), err, (k + 1) / 8.65, samp.sum()))

# --- figure 1: cross and auto coincidence maps with the fitted model -------------------------
show = (0, 2, 4)
fig, axs = plt.subplots(2, len(show), figsize=(8, 5.2), sharex=True, sharey=True)
w = points[0]['cross'].shape[0]
ext = [-w / 2, w / 2, -w / 2, w / 2]
for col, j in enumerate(show):
    pt = points[j]
    for row, (key, name) in enumerate((('cross', 'cross'), ('auto', 'auto'))):
        ax = axs[row, col]
        data = pt[key]
        fit = pt['fit'][:, :w] if key == 'cross' else pt['fit'][:, w:]
        ax.imshow(data, cmap=SEQ, extent=ext)
        ax.contour(fit, 3, colors=ORANGE, linewidths=0.8, extent=ext, origin='lower')
        ax.grid(False)
        if row == 0:
            ax.set_title('ε = %.2f ± %.2f' % (pt['eps'], pt['err']), fontsize=10)
        if col == 0:
            ax.set_ylabel("%s: x' (px)" % name)
        if row == 1:
            ax.set_xlabel('x (px)')
fig.suptitle('Two-photon coincidences (blue) and fitted model (orange)', x=0.02, ha='left',
             fontsize=11, fontweight='bold')
fig.tight_layout()
save(fig, 'astro_maps.png')

# --- figure 2: estimated versus set separation ------------------------------------------------
fig, ax = plt.subplots(figsize=(5.5, 3.6))
x = np.array([p['expected'] for p in points])
ax.plot([0, 0.7], [0, 0.7], color=MUTED, lw=1, ls='--')
ax.errorbar(x, [p['eps'] for p in points], yerr=[p['err'] for p in points], fmt='o', color=BLUE,
            ms=7, capsize=4)
ax.set_xlabel('set separation ε')
ax.set_ylabel('estimated ε')
ax.set_title('Separation from two-photon coincidences')
ax.set_xlim(0, 0.7)
ax.set_ylim(0, 0.7)
save(fig, 'astro_estimates.png')
