"""
Photonpacket quickstart on synthetic data (no files needed).

Run:  python examples/quickstart.py
"""
import numpy as np
import photonpacket as pp

rng = np.random.default_rng(0)

# ---- camera-style frames: a thermal-like source seen on two detectors ----
nframes = 20000
common = rng.exponential(0.5, nframes)                      # shared intensity fluctuation
N1, N2 = rng.poisson(common), rng.poisson(common)

def frames_from_counts(N, shape=(16, 16)):
    idxs = np.r_[0, np.cumsum(N)]
    photons = np.stack([rng.integers(0, s, idxs[-1]) for s in shape], 1).astype(np.uint16)
    return pp.frameseries(photons, idxs, shape)

a, b = frames_from_counts(N1), frames_from_counts(N2)
print('mean photons/frame: %.3f   g2 = %.3f   modes = %.2f' % (a.mean(), a.g2(), a.thmodes()))
print('cross g2 = %.3f   Mandel Q = %.3f' % (pp.stat2d.g2(a, b), pp.stat1d.qmandel(a)))

# n-fold coincidences: ordered pairs and triples of distinct photons in one frame
print('pairs: %d   triples: %d' % (pp.count_coincn(a, a), pp.count_coincn(a, a, a)))

# ---- time tags: two channels with correlated pairs 1 ns apart -----------
tick = 1e-12
T = 0.05
t1 = np.sort(rng.integers(0, int(T / tick), 10000)).astype(np.uint64)
t2 = np.sort(np.r_[rng.integers(0, int(T / tick), 10000), t1[::5] + 1000]).astype(np.uint64)
tau, g2, counts = pp.g2_delay(t1, t2, tau_max=20e-9, binwidth=1e-9, tick=tick)
print('g2(tau) peak at tau = %.1f ns, height %.1f' % (tau[g2.argmax()] * 1e9, g2.max()))

tags = pp.timetags.from_stamps(t1, period=int(1e-3 / tick), tick=tick)    # 1 ms frames
print(tags, '- mean %.1f tags/frame' % tags.mean())
