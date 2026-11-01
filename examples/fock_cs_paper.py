"""
Optomechanical memory with single-photon detectors: high- and low-rate experiments of the
Cauchy-Schwarz paper (``photocorr-fock/cs-paper``, results in ``fock-cs-plots``).

Two time taggers record the detector ("mitochondria") and the shutter, write triggers and
PPS ("dragons"); their drifting 1 GHz clocks are put on one axis with the PPS inputs.
Every write trigger during an open shutter starts a frame.  Photon numbers in a write and
a read window give the cross-correlation g2, the autocorrelations and the Cauchy-Schwarz
ratio R = g2_wr^2 / (g2_ww g2_rr); R > 1 is impossible for classical light.

* high rate (``04/high-probability-write``): many photons, strongly correlated, R < 1;
* low rate (``05/cauchy5b-d``): few photons in windows optimised for R, R > 1.

As in the original, tag times are counted in 100 ns units.  All photon and coincidence
counts and the correlation values equal the published ones (``fock-cs-plots/*.txt``).

Data: ``CPH/spcm/04`` and ``CPH/spcm/05``.
Run:  python examples/fock_cs_paper.py      (PP_DATA = path of the Exp folder)
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import photonpacket as pp
from _style import setup, save, need, DATA, BLUE, ORANGE, INK, INK2, MUTED

setup()
root = need(os.path.join(DATA, 'CPH', 'spcm'))


def frames(folder, prefix, length_us):
    """Shutter-gated frames after each write trigger, tag times in 100 ns units."""
    read = lambda name: pp.io.read(os.path.join(root, folder, '%s_%s.h5' % (prefix, name)),
                                   edge=('rise', 'fall'))
    photons, events = pp.io.sync_pps(read('mitochondria'), read('dragons'), pps=(3, 'rise'))
    start, stop = pp.timecorr.on_periods(events[0, 'rise'].absolute(), events[0, 'fall'].absolute())
    trig = events[1, 'rise'].absolute()
    trig = trig[pp.timecorr.inside(trig, start, stop)]
    fr = pp.timetags.from_windows(photons[0, 'rise'].absolute(), trig, trig + length_us * 1000, tick=1e-9)
    return pp.timetags(fr.photons // 100, fr.idxs, shape=length_us * 10, tick=1e-7)


experiments = {
    'high rate': dict(fs=frames('04', 'high-probability-write', 2000), write=(7000, 9000), read=(9000, 11000)),
    'low rate': dict(fs=pp.fsconcat([frames('05', p, 2000) for p in ('cauchy5b', 'cauchy5c', 'cauchy5d')]),
                     write=(5197, 5790), read=(5849, 6460)),
}
for name, e in experiments.items():
    w, r = pp.line(*e['write']).getframeseries(e['fs']), pp.line(*e['read']).getframeseries(e['fs'])
    e.update(w=w, r=r, g2_wr=pp.stat2d.g2(w, r, uncert=True), g2_ww=pp.stat1d.g2(w, uncert=True),
             g2_rr=pp.stat1d.g2(r, uncert=True), R=pp.stat2d.R2(w, r, uncert=True))
    print('%s: %d frames; write %d, read %d photons, %d coincidences; g2_wr %s, g2_ww %s, g2_rr %s, R %s'
          % (name, e['fs'].Nframes, w.N.sum(), r.N.sum(), (w.N * r.N).sum(),
             e['g2_wr'], e['g2_ww'], e['g2_rr'], e['R']))

# --- the window search of the low-rate analysis: R for 20000 window choices -------------------
low = experiments['low rate']['fs']
frame_of = np.repeat(np.arange(low.Nframes), low.N)
t = low.photons[:, 0].astype(np.int64)
near = np.unique(frame_of[(t > 5000) & (t < 6800)])          # R is a ratio of moments: frames
key = frame_of * 100000 + t                                   # without photons nearby drop out


def counts(b, e):
    """photons with b < t < e in each of the frames `near`"""
    return (np.searchsorted(key, near * 100000 + e, 'left')
            - np.searchsorted(key, near * 100000 + b, 'right')).astype(float)


W = {(b, e): counts(b, e) for b in range(5100, 5300, 20) for e in range(5650, 5850, 20)}
Rd = {(b, e): counts(b, e) for b in range(5850, 6050, 20) for e in range(6300, 6700, 20)}
fw = {k: (n * (n - 1)).sum() for k, n in W.items()}
fr = {k: (n * (n - 1)).sum() for k, n in Rd.items()}
R_grid = np.array([(nw * nr).sum() ** 2 / (fw[kw] * fr[kr])
                   for kw, nw in W.items() for kr, nr in Rd.items()])
print('window search: %d choices, R from %.2f to %.2f, median %.2f, %.0f%% above 1'
      % (len(R_grid), R_grid.min(), R_grid.max(), np.median(R_grid), 100 * (R_grid > 1).mean()))

# --- figure 1: count rate in the frame, with the windows ---------------------------------------
fig, axs = plt.subplots(2, 1, figsize=(7.5, 4.4), sharex=True)
for ax, (name, e) in zip(axs, experiments.items()):
    B = 20                                                                   # 2 us bins
    h = e['fs'].histogram(B)
    tt = np.arange(len(h)) * B / 10
    for (a, b), col, lab in ((e['write'], BLUE, 'write'), (e['read'], ORANGE, 'read')):
        ax.axvspan(a / 10, b / 10, color=col, alpha=0.15, lw=0)
        ax.text((a + b) / 20, 0.95, lab, transform=ax.get_xaxis_transform(), ha='center', va='top',
                color=INK2, fontsize=8.5)
    ax.semilogy(tt, h / e['fs'].Nframes / (B * 1e-7), color=INK, lw=1.2)
    ax.set_title(name, fontsize=9.5, color=INK2)
    ax.set_ylabel('count rate (1/s)')
axs[1].set_xlabel('time after write trigger (µs)')
axs[1].set_xlim(400, 1200)
fig.suptitle('Detector count rate and analysis windows', x=0.02, ha='left', fontsize=11, fontweight='bold')
fig.tight_layout()
save(fig, 'fock_rate.png')

# --- figure 2: correlation functions of both experiments -----------------------------------------
rows = [('$g^{(2)}_{ww}$ write auto', 'g2_ww'), ('$g^{(2)}_{rr}$ read auto', 'g2_rr'),
        ('$g^{(2)}_{wr}$ cross', 'g2_wr'), ('$R$ Cauchy-Schwarz', 'R')]
fig, ax = plt.subplots(figsize=(7.5, 3.0))
y = np.arange(len(rows))[::-1]
for (name, e), col, dy in zip(experiments.items(), (BLUE, ORANGE), (0.13, -0.13)):
    v = [e[k] for _, k in rows]
    ax.errorbar([x.n for x in v], y + dy, xerr=[x.s for x in v], fmt='o', color=col, ms=6, capsize=3,
                label=name)
    for yi, x in zip(y + dy, v):
        ax.annotate('%.2f ± %.2f' % (x.n, x.s), (x.n + x.s, yi), xytext=(5, 0), textcoords='offset points',
                    va='center', color=INK2, fontsize=8)
ax.axvline(1, color=MUTED, lw=1, ls='--')
ax.set_yticks(y)
ax.set_yticklabels([n for n, _ in rows])
ax.set_xlabel('value (R > 1: non-classical)')
ax.set_title('Photon statistics of the write and read windows')
ax.legend(loc='lower right')
ax.grid(axis='y', visible=False)
ax.set_xlim(0, 3)
save(fig, 'fock_statistics.png')

# --- figure 3: how special are the optimised windows? -----------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 2.8))
ax.hist(R_grid, bins=60, color=ORANGE, alpha=0.8, edgecolor='white', linewidth=0.4)
ax.axvline(1, color=MUTED, lw=1, ls='--')
chosen = experiments['low rate']['R'].n
ax.axvline(chosen, color=INK, lw=1.5)
ax.annotate('chosen windows, R = %.2f' % chosen, (chosen, 0.92), xycoords=('data', 'axes fraction'),
            xytext=(6, 0), textcoords='offset points', color=INK2, fontsize=8.5)
ax.set_xlabel('Cauchy-Schwarz ratio R')
ax.set_ylabel('window choices')
ax.set_title('Low rate: R over the %d windows of the original search' % len(R_grid))
save(fig, 'fock_window_search.png')
