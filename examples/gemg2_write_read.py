"""
Write-read photon correlations from a quantum memory - the analysis behind the gem-g2
figure (``gem-g2/exp/analiza/analiza_wr_scan.py``), with photonpacket.

A TTG time tagger records write (edge 1) and read (edge 2) photons of every
experimental repetition (frame).  The scan ``scan_wr`` repeats 50 settings of a
pulse delay 5 times, one file per run (``scan_wr-sr<N>.ttg`` + ``.json``).

Data: ``QM/gemg2/2508 gemg2_dens``.
Run:  python examples/gemg2_write_read.py      (PP_DATA = path of the Exp folder)
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import photonpacket as pp
from _style import setup, save, need, DATA, DIV, BLUE, ORANGE, AQUA, INK2, MUTED, g2norm

setup()
pp.settings.verbose = 0
s = pp.io.scan(need(os.path.join(DATA, 'QM', 'gemg2', '2508 gemg2_dens')), 'scan_wr')
delay = s.values('mot_fpga2cl3.vi::::Tab Control[0]::DDS2 CH3::dds2 CH3\npulses',
                 key=lambda v: v[0][3]['delay'])
print(s, '-', len(s.groups(delay)), 'scan points')

runs = [s.read(i, edges=(1, 2)) for i in range(len(s))]        # both channels in every run
write = pp.fsconcat([r[1] for r in runs])
read = pp.fsconcat([r[2] for r in runs])
tick_us = pp.io.TTG_TICK * 1e6
print('%d frames, %d write and %d read photons' % (write.Nframes, write.N.sum(), read.N.sum()))

# --- figure 1: arrival-time histograms (two panels: the read rate is ~30x lower) --
B = 8                                                          # 8 ticks = 100 ns bins
t = np.arange(320) * B * tick_us
fig, axs = plt.subplots(2, 1, figsize=(7.5, 3.6), sharex=True)
for ax, (tags, name, col) in zip(axs, ((write, 'write photons', BLUE), (read, 'read photons', ORANGE))):
    ax.plot(t, tags.histogram(B)[:320] / tags.Nframes * 1e3, color=col)
    ax.set_title(name, fontsize=9.5, color=INK2)
    ax.set_ylim(0, None)
    ax.set_ylabel('per 1000 frames')
axs[1].set_xlabel('time in frame (µs)')
axs[1].set_xlim(0, t[-1])
fig.suptitle('Arrival times (100 ns bins)', x=0.02, ha='left', fontsize=11, fontweight='bold')
fig.tight_layout()
save(fig, 'gemg2_arrivals.png')

# --- coincidences and accidentals, 100 ns bins -----------------------------------
coinc, acc, _ = pp.g2map(write, read, binsize=B)
hist_w = write.histogram(B)[:320]
pulses = []
for p in np.argsort(hist_w)[::-1]:                             # the write pulses, in time order
    if all(abs(p - q) > 10 for q in pulses) and hist_w[p] > 0.2 * hist_w.max():
        pulses.append(p)
pulses = sorted(pulses)
kernel = np.ones(5)                                            # 500 ns moving sum along read time


def g2_row(p):
    """g2 of write photons within +-300 ns of pulse p versus read time."""
    c = np.convolve(coinc[p - 3:p + 4].sum(0)[:320], kernel, 'same')
    a = np.convolve(acc[p - 3:p + 4].sum(0)[:320], kernel, 'same')
    return np.where(a > 0.5, c / np.maximum(a, 1e-12), np.nan)


rows = np.array([g2_row(p) for p in pulses])
tw = [p * B * tick_us for p in pulses]

# --- figure 2: g2 for every write pulse versus read time --------------------------
fig, ax = plt.subplots(figsize=(7.5, 2.9))
im = ax.imshow(rows, cmap=DIV, norm=g2norm(7), aspect='auto',
               extent=[0, t[-1], len(pulses) - 0.5, -0.5])
ax.set_yticks(range(len(pulses)))
ax.set_yticklabels(['%.1f' % v for v in tw])
ax.set_ylabel('write pulse at (µs)')
ax.set_xlabel('read photon time (µs)')
ax.set_title('Write-read cross-correlation $g^{(2)}_{wr}$')
ax.grid(False)
cb = fig.colorbar(im, ax=ax, extend='max', pad=0.02)
cb.set_label('$g^{(2)}$ (1 = uncorrelated)', color=INK2)
save(fig, 'gemg2_g2map.png')

# --- figure 3: cuts for three write pulses -----------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 3.0))
for i, col in zip((0, 2, 4), (BLUE, ORANGE, AQUA)):
    g = rows[i]
    ax.plot(t, g, color=col, label='write at %.1f µs' % tw[i])
    k = np.nanargmax(g)
    ax.annotate('%.1f µs' % tw[i], (t[k], g[k]), xytext=(6, 2), textcoords='offset points',
                color=INK2, fontsize=8.5)
ax.axhline(1, color=MUTED, lw=1, ls='--')
ax.set_xlabel('read photon time (µs)')
ax.set_ylabel('$g^{(2)}_{wr}$')
ax.set_title('Later write pulses are read out earlier')
ax.legend(loc='upper left')
ax.set_xlim(0, t[-1])
ax.set_ylim(0, np.nanmax(rows[[0, 2, 4]]) * 1.15)
save(fig, 'gemg2_g2_cuts.png')
