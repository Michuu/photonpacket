"""
Write and read photons of an optomechanical memory with single-photon detectors - the
final analysis of the cs-paper (``photocorr-fock/cs-paper/cauchy-single-measurement-hpwrite.py``).

Two time taggers: one records the detector ("mitochondria"), the other the shutter,
write triggers and PPS ("dragons").  Both run on their own drifting 1 GHz clocks;
the PPS inputs put them on one time axis.  Every write trigger during an open shutter
starts a 1 ms frame; photons in the write and read windows of the frames give the
cross-correlation g2, the autocorrelations and the Cauchy-Schwarz ratio
R = g2_wr^2 / (g2_ww g2_rr) (R > 1 is non-classical).

Data: ``CPH/spcm/04/high-probability-write_{mitochondria,dragons}.h5``.
Run:  python examples/fock_cs_paper.py      (PP_DATA = path of the Exp folder)
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import photonpacket as pp
from _style import setup, save, need, DATA, BLUE, ORANGE, INK, INK2, MUTED, GRID

setup()
folder = need(os.path.join(DATA, 'CPH', 'spcm', '04'))
read = lambda name: pp.io.read(os.path.join(folder, 'high-probability-write_%s.h5' % name),
                               edge=('rise', 'fall'))
photons, events = pp.io.sync_pps(read('mitochondria'), read('dragons'), pps=(3, 'rise'))

# write triggers (events ch 1) while the shutter (events ch 0) is open
start, stop = pp.timecorr.on_periods(events[0, 'rise'].absolute(), events[0, 'fall'].absolute())
trig = events[1, 'rise'].absolute()
trig = trig[pp.timecorr.inside(trig, start, stop)]

# one 1 ms frame per trigger; tags in ns relative to the trigger
ms = 10 ** 6
frames = pp.timetags.from_windows(photons[0, 'rise'].absolute(), trig, trig + ms, tick=1e-9)
print('%d frames, %d photons' % (frames.Nframes, frames.N.sum()))

write_win, read_win = (520_000, 580_000), (590_000, 650_000)          # ns after the trigger
w = pp.line(*write_win).getframeseries(frames)
r = pp.line(*read_win).getframeseries(frames)
g2_wr = pp.stat2d.g2(w, r, uncert=True)
g2_ww, g2_rr = pp.stat1d.g2(w, uncert=True), pp.stat1d.g2(r, uncert=True)
R = g2_wr ** 2 / (g2_ww * g2_rr)
print('g2 write-read %s, write %s, read %s, R = %s' % (g2_wr, g2_ww, g2_rr, R))
print('mean photons: write %.4f, read %.4f' % (w.mean(), r.mean()))

# --- figure 1: count rate after the trigger, with the analysis windows -----------------
B = 2000                                                                 # 2 us bins
t_us = np.arange(ms // B) * B / 1e3
rate = frames.histogram(B)[:ms // B] / frames.Nframes / (B * 1e-9)       # counts / s
fig, ax = plt.subplots(figsize=(7.5, 2.9))
for (a, b), col, name in ((write_win, BLUE, 'write'), (read_win, ORANGE, 'read')):
    ax.axvspan(a / 1e3, b / 1e3, color=col, alpha=0.15, lw=0)
    ax.text((a + b) / 2e3, 0.97, name, transform=ax.get_xaxis_transform(), ha='center', va='top',
            color=INK2, fontsize=8.5)
ax.semilogy(t_us, rate, color=INK, lw=1.2)
ax.set_xlabel('time after write trigger (µs)')
ax.set_ylabel('count rate (1/s)')
ax.set_title('Detector count rate in the 1 ms frame')
ax.set_xlim(400, 800)
save(fig, 'fock_rate.png')

# --- figure 2: the correlation functions with their uncertainties -----------------------
vals = [('$g^{(2)}_{ww}$ write auto', g2_ww), ('$g^{(2)}_{rr}$ read auto', g2_rr),
        ('$g^{(2)}_{wr}$ cross', g2_wr), ('$R$ Cauchy-Schwarz', R)]
fig, ax = plt.subplots(figsize=(7.5, 2.6))
y = np.arange(len(vals))[::-1]
ax.errorbar([v.n for _, v in vals], y, xerr=[v.s for _, v in vals], fmt='o', color=BLUE,
            ms=7, capsize=4, lw=1.5)
for yi, (_, v) in zip(y, vals):
    ax.annotate('%.2f ± %.2f' % (v.n, v.s), (v.n, yi), xytext=(0, 9), textcoords='offset points',
                ha='center', color=INK2, fontsize=8.5)
ax.axvline(1, color=MUTED, lw=1, ls='--')
ax.set_yticks(y)
ax.set_yticklabels([n for n, _ in vals])
ax.set_xlabel('value (1 = uncorrelated / classical bound for R)')
ax.set_title('Photon statistics of the write and read windows')
ax.grid(axis='y', visible=False)
ax.set_ylim(-0.7, len(vals) - 0.3)
save(fig, 'fock_statistics.png')
