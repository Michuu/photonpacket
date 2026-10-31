"""
Photon correlations of two single-photon detectors behind a beam splitter - the analysis
of ``hot-rydvac/rydvac/conversion/tags_processing.py`` with photonpacket.

Two channels of picosecond time stamps (ID900, saved as a zarr group).  We look at
the cross-correlation g2(tau), the detectors' autocorrelations (dead time) and the
intensity-noise spectrum.  Only the first 20 million tags per channel are used.

Data: ``Rydberg/rydvac/g2/raw_26_10_09_17_00.zarr``.
Run:  python examples/rydvac_g2.py      (PP_DATA = path of the Exp folder)
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import photonpacket as pp
from _style import setup, save, need, DATA, BLUE, ORANGE, AQUA, MUTED

setup()
path = need(os.path.join(DATA, 'Rydberg', 'rydvac', 'g2', 'raw_26_10_09_17_00.zarr'))
ch1, ch2 = pp.io.read(path, limit=20_000_000)
T = (max(ch1.absolute()[-1], ch2.absolute()[-1])) * ch1.tick
print('%.1f s of data, rates %.2f and %.2f MHz' % (T, len(ch1.photons) / T / 1e6, len(ch2.photons) / T / 1e6))

# --- figure 1: cross-correlation over +-18 us ---------------------------------------
tau, g2, counts = pp.g2_delay(ch1, ch2, tau_max=18e-6, binwidth=10e-9)
fig, ax = plt.subplots(figsize=(7.5, 2.9))
ax.plot(tau * 1e6, g2, color=BLUE, lw=1.2)
ax.axhline(1, color=MUTED, lw=1, ls='--')
ax.set_xlabel('delay τ (µs)')
ax.set_ylabel('$g^{(2)}_{12}(τ)$')
ax.set_title('Cross-correlation of the two detectors (10 ns bins)')
ax.set_xlim(tau[0] * 1e6, tau[-1] * 1e6)
save(fig, 'rydvac_g2_cross.png')

# --- figure 2: dead time in the autocorrelations ----------------------------------
fig, ax = plt.subplots(figsize=(7.5, 2.9))
tc, gc, _ = pp.g2_delay(ch1, ch2, tau_max=200e-9, binwidth=1e-9)
keep = tc >= 0
ax.plot(tc[keep] * 1e9, gc[keep], color=MUTED, lw=1.2, label='detector 1 × detector 2')
for ch, col, name in ((ch1, BLUE, 'detector 1 auto'), (ch2, ORANGE, 'detector 2 auto')):
    ta, ga, _ = pp.g2_delay(ch, tau_max=200e-9, binwidth=1e-9, onesided=True)
    ax.plot(ta * 1e9, ga, color=col, label=name)
ax.set_xlabel('delay τ (ns)')
ax.set_ylabel('$g^{(2)}(τ)$')
ax.set_title('Autocorrelations show the detector dead time')
ax.legend(loc='lower right')
ax.set_xlim(0, 200)
ax.set_ylim(0, None)
save(fig, 'rydvac_deadtime.png')

# --- figure 3: intensity-noise spectrum ---------------------------------------------
f, P11, P22, P12 = pp.intensity_psd(ch1, ch2, bin_sec=20e-9, seg_len=2 ** 15, block_sec=1.0)
fig, ax = plt.subplots(figsize=(7.5, 2.9))
ax.semilogx(f[1:], P12.real[1:], color=AQUA, lw=1.2)
ax.axhline(0, color=MUTED, lw=1, ls='--')
ax.set_xlabel('frequency (Hz)')
ax.set_ylabel('cross-spectrum / shot noise')
ax.set_title('Intensity noise common to both detectors')
save(fig, 'rydvac_psd.png')
