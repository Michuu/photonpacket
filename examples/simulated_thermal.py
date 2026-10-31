"""
Simulated thermal and coherent light on three detectors: g2(tau) and g3(tau1, tau2).

Thermal (chaotic) light has a fluctuating intensity I = |E|^2 with a complex Gaussian
field E; photons are drawn from I and sent at random to one of three detectors.
Theory: g2(0) = 2 and g3(0, 0) = 3! = 6 for thermal light, 1 for coherent light.

No data needed.  Run:  python examples/simulated_thermal.py
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import lfilter

import photonpacket as pp
from _style import setup, save, DIV, BLUE, ORANGE, MUTED, INK2, g2norm

setup()
rng = np.random.default_rng(7)
dt = 2e-9                 # simulation step and time-tag tick: 2 ns
tau_c = 20e-9             # coherence time
n = 25_000_000            # 50 ms
mean_photons = 0.1        # photons per step


def thermal_intensity():
    a = np.exp(-dt / tau_c)                                      # Ornstein-Uhlenbeck field
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    field = lfilter([np.sqrt(1 - a * a)], [1, -a], noise)
    intensity = np.abs(field) ** 2
    return intensity / intensity.mean()


def detect(intensity):
    """Poissonian photons from the intensity, split at random over three detectors."""
    k = rng.poisson(mean_photons * intensity)
    t = np.repeat(np.arange(n, dtype=np.int64), k)             # time stamps in ticks of dt
    det = rng.integers(0, 3, len(t))
    return [pp.timetags.from_stamps(t[det == d], tick=dt, channel=d, assume_sorted=True) for d in range(3)]


light = {'thermal': detect(thermal_intensity()), 'coherent': detect(np.ones(n))}

# --- figure 1: g2 for thermal vs coherent light -----------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 2.9))
for (name, (d0, d1, _)), col in zip(light.items(), (BLUE, ORANGE)):
    tau, g2, _ = pp.g2_delay(d0, d1, tau_max=120e-9, binwidth=dt)
    ax.plot(tau * 1e9, g2, color=col, label=name)
    print('%s: g2(0) = %.2f' % (name, g2[len(g2) // 2]))
ax.axhline(2, color=MUTED, lw=1, ls=':')
ax.axhline(1, color=MUTED, lw=1, ls='--')
ax.set_xlabel('delay τ (ns)')
ax.set_ylabel('$g^{(2)}(τ)$')
ax.set_title('Photon bunching: $g^{(2)}(0) = 2$ for thermal, 1 for coherent light')
ax.legend(loc='center left')
ax.set_ylim(0, 2.4)
save(fig, 'sim_g2.png')

# --- figure 2: g3 map for thermal light ---------------------------------------------------
d0, d1, d2 = light['thermal']
tau, g3, counts = pp.g3_delay(d0, d1, d2, tau_max=60e-9, binwidth=2 * dt)
print('thermal: g3(0,0) = %.2f' % g3[len(tau) // 2, len(tau) // 2])
fig, ax = plt.subplots(figsize=(4.8, 4.0))
ext = [tau[0] * 1e9, tau[-1] * 1e9] * 2
im = ax.imshow(g3, cmap=DIV, norm=g2norm(6.5), extent=ext)
ax.set_xlabel('$τ_2$ = $t_3 - t_1$ (ns)')
ax.set_ylabel('$τ_1$ = $t_2 - t_1$ (ns)')
ax.set_title('Third-order correlation, thermal light')
ax.grid(False)
cb = fig.colorbar(im, ax=ax, shrink=0.85)
cb.set_label('$g^{(3)}(τ_1, τ_2)$', color=INK2)
save(fig, 'sim_g3.png')
