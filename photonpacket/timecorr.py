"""
Correlation analysis of time tags: delay histograms, g2(tau) and intensity noise spectra.

Everything works on :class:`~photonpacket.timetags.timetags` (or plain sorted
integer arrays, with ``tick`` giving seconds per tick) and is meant for long,
high-rate recordings: the delay histogram is a numba two-pointer sweep
(:func:`photonpacket.kernels.corr_hist_sorted`) that never forms the full
pair matrix.
"""
import numpy as np
import scipy.fft as sfft

from . import kernels as K
from .timetags import timetags

__all__ = ['g2_delay', 'g3_delay', 'coinc_window', 'intensity_psd', 'trace', 'inside', 'on_periods']


def _ticks(x, tick):
    """-> (sorted int64 absolute ticks, tick seconds)"""
    if isinstance(x, timetags):
        return np.sort(x.absolute()), x.tick
    return np.asarray(x).astype(np.int64, copy=False), tick


def g2_delay(a, b=None, tau_max=1e-6, binwidth=None, nbins=None, onesided=False,
             duration=None, tick=1e-12):
    """Normalised second-order correlation g2(tau) from time tags.

    Parameters
    ----------
    a, b : timetags or sorted integer array
        the two channels; ``b=None`` computes the autocorrelation of ``a``
        (zero-delay self pairs excluded, so detector dead time shows up as a
        dip near tau=0)
    tau_max : float
        largest delay in seconds
    binwidth, nbins : float, int
        give one: bin width in seconds, or the number of bins covering
        ``[-tau_max, tau_max]`` (like the old ``num_bins``).  The width is
        rounded to an integer number of ticks.
    onesided : bool
        autocorrelation only: return tau >= 0 (start-multistop histogram)
    duration : float, optional
        total observation time in seconds; default is the span between the
        first and last tag of both channels
    tick : float
        seconds per tick for plain arrays (timetags carry their own)

    Returns
    -------
    tau : delays (s, bin centres), g2 : normalised, counts : raw histogram
    """
    ta, tk = _ticks(a, tick)
    same = b is None or b is a
    tb = ta if same else _ticks(b, tick)[0]
    if binwidth is None:
        if nbins is None:
            raise ValueError('give binwidth or nbins')
        binwidth = 2 * tau_max / nbins
    bw = max(int(round(binwidth / tk)), 1)
    maxlag = int(round(tau_max / (bw * tk)))
    counts = np.zeros(2 * maxlag + 1, np.int64)
    K.corr_hist_sorted(ta, tb, bw, maxlag, counts, same)
    lags = np.arange(-maxlag, maxlag + 1)
    if duration is None:
        span = max(ta[-1], tb[-1]) - min(ta[0], tb[0])
        duration = span * tk
    n1, n2 = len(ta), len(tb) - (1 if same else 0)
    norm = n1 * n2 * (bw * tk) / duration
    if onesided:
        if not same:
            raise ValueError('onesided only makes sense for an autocorrelation')
        counts = counts[maxlag:].copy()
        counts[0] //= 2        # (i,j) and (j,i) of tied tags both land in bin 0
        lags = lags[maxlag:]
    return lags * bw * tk, counts / norm, counts


def g3_delay(a, b=None, c=None, tau_max=1e-6, binwidth=None, nbins=None, duration=None, tick=1e-12):
    """Normalised third-order correlation ``g3(tau_b, tau_c)`` from time tags.

    Histogram of ``(t_b - t_a, t_c - t_a)`` over all photon triples within
    ``+-tau_max``, divided by the level expected for uncorrelated light.
    Channels may repeat (``b=None`` / ``c=None`` mean "same as ``a``"); a photon
    is never combined with itself.

    Returns
    -------
    tau : delays (s, bin centres, same for both axes)
    g3 : 2-D array ``[tau_b, tau_c]``
    counts : raw triple counts
    """
    b = a if b is None else b
    c = a if c is None else c
    ta, tk = _ticks(a, tick)
    tb = ta if b is a else _ticks(b, tick)[0]
    tc = ta if c is a else (tb if c is b else _ticks(c, tick)[0])
    if binwidth is None:
        if nbins is None:
            raise ValueError('give binwidth or nbins')
        binwidth = 2 * tau_max / nbins
    bw = max(int(round(binwidth / tk)), 1)
    maxlag = int(round(tau_max / (bw * tk)))
    counts = np.zeros((2 * maxlag + 1, 2 * maxlag + 1), np.int64)
    K.corr3_hist_sorted(ta, tb, tc, bw, maxlag, counts, b is a, c is a, c is b)
    if duration is None:
        duration = (max(ta[-1], tb[-1], tc[-1]) - min(ta[0], tb[0], tc[0])) * tk
    n1 = len(ta)
    n2 = len(tb) - (1 if b is a else 0)
    n3 = len(tc) - (1 if c is a else 0) - (1 if c is b and b is not a else 0)
    norm = n1 * n2 * n3 * (bw * tk) ** 2 / duration ** 2
    tau = np.arange(-maxlag, maxlag + 1) * bw * tk
    return tau, counts / norm, counts


def coinc_window(*channels, window=1e-9, tick=1e-12, duration=None):
    """Count n-fold coincidences between *different* channels of continuous time tags.

    A coincidence is one photon of the first channel together with one photon
    of every other channel within ``+-window`` of it; the count is
    ``sum_i prod_k #{t_k in [t_i - window, t_i + window]}``.  O(N log N), no pair lists.

    Returns
    -------
    counts : int
        measured n-fold coincidences
    accidental : float
        expected count for uncorrelated channels, ``N_1 prod_k (N_k 2 window / T)``
    """
    if len(channels) < 2:
        raise ValueError('need at least two channels')
    if len({id(ch) for ch in channels}) != len(channels):
        raise ValueError('channels must be distinct (use g2_delay / g3_delay for a channel with itself)')
    ts = [_ticks(ch, tick) for ch in channels]
    tk = ts[0][1]
    t0 = ts[0][0]
    w = int(round(window / tk))
    prod = np.ones(len(t0), np.int64)
    for t, _ in ts[1:]:
        prod *= np.searchsorted(t, t0 + w, 'right') - np.searchsorted(t, t0 - w, 'left')
    if duration is None:
        duration = (max(t[-1] for t, _ in ts) - min(t[0] for t, _ in ts)) * tk
    acc = float(len(t0))
    for t, _ in ts[1:]:
        acc *= len(t) * (2 * w + 1) * tk / duration
    return int(prod.sum()), acc


def on_periods(rises, falls):
    """Pair each rising edge with the next falling edge: ``(starts, stops)`` of the "on" periods
    of a gating signal (shutter, gate).  A rise without a later fall is dropped."""
    rises = np.asarray(rises, np.int64)
    falls = np.asarray(falls, np.int64)
    k = np.searchsorted(falls, rises, 'right')
    ok = k < len(falls)
    starts, stops = rises[ok], falls[k[ok]]
    keep = np.r_[True, starts[1:] >= stops[:-1]]          # drop nested rises
    return starts[keep], stops[keep]


def inside(t, starts, stops):
    """Boolean mask of the sorted times ``t`` that fall in any window ``[starts, stops)``
    (windows sorted and disjoint, e.g. from :func:`on_periods`)."""
    t = np.asarray(t, np.int64)
    k = np.searchsorted(np.asarray(starts, np.int64), t, 'right') - 1
    ok = k >= 0
    m = np.zeros(len(t), bool)
    m[ok] = t[ok] < np.asarray(stops, np.int64)[k[ok]]
    return m


def trace(a, binwidth, t0=0, nbins=None, tick=1e-12):
    """Counts per time bin (the intensity trace) of one channel.

    ``binwidth`` in seconds (rounded to ticks); returns an int64 array.
    """
    ta, tk = _ticks(a, tick)
    bw = max(int(round(binwidth / tk)), 1)
    lo = np.searchsorted(ta, t0)
    rel = (ta[lo:] - t0) // bw
    if nbins is None:
        nbins = int(rel[-1]) + 1 if len(rel) else 0
    rel = rel[rel < nbins]
    return np.bincount(rel, minlength=nbins)


def intensity_psd(a, b, bin_sec=20e-9, seg_len=2 ** 15, block_sec=1.0, tick=1e-12):
    """Welch power spectra of the binned count traces of two channels.

    Built block by block to keep memory low.  Returns ``f, P11, P22, P12``
    normalised to shot noise: the auto-spectra are 1 for Poissonian light
    (distorted by dead time); in the cross-spectrum uncorrelated shot noise
    averages out, leaving the intensity noise common to both detectors.
    """
    t1, tk = _ticks(a, tick)
    t2, _ = _ticks(b, tick)
    bin_ticks = max(int(round(bin_sec / tk)), 1)
    n_seg = int(block_sec / bin_sec) // seg_len
    if n_seg < 1:
        raise ValueError('block_sec too short for one segment of seg_len bins')
    block_ticks = n_seg * seg_len * bin_ticks
    w = np.hanning(seg_len).astype(np.float32)
    nfreq = seg_len // 2 + 1
    S11, S22, S12 = np.zeros(nfreq), np.zeros(nfreq), np.zeros(nfreq, complex)
    n_blocks, m1, m2 = 0, 0.0, 0.0
    nb = n_seg * seg_len
    for t0 in range(0, int(min(t1[-1], t2[-1])) - block_ticks, block_ticks):
        X = []
        for t in (t1, t2):
            lo, hi = np.searchsorted(t, [t0, t0 + block_ticks])
            X.append(np.bincount((t[lo:hi] - t0) // bin_ticks, minlength=nb)[:nb]
                     .astype(np.float32).reshape(n_seg, seg_len))
        X1, X2 = X
        m1 += X1.mean()
        m2 += X2.mean()
        F1 = sfft.rfft((X1 - X1.mean(1, keepdims=True)) * w, axis=1, workers=-1)
        F2 = sfft.rfft((X2 - X2.mean(1, keepdims=True)) * w, axis=1, workers=-1)
        S11 += (np.abs(F1) ** 2).sum(0)
        S22 += (np.abs(F2) ** 2).sum(0)
        S12 += (F1 * F2.conj()).sum(0)
        n_blocks += 1
    if n_blocks == 0:
        raise ValueError('recording shorter than one block_sec')
    mu1, mu2 = m1 / n_blocks, m2 / n_blocks
    norm = n_blocks * n_seg * (w ** 2).sum()
    f = sfft.rfftfreq(seg_len, bin_sec)
    return f, S11 / norm / mu1, S22 / norm / mu2, S12 / norm / np.sqrt(mu1 * mu2)
