r"""
Correlation functions of photon positions or times - one engine for all of them.

Every correlation here is a histogram of photon pairs (or n-tuples) that occur together,
divided by the level expected for uncorrelated photons:

.. math:: g^{(n)}(\Delta) = C(\Delta) / A(\Delta)

* time tags: :math:`g^{(2)}(\tau)` of a continuous stream, or within trigger frames;
* camera frames: :math:`g^{(2)}(\Delta x, \Delta y)`, sum coordinates (EPR far field), or
  maps of absolute coordinates :math:`g^{(2)}(x_a, x_b)`;
* higher orders: :math:`g^{(3)}(\tau_1, \tau_2)`, ...

A continuous recording is just one (very long) frame.  What makes it tractable is the
window: photons are sorted in time, so for every photon only partners within the lag
window are visited (two-pointer sweep), and the cost is O(N + tuples in the window).
The same mechanism speeds up camera frames with many photons.

Normalisation (the accidental level :math:`A`) is a physical assumption and is chosen
explicitly:

``'frames'``
    frames are independent repetitions:
    :math:`A(\Delta) = \sum_x h_a(x)\, h_b(x+\Delta) / N_\mathrm{frames}` with :math:`h` the
    accumulated photon histograms (images, arrival-time histograms) - correct also for
    non-uniform beams and pulse shapes.
``'flat'``
    one stationary stream: :math:`A = N_a N_b\, \delta / T \cdot (1 - |\Delta|/T)` per bin of
    width :math:`\delta` (the last factor counts the pairs that fit in the record).
``'trace'``
    a stream with slowly varying intensity: the correlation of count traces binned at
    ``trace_bin`` (removes intensity drifts slower than ``trace_bin`` - this changes the
    meaning of g2, so it is never the default).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import fftconvolve

from . import kernels as K

__all__ = ['correlate', 'Correlation']


@dataclass
class Correlation:
    """Result of :func:`correlate`.

    Attributes
    ----------
    counts : ndarray
        measured tuples per bin
    accidentals : ndarray or None
        expected tuples per bin for uncorrelated photons
    lags : list of ndarray
        bin centres along every output axis, in coordinate units (ticks / pixels)
    tick : float or None
        seconds per coordinate unit (time tags), for :attr:`lags_s`
    """
    counts: np.ndarray
    accidentals: np.ndarray = None
    lags: list = field(default_factory=list)
    tick: float = None
    normalize: str = None

    @property
    def g2(self):
        """``counts / accidentals`` (NaN where nothing is expected)."""
        if self.accidentals is None:
            raise ValueError('no normalisation (normalize=None)')
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(self.accidentals > 0, self.counts / self.accidentals, np.nan)

    @property
    def err(self):
        """Poissonian standard error of :attr:`g2`."""
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(self.accidentals > 0, np.sqrt(self.counts) / self.accidentals, np.nan)

    @property
    def lags_s(self):
        """Bin centres in seconds (time tags)."""
        return [l * self.tick for l in self.lags]

    def __repr__(self):
        return '<Correlation %s bins, %d tuples, normalize=%s>' % (
            'x'.join(map(str, self.counts.shape)), self.counts.sum(), self.normalize)


def _sorted_within_frames(fs, c):
    x = fs.photons[:, c].astype(np.int64)
    if len(x) < 2:
        return True
    d = np.diff(x)
    first = np.zeros(len(x), bool)
    first[fs.idxs[1:-1][fs.idxs[1:-1] < len(x)]] = True
    return bool((d >= 0)[~first[1:]].all())


def _hist_of(fs, cols, shape):
    """accumulated histogram of the photons over ``cols`` (unit resolution)"""
    ph = fs.photons[:, list(cols)].astype(np.int64)
    ok = np.all((ph >= 0) & (ph < np.array(shape)), axis=1)
    flat = np.ravel_multi_index(tuple(ph[ok].T), shape)
    return np.bincount(flat, minlength=int(np.prod(shape))).reshape(shape).astype(float)


def _bin_sum(values, start, lo2, bs, nb):
    """sum unit-resolution values (coordinate = start + index) into the output bins, per axis"""
    out = values
    for ax in range(values.ndim):
        coord = start[ax] + np.arange(out.shape[ax])
        b = (2 * coord - lo2[ax]) // (2 * bs[ax])
        ok = (b >= 0) & (b < nb[ax])
        out = np.moveaxis(out, ax, 0)[ok]
        res = np.zeros((nb[ax],) + out.shape[1:])
        np.add.at(res, b[ok], out)
        out = np.moveaxis(res, 0, ax)
    return out


def correlate(*series, cols=None, combine='diff', window=None, binsize=1, normalize='auto',
              distinct='diff', duration=None, trace_bin=None, sort=True, nmin=1):
    """Correlation histogram (and g2) of photons that occur together.

    Parameters
    ----------
    *series : frameseries / timetags
        one per slot; a single series means its autocorrelation.  Repeat a series to take
        several photons from it (distinct photons only).  All need the same frames.
    cols : sequence of int, optional
        coordinates to correlate (default: ``(0,)`` for time tags, ``(0, 1)`` otherwise)
    combine : 'diff', 'abs' or sequence of +-1 signs
        ``'diff'``: displacements ``x_k - x_0`` for every slot ``k >= 1`` - g2(tau), g2(dx, dy),
        g3(tau1, tau2); ``'abs'``: absolute coordinates of every slot - maps g2(x_a, x_b);
        signs (two slots): ``x_0 + s x_1`` per column, e.g. ``(1, -1)`` for a sum in the first
        and a difference in the second coordinate.
    window : float or sequence
        half-width of the lag range per output axis (``'diff'``/signs), in coordinate units;
        default: the full possible range.  With ``'diff'`` and photons sorted in the first
        coordinate, only partners within the window are visited (the stream case).
    binsize : int or sequence
        bin width per output axis (coordinate units)
    normalize : 'auto', 'frames', 'flat', 'trace' or None
        accidental level (see module docs); ``'auto'``: ``'flat'`` for a single-frame time
        tag stream, ``'frames'`` otherwise
    distinct : 'diff' or 'less'
        for repeated series: all ordered tuples of distinct photons, or each combination once
    duration : float, optional
        record length (coordinate units) for ``'flat'``; default: span of the photons
    trace_bin : int
        trace resolution for ``'trace'`` (coordinate units, >> binsize)
    nmin : int
        use only frames where every slot has at least ``nmin`` photons (default 1); the
        accidentals assume all frames, so keep 1 unless you know what you do

    Returns
    -------
    :class:`Correlation` - ``.counts``, ``.accidentals``, ``.g2``, ``.err``, ``.lags``
    """
    if not series:
        raise ValueError('give at least one series')
    if len(series) == 1:
        series = (series[0], series[0])
    n = len(series)
    first = series[0]
    is_tags = first.photons.shape[1] == 1 or type(first).__name__ == 'timetags'
    if cols is None:
        cols = (0,) if is_tags else (0, 1)
    cols = tuple(cols)
    d = len(cols)
    ids = {}
    same = [ids.setdefault(id(s), len(ids)) for s in series]
    rel = K.make_rel(n, same, 'less' if distinct == 'less' else 'diff')
    shapes = [np.array([int(s.shape[c]) for c in cols]) for s in series]

    # ---- output axes: projection W, column, range ----
    if isinstance(combine, str) and combine == 'abs':
        W = np.zeros((n * d, n), np.int64)
        col = np.zeros(n * d, np.int64)
        lo_ax, hi_ax = [], []
        for k in range(n):
            for ci, c in enumerate(cols):
                W[k * d + ci, k] = 1
                col[k * d + ci] = c
                lo_ax.append(0.0)
                hi_ax.append(float(shapes[k][ci]))
        signs = None
    else:
        if isinstance(combine, str) and combine == 'diff':
            signs = None
            W = np.zeros(((n - 1) * d, n), np.int64)
            col = np.zeros((n - 1) * d, np.int64)
            for k in range(1, n):
                for ci, c in enumerate(cols):
                    W[(k - 1) * d + ci, k] = 1
                    W[(k - 1) * d + ci, 0] = -1
                    col[(k - 1) * d + ci] = c
        else:
            if n != 2:
                raise ValueError('sign combinations are defined for two slots')
            signs = np.broadcast_to(np.asarray(combine, int), (d,))
            W = np.array([[1, s] for s in signs], np.int64)
            col = np.array(cols, np.int64)
        lo_ax, hi_ax = None, None
    user_window = window
    nax = W.shape[0]
    bs = np.broadcast_to(np.asarray(binsize, np.int64), (nax,)).copy()

    # ---- bins: doubled integer edges ----
    if lo_ax is not None:                                    # absolute coordinates
        lo2 = np.array([2 * int(l) for l in lo_ax], np.int64)
        nb = np.array([-(-int(h - l) // b) for l, h, b in zip(lo_ax, hi_ax, bs)], np.int64)
        lags = [l + (np.arange(m) + 0.5) * b for l, m, b in zip(lo_ax, nb, bs)]
    else:                                                     # symmetric, centred on zero
        user_window = window
        if window is None:
            ext = []
            for j in range(nax):
                ks = [k for k in range(n) if W[j, k] != 0]
                ext.append(sum(shapes[k][list(cols).index(col[j])] - 1 for k in ks))
            window = ext
        win = np.broadcast_to(np.asarray(window, float), (nax,))
        nh = np.array([int(round(w / b)) for w, b in zip(win, bs)], np.int64)
        nb = 2 * nh + 1
        if user_window is None and float(np.prod(nb.astype(float))) > 1e8:
            raise ValueError('the full lag range has %.3g bins - give a window (essential for '
                             'continuous streams)' % float(np.prod(nb.astype(float))))
        lo2 = -(2 * nh * bs + bs)
        lags = [(np.arange(m) - h) * b for m, h, b in zip(nb, nh, bs)]

    # ---- pruning on a sorted column (the stream case) ----
    sortcol, wlo2, whi2 = -1, np.zeros(n, np.int64), np.zeros(n, np.int64)
    if sort and lo_ax is None and signs is None and user_window is not None and \
            all(_sorted_within_frames(s, cols[0]) for s in {id(s): s for s in series}.values()):
        sortcol = cols[0]
        for k in range(1, n):
            j = (k - 1) * d                                      # axis of slot k, first column
            wlo2[k] = lo2[j]
            whi2[k] = lo2[j] + 2 * nb[j] * bs[j]

    counts, _ = K.corr_frames([s.photons for s in series], [s.idxs for s in series], W, col, lo2, bs,
                              tuple(nb), rel=rel, sortcol=sortcol, wlo2=wlo2, whi2=whi2, nmin=nmin)

    # ---- accidentals ----
    tick = getattr(first, 'tick', None) if is_tags else None
    if normalize == 'auto':
        normalize = 'flat' if (is_tags and first.Nframes == 1) else 'frames'
    acc = None
    if normalize == 'frames':
        acc = _acc_frames(series, same, cols, shapes, W, signs, lo_ax, lo2, bs, nb, d, n)
        if distinct == 'less' and len(set(same)) < n:
            acc = acc / _n_orderings(same)
    elif normalize == 'flat':
        acc = _acc_flat(series, same, cols, lags, bs, duration, n, d, W, signs, lo_ax)
        if distinct == 'less' and len(set(same)) < n:
            acc = acc / _n_orderings(same)
    elif normalize == 'trace':
        acc = _acc_trace(series, cols, lags, bs, trace_bin, n, d, W, signs, lo_ax)
    elif normalize is not None:
        raise ValueError("normalize must be 'auto', 'frames', 'flat', 'trace' or None")
    return Correlation(counts=counts, accidentals=acc, lags=lags, tick=tick, normalize=normalize)


def _n_orderings(same):
    from math import factorial
    out = 1
    for g in set(same):
        out *= factorial(same.count(g))
    return out


def _acc_frames(series, same, cols, shapes, W, signs, lo_ax, lo2, bs, nb, d, n):
    nf = series[0].Nframes
    hs = [_hist_of(s, cols, sh) for s, sh in zip(series, shapes)]
    if lo_ax is not None:                                       # absolute coordinates: outer product
        binned = [_bin_sum(h, np.zeros(d, int), lo2[k * d:(k + 1) * d], bs[k * d:(k + 1) * d],
                           nb[k * d:(k + 1) * d]) for k, h in enumerate(hs)]
        acc = binned[0]
        for b in binned[1:]:
            acc = np.multiply.outer(acc, b)
        # axes are ordered (slot, col) - matches the W layout
        return acc / nf ** (n - 1)
    if n == 2:
        s0 = np.full(d, -1) if signs is None else np.ones(d, int)
        s1 = np.ones(d, int) if signs is None else signs
        h0 = np.flip(hs[0], axis=tuple(i for i in range(d) if s0[i] < 0)) if (s0 < 0).any() else hs[0]
        h1 = np.flip(hs[1], axis=tuple(i for i in range(d) if s1[i] < 0)) if (s1 < 0).any() else hs[1]
        full = np.clip(fftconvolve(h0, h1), 0, None)
        # full index m corresponds to v = m - offset, offset = (L-1) for every flipped factor
        start = np.array([-(shapes[0][i] - 1 if s0[i] < 0 else 0) - (shapes[1][i] - 1 if s1[i] < 0 else 0)
                          for i in range(d)])
        return _bin_sum(full, start, lo2, bs, nb) / nf
    if d != 1:
        raise NotImplementedError("normalize='frames' for n > 2 is implemented for one coordinate")
    # n-fold, 1-D: A(D1..Dm) = sum_t h0(t) prod_k hk(t + Dk) / nf^(n-1), at unit resolution
    L = [len(h) for h in hs]
    ranges = [np.arange(-(L[0] - 1), L[k]) for k in range(1, n)]
    grids = np.meshgrid(*ranges, indexing='ij')
    out = np.zeros(grids[0].shape)
    t = np.arange(L[0])
    for idx in np.ndindex(out.shape):
        prod = hs[0].copy()
        for k in range(1, n):
            sh = t + grids[k - 1][idx]
            ok = (sh >= 0) & (sh < L[k])
            vals = np.zeros(L[0])
            vals[ok] = hs[k][sh[ok]]
            prod *= vals
        out[idx] = prod.sum()
    start = np.array([-(L[0] - 1)] * (n - 1))
    return _bin_sum(out, start, lo2, bs, nb) / nf ** (n - 1)


def _acc_flat(series, same, cols, lags, bs, duration, n, d, W, signs, lo_ax):
    if lo_ax is not None or signs is not None or d != 1:
        raise ValueError("normalize='flat' is for time differences of one coordinate")
    ts = [s.photons[:, cols[0]].astype(np.int64) for s in series]
    if duration is None:
        duration = float(max(t.max() for t in ts if len(t)) - min(t.min() for t in ts if len(t)))
    T = float(duration)
    # distinct photons of repeated series: N (N-1) (N-2) ...
    used = {}
    nprod = 1.0
    for k, g in enumerate(same):
        m = used.get(g, 0)
        nprod *= len(ts[k]) - m
        used[g] = m + 1
    grids = np.meshgrid(*lags, indexing='ij')
    lo = np.zeros(grids[0].shape)
    hi = np.zeros(grids[0].shape)
    for g in grids:
        lo = np.minimum(lo, g)
        hi = np.maximum(hi, g)
    fit = np.clip(T - (hi - lo), 0, None)                       # positions where the tuple fits
    vol = float(np.prod(bs[:n - 1]))
    return nprod * vol * fit / T ** n


def _acc_trace(series, cols, lags, bs, trace_bin, n, d, W, signs, lo_ax):
    if n != 2 or lo_ax is not None or signs is not None or d != 1:
        raise ValueError("normalize='trace' is for pair time differences")
    if not trace_bin:
        raise ValueError("normalize='trace' needs trace_bin")
    B = int(trace_bin)
    ts = [s.photons[:, cols[0]].astype(np.int64) for s in series]
    t0 = min(t.min() for t in ts)
    nbin = int((max(t.max() for t in ts) - t0) // B) + 1
    tr = [np.bincount((t - t0) // B, minlength=nbin).astype(float) for t in ts]
    c = np.clip(fftconvolve(tr[1], tr[0][::-1]), 0, None)       # index m -> lag (m - nbin + 1) * B
    lag_tr = (np.arange(len(c)) - (nbin - 1)) * B
    # pairs per unit lag at lag x ~ c(x / B) / B
    return np.interp(lags[0], lag_tr, c) / B * bs[0]
