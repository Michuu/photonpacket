"""
Time-tag data: the one-dimensional special case of a frameseries.

A :class:`timetags` object is a :class:`~photonpacket.frameseries.frameseries`
with a single coordinate (``photons.shape == (N, 1)``): the arrival time of
each photon *relative to the start of its frame*, in integer clock ticks.
Frames can be

* one single frame spanning the whole acquisition (continuous tags),
* periodic windows (e.g. one per trigger / reference period / TTG "jump"),
* arbitrary gates (``from_gates``).

Because it *is* a frameseries, all the machinery - photon statistics
(``mean``, ``g2``, ...), frame selection, :mod:`photonpacket.coinc` n-fold
coincidences - works unchanged; on top of that there are time-specific
helpers (units, absolute times, delay histograms).

One object holds one detection channel; multi-channel recordings are a
``dict`` ``{channel: timetags}`` (see :mod:`photonpacket.io`).
"""
import numpy as np
from .frameseries import frameseries
from . import kernels as K

__all__ = ['timetags']


class timetags(frameseries):
    """Time tags of one channel, organised in frames.

    Parameters
    ----------
    photons : array_like, shape (N,) or (N, 1)
        tag times relative to the frame start, in ticks
    idxs : array, shape (Nframes+1,)
        frame boundaries into ``photons``
    shape : int or tuple, optional
        extent of the time axis in ticks (frame length); default: ``period``
        if given, else ``max + 1``
    tick : float
        duration of one tick in seconds (default 1.0 = "unit-less")
    period : int, optional
        frame spacing in ticks (needed to reconstruct absolute times when
        there is more than one frame)
    channel : int
        channel label
    """
    _extra_fields = ('tick', 'period', 'channel')

    def __init__(self, photons, idxs, shape=None, cut=True, dtype=None,
                 tick=1.0, period=0, channel=0):
        photons = np.asarray(photons)
        if photons.ndim == 1:
            photons = photons[:, None]
        if dtype is not None:
            photons = photons.astype(dtype, copy=False)
        idxs = np.asarray(idxs)
        if shape is None:
            shape = int(period) if period else (int(photons.max()) + 1 if len(photons) else 1)
        if np.ndim(shape) == 0:
            shape = (int(shape),)
        super().__init__(photons, idxs, tuple(shape), cut=cut, dtype=photons.dtype)
        self.tick = float(tick)
        self.period = int(period)
        self.channel = int(channel)

    def _derive(self, photons, idxs):
        return timetags(photons, idxs, self.shape, cut=False, tick=self.tick,
                        period=self.period, channel=self.channel)

    # ---- construction --------------------------------------------------
    @classmethod
    def from_stamps(cls, stamps, period=None, nframes=None, tick=1.0, channel=0, assume_sorted=False):
        """Build from absolute time stamps (integer ticks).

        With ``period=None`` all tags go in a single frame; otherwise frame
        ``i`` covers ``[i*period, (i+1)*period)`` and tags are stored relative
        to its start.  Empty frames are kept (they matter for statistics).
        """
        ts = np.asarray(stamps)
        if not np.issubdtype(ts.dtype, np.integer):
            raise TypeError('stamps must be integer ticks; scale floating times first')
        if not assume_sorted and len(ts) > 1 and (np.diff(ts.astype(np.int64)) < 0).any():
            ts = np.sort(ts)
        if period is None:
            return cls(ts, np.array([0, len(ts)]), shape=(int(ts[-1]) + 1) if len(ts) else 1,
                       cut=False, tick=tick, channel=channel)
        period = int(period)
        frame = (ts // period).astype(np.int64)
        nf = (int(frame[-1]) + 1 if len(ts) else 0) if nframes is None else int(nframes)
        keep = frame < nf
        counts = np.bincount(frame[keep], minlength=nf)
        return cls((ts[keep] % period), np.r_[0, np.cumsum(counts)], shape=period, cut=False,
                   tick=tick, period=period, channel=channel)

    @classmethod
    def from_frames(cls, rel, frame_ids, nframes=None, shape=None, tick=1.0, period=0, channel=0):
        """Build from tag times relative to their frame plus a frame number per tag
        (``frame_ids`` non-decreasing; gaps become empty frames)."""
        fr = np.asarray(frame_ids, dtype=np.int64)
        if len(fr) > 1 and (np.diff(fr) < 0).any():
            raise ValueError('frame_ids must be non-decreasing')
        nf = (int(fr[-1]) + 1 if len(fr) else 0) if nframes is None else int(nframes)
        counts = np.bincount(fr, minlength=nf)[:nf]
        n = counts.sum()
        return cls(np.asarray(rel)[:n], np.r_[0, np.cumsum(counts)], shape=shape, cut=False,
                   tick=tick, period=period, channel=channel)

    @classmethod
    def from_windows(cls, stamps, starts, stops, tick=1.0, channel=0):
        """Frames defined by windows ``[starts[i], stops[i])`` (ticks, may differ in length).

        Use for gating, e.g. a window after every trigger.  Tags outside every
        window are dropped; each frame's tags are relative to its window start
        and ``shape`` is the longest window.  Windows must be sorted by start; if
        they overlap, a tag appears in every frame whose window contains it.
        """
        ts = np.asarray(stamps).astype(np.int64)
        starts = np.asarray(starts, dtype=np.int64)
        stops = np.asarray(stops, dtype=np.int64)
        if (stops < starts).any() or (len(starts) > 1 and (np.diff(starts) < 0).any()):
            raise ValueError('windows must be sorted by start and have stop >= start')
        lo = np.searchsorted(ts, starts, 'left')
        hi = np.searchsorted(ts, stops, 'left')
        counts = hi - lo
        sel = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]) if counts.sum() else np.empty(0, int)
        rel = ts[sel] - np.repeat(starts, counts)
        length = int((stops - starts).max()) if len(starts) else 1
        return cls(rel, np.r_[0, np.cumsum(counts)], shape=length, cut=False, tick=tick, channel=channel)

    @classmethod
    def from_gates(cls, stamps, starts, length, tick=1.0, channel=0):
        """Frames of equal ``length`` ticks starting at ``starts`` (see :meth:`from_windows`)."""
        starts = np.asarray(starts, dtype=np.int64)
        if len(starts) > 1 and (np.diff(starts) < length).any():
            raise ValueError('gates overlap or are not sorted')
        return cls.from_windows(stamps, starts, starts + int(length), tick, channel)

    # ---- time helpers --------------------------------------------------
    def absolute(self):
        """Absolute tag times in ticks (int64 array); needs ``period`` if Nframes > 1."""
        t = self.photons[:, 0].astype(np.int64)
        if self.Nframes > 1:
            if not self.period:
                raise ValueError('absolute times of a multi-frame series need `period`')
            t = t + np.repeat(np.arange(self.Nframes, dtype=np.int64) * self.period, self.N)
        return t

    def seconds(self):
        """Absolute tag times in seconds."""
        return self.absolute() * self.tick

    @property
    def duration(self):
        """Covered time in ticks (frames * period, or frame length for one frame)."""
        return self.Nframes * (self.period or int(self.shape[0]))

    def rate(self):
        """Mean count rate in Hz (needs a physical ``tick``)."""
        return self.N.sum() / (self.duration * self.tick)

    def histogram(self, binsize=1):
        """Counts versus time within the frame, ``binsize`` ticks per bin."""
        nb = -(-int(self.shape[0]) // binsize)
        return np.bincount(self.photons[:, 0].astype(np.int64) // binsize, minlength=nb)[:nb]

    # ---- delay statistics ---------------------------------------------
    def crosscorr(self, other=None, binwidth=1, maxlag=100, normalize=False):
        """Histogram of delays ``t_other - t_self`` (cross-correlation).

        Parameters
        ----------
        other : timetags, optional
            second channel; ``None`` = auto-correlation of this channel
        binwidth : int
            bin width in ticks
        maxlag : int
            half-width of the lag window in bins (``2*maxlag+1`` bins)
        normalize : bool
            return g2(tau): counts divided by the expectation for
            uncorrelated tags (needs equal ``period``/duration)

        Returns
        -------
        lags : ndarray (in ticks, bin centres)
        counts : ndarray
        """
        same = other is None or other is self
        o = self if same else other
        a, b = np.sort(self.absolute()), np.sort(o.absolute())
        hist = np.zeros(2 * maxlag + 1, np.int64)
        K.corr_hist_sorted(a, b, int(binwidth), int(maxlag), hist, same)
        lags = np.arange(-maxlag, maxlag + 1) * binwidth
        if not normalize:
            return lags, hist
        T = min(self.duration, o.duration)
        n1, n2 = len(a), len(b)
        expected = n1 * (n2 - (1 if same else 0)) * binwidth / T
        return lags, hist / expected

    def autocorr(self, binwidth=1, maxlag=100, normalize=False):
        """Auto-correlation; see :meth:`crosscorr`."""
        return self.crosscorr(None, binwidth, maxlag, normalize)

    # ---- re-framing ----------------------------------------------------
    def reframe(self, period=None, nframes=None):
        """Re-cut the same tags into frames of ``period`` ticks (``None`` = one frame)."""
        return timetags.from_stamps(self.absolute(), period, nframes, self.tick, self.channel,
                                    assume_sorted=True)

    def __repr__(self):
        return '<timetags ch=%d: %d tags in %d frames, tick=%g s>' % (
            self.channel, len(self.photons), self.Nframes, self.tick)
