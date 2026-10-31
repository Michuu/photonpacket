"""
Time stamps stored as arrays: transition records (HDF5) and plain stamp arrays (zarr).

``h5`` - transition records (photocorr-fock / ``timestamp_analysis``)
    An HDF5 file with the datasets ``prev_states``, ``next_states`` (unsigned
    bit masks of the input channels before / after each transition) and
    ``stamps`` (clock ticks, default 125 MHz).  A channel *rises* at a stamp
    where its bit is 0 in ``prev_states`` and 1 in ``next_states``; it
    *falls* in the opposite case.  One stamp can carry several channels.

``zarr`` - one sorted array of stamps per channel (e.g. decoded ID900 stamps, hot-rydvac)
    A zarr group with ``arr_0``, ``arr_1``, ... of ``uint64`` picoseconds.

The optional dependencies ``h5py`` and ``zarr`` are imported on demand
(``pip install photonpacket[h5]`` / ``[zarr]``).
"""
import numpy as np

from ..timetags import timetags

__all__ = ['transitions_to_timetags', 'read_transitions_h5', 'read_zarr_stamps', 'sync_pps', 'detect_clock']


def transitions_to_timetags(prevs, nows, stamps, channels=4, f_clock=125e6, edge='rise'):
    """Split transition records into one :class:`timetags` per channel.

    Parameters
    ----------
    prevs, nows : unsigned integer arrays
        channel bit masks before and after each transition
    stamps : integer array
        clock ticks of the transitions (must be sorted)
    channels : int
        number of input channels (bit ``c`` is channel ``c``)
    f_clock : float
        clock frequency in Hz; the tag ``tick`` is ``1/f_clock``
    edge : {'rise', 'fall', 'both'} or tuple of them
        with a tuple, e.g. ``('rise', 'fall')``, the result is keyed ``(channel, edge)``

    Returns
    -------
    dict ``{channel: timetags}`` (single frame spanning the whole recording)
    """
    if isinstance(edge, (tuple, list)):
        out = {}
        for e in edge:
            for c, tt in transitions_to_timetags(prevs, nows, stamps, channels, f_clock, e).items():
                out[(c, e)] = tt
        return out
    prevs, nows = np.asarray(prevs), np.asarray(nows)
    if prevs.dtype.kind != 'u' or nows.dtype.kind != 'u':
        raise ValueError('transition states must be unsigned integers')
    stamps = np.asarray(stamps).astype(np.int64, copy=False)
    if not (prevs.shape == nows.shape == stamps.shape):
        raise ValueError('prev_states, next_states and stamps differ in length')
    if len(stamps) > 1 and (np.diff(stamps) < 0).any():
        raise ValueError('stamps are not sorted')
    if edge not in ('rise', 'fall', 'both'):
        raise ValueError("edge must be 'rise', 'fall' or 'both'")
    out = {}
    for c in range(channels):
        m = prevs.dtype.type(1 << c)
        was, now = (prevs & m) != 0, (nows & m) != 0
        sel = {'rise': ~was & now, 'fall': was & ~now, 'both': was != now}[edge]
        out[c] = timetags.from_stamps(stamps[sel] - stamps[0] if len(stamps) else stamps,
                                      tick=1.0 / f_clock, channel=c, assume_sorted=True)
    return out


def detect_clock(stamps, prevs, nows, pps):
    """Clock frequency from the spacing of the PPS rising edges (2 significant digits), or None."""
    m = np.asarray(prevs).dtype.type(1 << pps)
    rises = np.asarray(stamps)[((prevs & m) == 0) & ((nows & m) != 0)]
    if len(rises) < 3:
        return None
    spacing = float(np.median(np.diff(rises.astype(np.int64))))
    return float('%.2g' % spacing) if spacing > 0 else None


def read_transitions_h5(path, channels=4, f_clock=None, edge='rise', swap_states=False, pps=3):
    """Read a transition-record HDF5 file; see :func:`transitions_to_timetags`.

    ``f_clock=None`` detects the clock from the PPS channel ``pps`` (one pulse
    per second: 1 GHz for the cs-paper files, 125 MHz for older cards); pass it
    explicitly for files without PPS.

    ``swap_states=True`` exchanges the roles of ``prev_states`` and ``next_states``.  Files
    from some acquisition versions have them the wrong way round (the analysis scripts of the
    Fock-state experiments load them swapped): if rising edges look like falling edges, set it.

    Stamps are made relative to the first transition so they stay small
    integers; the offset is kept in each result's ``t0`` attribute (ticks), so
    ``tags.absolute() + tags.t0`` is the device time (e.g. UTC nanoseconds).
    """
    try:
        import h5py
    except ImportError as e:
        raise ImportError('reading .h5 stamps needs h5py: pip install h5py') from e
    with h5py.File(path, 'r') as f:
        prevs, nows, stamps = f['prev_states'][()], f['next_states'][()], f['stamps'][()]
    if swap_states:
        prevs, nows = nows, prevs
    prevs, nows, stamps = prevs.ravel(), nows.ravel(), stamps.ravel()
    if f_clock is None:
        f_clock = detect_clock(stamps, prevs, nows, pps) if pps is not None and pps < channels else None
        if f_clock is None:
            raise ValueError('%s: no PPS on channel %s to detect the clock; pass f_clock=' % (path, pps))
    out = transitions_to_timetags(prevs, nows, stamps, channels, f_clock, edge)
    for tt in out.values():
        tt.t0 = int(stamps[0]) if stamps.size else 0
    return out


def sync_pps(*devices, pps=3, order=8, max_offset=0.05):
    """Put recordings of several time taggers on one drift-free time axis using their PPS inputs.

    Each device's clock drifts (ppm level).  Its PPS rising edges must fall on
    whole seconds, so a polynomial fit of the PPS error versus time is
    subtracted from every stamp of that device (the method of
    ``timestamp_analysis.double_trace.synchronize_dataset``).

    Parameters
    ----------
    *devices : dict ``{channel: timetags}``
        as returned by :func:`read_transitions_h5`, one per time tagger
    pps : key
        key of the PPS *rising edges* in every device dict: the channel number, or
        ``(channel, 'rise')`` when the devices were read with ``edge=('rise', 'fall')``
    order : int
        polynomial order of the drift model
    max_offset : float
        largest acceptable offset (s) between the first PPS edge and a whole second

    Returns
    -------
    list of dicts ``{channel: timetags}`` on a common origin: ``t0`` (ticks) is the
    same for all results and is a whole second of the device time scale.
    """
    import numpy.polynomial as npp
    synced, starts = [], []
    for dev in devices:
        first = next(iter(dev.values()))
        tick, t0 = first.tick, int(getattr(first, 't0', 0))
        f = round(1 / tick)
        p_abs = dev[pps].absolute() + t0                          # int64 device ticks
        if len(p_abs) < order + 2:
            raise ValueError('too few PPS edges (%d) for order %d' % (len(p_abs), order))
        sec0 = (p_abs[0] + f // 2) // f                           # whole second nearest the first PPS
        off0 = (p_abs[0] - sec0 * f) * tick
        if abs(off0) > max_offset:
            raise ValueError('first PPS is %.3g s away from a whole second; check the clock' % off0)
        rel = p_abs - sec0 * f                                    # ticks since that second (small)
        seconds = np.round(rel * tick)                            # the second each pulse marks
        err = rel * tick - seconds                                # clock error at each pulse (s)
        x0 = rel[0] * tick
        poly = npp.Polynomial.fit(rel * tick - x0, err, order)
        lin = poly.convert().coef
        if len(lin) > 1 and abs(lin[1]) > 1e-4:
            raise ValueError('unrealistic clock drift %.3g; wrong f_clock?' % lin[1])
        out = {}
        for ch, tt in dev.items():
            r = tt.absolute() + getattr(tt, 't0', t0) - sec0 * f  # small int64
            corr = np.round(poly(r * tick - x0) / tick).astype(np.int64)
            out[ch] = r - corr                                    # ticks since sec0, drift-free
        synced.append((out, tick, sec0 * f, dev))
        starts.append(sec0 * f)
    origin = min(starts)
    result = []
    for out, tick, base, dev in synced:
        res = {}
        for ch, t in out.items():
            tt = timetags.from_stamps(t + (base - origin), tick=tick, assume_sorted=True,
                                      channel=ch[0] if isinstance(ch, tuple) else ch)
            tt.t0 = origin
            res[ch] = tt
        result.append(res)
    return result


def read_zarr_stamps(path, arrays=None, tick=1e-12, limit=None):
    """Read per-channel stamp arrays from a zarr group.

    Parameters
    ----------
    arrays : list of str, optional
        array names (default: ``arr_0``, ``arr_1``, ... in order)
    tick : float
        seconds per stored unit (default 1 ps)
    limit : int, optional
        read only the first ``limit`` stamps of each array (recordings can hold 10^8+)

    Returns
    -------
    list of :class:`timetags`, one per array (channel = position in the list)
    """
    try:
        import zarr
    except ImportError as e:
        raise ImportError('reading zarr stamps needs zarr: pip install zarr') from e
    group = zarr.open_group(str(path), mode='r')
    names = arrays or sorted((k for k in group.array_keys() if k.startswith('arr_')),
                             key=lambda k: int(k[4:]))
    out = []
    for ch, name in enumerate(names):
        stamps = np.asarray(group[name][:limit] if limit else group[name][:])
        if stamps.dtype == np.uint64:
            stamps = stamps.view(np.int64)       # avoids wrap-around in delay differences
        out.append(timetags.from_stamps(stamps, tick=tick, channel=ch, assume_sorted=True))
    return out
