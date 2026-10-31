"""
TTG (time-tag generator) files.

Record layouts (all big-endian):

========  =======================================================
name      fields
========  =======================================================
``ttg``   ``edge u1, njump u2, njumpT u2, tim u2``  (7 bytes, original)
``ttg2``  ``edge u1, njump u4, njumpT u2, tim u2``  (9 bytes, extended counter)
========  =======================================================

* ``edge``   - bit mask of the channel(s) that fired (bit 0 = 1, bit 1 = 2, ...)
* ``njump``  - free-running frame ("jump") counter; 16 bit and therefore wrapping
  in ``ttg``, which is why consecutive records must be unwrapped
* ``njumpT`` - secondary counter (kept as an extra column on request)
* ``tim``    - tag time within the frame, units of :data:`TTG_TICK` seconds
"""
import numpy as np

from .. import kernels as K
from ..timetags import timetags

__all__ = ['TTG_DTYPE', 'TTG2_DTYPE', 'TTG_TICK', 'read_ttg', 'ttg_to_timetags']

TTG_DTYPE = np.dtype([('edge', '>u1'), ('njump', '>u2'), ('njumpT', '>u2'), ('tim', '>u2')])
TTG2_DTYPE = np.dtype([('edge', '>u1'), ('njump', '>u4'), ('njumpT', '>u2'), ('tim', '>u2')])
TTG_TICK = 12.5e-9   # seconds per `tim` unit


def _plausibility(rec):
    """Score in [0, 2]: how much ``rec`` looks like genuine TTG records.

    Real records have a small non-zero ``edge`` bit mask and a frame counter
    that advances in small steps; a misaligned parse gives neither.
    """
    if len(rec) < 2:
        return 0.0
    edge_ok = np.mean((rec['edge'] > 0) & (rec['edge'] < 16))
    modulus = 1 << (8 * rec.dtype['njump'].itemsize)
    step = np.diff(rec['njump'].astype(np.int64)) % modulus
    return float(edge_ok + np.mean(step < 4096))


def read_ttg(path, extended=None):
    """Read a TTG file into a structured array.

    ``extended=None`` detects the layout: by file size when only one record
    size divides it, otherwise by parsing the start of the file both ways and
    keeping the interpretation that looks like real records.
    """
    import os
    size = os.path.getsize(path)
    if extended is None:
        d7, d9 = size % TTG_DTYPE.itemsize == 0, size % TTG2_DTYPE.itemsize == 0
        if d7 != d9:
            extended = d9
        else:
            head = np.fromfile(path, np.uint8, count=min(size, 63 * 4096))
            n = len(head) // 63 * 63
            s7 = _plausibility(np.frombuffer(head[:n].tobytes(), TTG_DTYPE)) if d7 else 0
            s9 = _plausibility(np.frombuffer(head[:n].tobytes(), TTG2_DTYPE)) if d9 else 0
            if max(s7, s9) < 1.5 or abs(s7 - s9) < 0.3:
                raise ValueError('cannot tell ttg from ttg2 (%d bytes, scores %.2f / %.2f); '
                                 'pass extended=' % (size, s7, s9))
            extended = s9 > s7
    return np.fromfile(path, dtype=TTG2_DTYPE if extended else TTG_DTYPE)


def ttg_to_timetags(rec, edges=None, tick=TTG_TICK, extras=False, subframes=None, njump_modulus=None):
    """Split TTG records into per-channel :class:`timetags`.

    Frames are the unwrapped ``njump`` values, so frames without a tag on a
    given channel are kept as empty frames and all channels share the same
    frame numbering.

    Parameters
    ----------
    rec : structured array from :func:`read_ttg`
    edges : iterable of int, optional
        channel bit values to extract (default: every bit present)
    tick : float
        seconds per ``tim`` unit
    extras : bool
        if True the photons get extra columns ``(tim, njump, njumpT)``
        (``d=3``) like the former prototype; default is pure ``d=1`` tags
    subframes : int or 'auto', optional
        split every ``njump`` frame into sub-frames numbered by ``njumpT``:
        frame = unwrapped ``njump * subframes + njumpT``.  ``'auto'`` uses
        ``max(njumpT) + 1``.  Default: frames are ``njump`` alone.
    njump_modulus : int, optional
        wrap-around period of the ``njump`` counter (default ``2**16`` for
        ``ttg``, ``2**32`` for ``ttg2``).  Older analysis code used ``65535``;
        pass that to reproduce it.

    Returns
    -------
    dict ``{edge_bit: timetags}``
    """
    modulus = njump_modulus or 1 << (8 * rec.dtype['njump'].itemsize)
    frame = K.unwrap_counter(rec['njump'].astype(np.int64), modulus)
    frame = frame - (frame[0] if len(frame) else 0)
    if subframes is not None:
        sub = rec['njumpT'].astype(np.int64)
        nsub = int(sub.max()) + 1 if subframes == 'auto' else int(subframes)
        if len(sub) and sub.max() >= nsub:
            raise ValueError('njumpT reaches %d, more than subframes=%d' % (sub.max(), nsub))
        frame = frame * nsub + sub
        frame = frame - (frame[0] if len(frame) else 0)
        if len(frame) > 1 and (np.diff(frame) < 0).any():
            raise ValueError('njumpT is not ordered within njump frames; subframes cannot be used')
    nfr = int(frame[-1]) + 1 if len(frame) else 0
    if edges is None:
        present = np.bitwise_or.reduce(rec['edge']) if len(rec) else 0
        edges = [1 << b for b in range(8) if present & (1 << b)]
    out = {}
    for e in edges:
        m = (rec['edge'] & e) != 0
        if extras:
            ph = np.stack([rec['tim'][m], rec['njump'][m], rec['njumpT'][m]], 1)
        else:
            ph = rec['tim'][m].astype(np.uint16)
        tt = timetags.from_frames(ph, frame[m], nframes=nfr, shape=1 << 16, tick=tick,
                                  period=0, channel=int(np.log2(e)))
        out[e] = tt
    return out
