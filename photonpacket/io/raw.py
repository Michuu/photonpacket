"""
Raw binary dumps of the older setups (``.dat`` files of the QOSW experiments).

Besides the camera photon files (see :mod:`photonpacket.io.lv`), ``.dat`` has been used for

``array`` - a 2-D float array
    ``>i4 rows, >i4 cols`` followed by ``rows*cols`` big-endian ``f8`` (row-major):
    averaged camera images, scope traces, ...

``bits`` - a digital channel stream
    one ``u1`` per clock cycle; bit ``k`` of a sample says that channel ``k`` fired
    in that cycle.  Zero samples (nothing fired) usually dominate.
"""
import os

import numpy as np

from .. import kernels as K
from ..timetags import timetags

__all__ = ['read_array', 'read_bits', 'sniff_dat']


def read_array(path):
    """Read a ``>i4`` shape + ``>f8`` data file into a 2-D float array."""
    with open(path, 'rb') as f:
        rows, cols = np.fromfile(f, '>i4', 2)
        data = np.fromfile(f, '>f8', int(rows) * int(cols))
    if data.size != rows * cols:
        raise ValueError('%s: header says %dx%d but the file holds only %d values'
                         % (path, rows, cols, data.size))
    return data.reshape(int(rows), int(cols)).astype(np.float64)


def read_bits(path, bits=None, tick=1.0, msb_first=False):
    """Read a digital bit stream into one :class:`timetags` per channel.

    Parameters
    ----------
    bits : iterable of int, optional
        bit numbers to extract (default: every bit that is ever set)
    tick : float
        seconds per sample (clock period)
    msb_first : bool
        number channels from the most significant bit (the convention of the
        ``'01100000'``-style masks used in the old analysis scripts, where the
        first character is channel 0); default is bit 0 = least significant

    Returns
    -------
    dict ``{channel: timetags}``; a tag's time is the sample index in ticks, so
    photons on different channels in the same sample have identical times.
    """
    data = np.fromfile(path, dtype='u1')
    if bits is None:
        bits = [b for b in range(8) if (data & (1 << b)).any()]
        if msb_first:
            bits = [7 - b for b in bits]
    out = {}
    for ch in bits:
        b = 7 - ch if msb_first else ch
        idx = np.flatnonzero(data & (1 << b)).astype(np.int64)
        tt = timetags.from_stamps(idx, tick=tick, channel=ch, assume_sorted=True)
        tt.shape = (len(data),)
        out[ch] = tt
    return out


def sniff_dat(path):
    """Decide what a ``.dat`` file contains: ``'pnn'`` (camera photons), ``'array'`` or ``'bits'``.

    A camera file is a chain of ``nph, nc`` blocks that exactly tiles the file with a small
    ``nc``; a float array has size ``8 + 8*rows*cols``.  Anything else is a bit stream only
    if it is *not* plausibly one of the structured formats - ambiguous files raise.
    """
    size = os.path.getsize(path)
    if size >= 8:
        buf = np.fromfile(path, np.uint8, count=min(size, 1 << 26))
        if size <= len(buf):                      # whole file in memory: exact check
            nph, off, nc, nb = K.scan_blocks(buf, 0)
            if nb and 1 <= nc <= 16 and (off[-1] + 2 * nph[-1] * nc) == size:
                return 'pnn'
        rows, cols = np.frombuffer(buf[:8].tobytes(), '>i4')
        if rows > 0 and cols > 0 and size == 8 + 8 * int(rows) * int(cols):
            return 'array'
        if size > len(buf):
            return 'pnn'                          # too big to check; cameras produce the big files
    raise ValueError('%s: cannot tell the .dat flavour; pass fmt= (pnn, array or bits)' % path)
