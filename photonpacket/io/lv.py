"""
LabVIEW camera-photon file formats (the "photon finder" outputs).

``pnn`` (v2.1, interleaved)
    Body of repeated blocks ``>i4 nph, >i4 nc`` followed by ``nph*nc`` ``>u2``
    values - one block per camera frame, ``nc`` numbers per photon (x, y of
    the fit, then optionally step/value/maximum columns, see
    :data:`MODES`).  Parameters sit in a ``.json``/``.xml`` next to it.

split (LabVIEW json 3.05 / 20.01)
    Two raw files named in the json: ``indexes`` (``>i4`` pairs
    ``nph, cumulative_count``) and ``positions`` (``>u2`` pairs x, y).

``raw4`` (legacy)
    ``>u2`` stream of ``x0, nph, y0, nc`` headers - see
    :func:`photonpacket.kernels.scan_index_words`.
"""
import numpy as np

from .. import kernels as K
from ..message import message

__all__ = ['MODES', 'mode_mask', 'read_v21', 'read_split', 'read_raw4']

#: columns of a v2.1 photon record kept for each ``mode=`` (None = slice/mask)
MODES = {
    'fit': slice(None, 2),
    'max': slice(6, 8),
    'fit_step_max': np.array([1, 1, 1, 0, 0, 0, 1, 1], bool),
    'fit_step_val_max': np.array([1, 1, 1, 1, 0, 0, 1, 1], bool),
    'all': np.ones(8, bool),
    'ttg': slice(None, 4),
}


def mode_mask(mode):
    """Column selector for a read ``mode``; raises ValueError for unknown modes."""
    try:
        return MODES[mode]
    except KeyError:
        raise ValueError('invalid mode %r, available: %s' % (mode, ', '.join(MODES))) from None


def read_v21(path, mask=slice(None, 2), maxframes=-1):
    """Read an interleaved v2.1 file.

    Returns ``(photons, idxs)`` with ``photons`` of dtype ``uint16`` and shape
    ``(N, ncols_selected)``.  A truncated last block is ignored.  The file is
    memory-mapped, so reading the first ``maxframes`` frames of a multi-GB file
    only touches the bytes it needs.
    """
    import os
    if os.path.getsize(path) == 0:
        return np.empty((0, 2), np.uint16)[:, mask], np.zeros(1, np.int64)
    buf = np.memmap(path, np.uint8, mode='r')
    nph, off, nc, nb = K.scan_blocks(buf, int(maxframes) if maxframes and maxframes > 0 else 0)
    total = int(nph.sum())
    out = np.empty((total, max(nc, 0)), np.uint16)
    if nb:
        K.gather_blocks(buf, nph, off, nc, out)
    message("\nRead %d frames" % nb, 1)
    return out[:, mask], np.r_[0, np.cumsum(nph)]


def read_split(indexes, positions, chunk=8 << 20):
    """Read the two-file (indexes + positions) format. Returns ``(photons, idxs)``."""
    message('loading idxs ' + str(indexes), 2, False)
    with open(indexes, 'rb') as f:
        data = np.frombuffer(f.read(), '>i4')
    nph, cum = data.reshape((2, -1), order='F')
    idxs = np.insert(cum, 0, 0)
    message('loading photons ' + str(positions), 2, False)
    nbytes = 4 * int(idxs[-1])
    parts, pos = [], 0
    with open(positions, 'rb') as f:
        while pos < nbytes:
            nb = min(chunk, nbytes - pos)
            parts.append(f.read(nb))
            pos += nb
            message("\rnframes=%gk, nphotons=%gk  %dMB" % (len(idxs) / 1e3, idxs[-1] / 1e3, pos >> 20), 1)
    photons = np.frombuffer(b''.join(parts), '>u2').reshape((-1, 2)).astype(np.uint16)
    message('\n', 2)
    return photons, idxs


def read_raw4(path):
    """Legacy ``x0, nph, y0, nc`` word stream. Returns ``(word_idxs, nc)``."""
    words = np.fromfile(path, '>u2')
    idxs, nc = K.scan_index_words(words)
    return idxs, int(nc)
