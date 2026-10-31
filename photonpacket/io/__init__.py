"""
Readers for the data formats used in the lab, and format detection.

=========  ============================================  =======================
format     what                                          result
=========  ============================================  =======================
``pnn``    LabVIEW v2.1 interleaved camera photons       frameseries (d=2..8)
``split``  LabVIEW json 3.05/20.01, indexes + positions  frameseries (d=2)
``ttg``    7/9-byte TTG records (edge, njump, ...)       ``{edge: timetags}``
``array``  ``>i4`` shape + ``>f8`` data (old ``.dat``)   2-D ndarray
``bits``   ``u1`` digital channel stream (old ``.dat``)  ``{channel: timetags}``
``h5``     HDF5 transition records (prev/next/stamps)    ``{channel: timetags}``
``zarr``   zarr group of per-channel stamp arrays        list of timetags
``npz``    ``frameseries.store`` archives                frameseries / timetags
=========  ============================================  =======================

Measurement series ``<name>-sr<N>.*`` are handled by :class:`scan`.

Use :func:`read` for one-call loading with automatic format detection::

    fs = pp.io.read('run12.pnn')              # camera photons
    tags = pp.io.read('run12.ttg')            # {1: timetags, 2: timetags}
    tags = pp.io.read('raw.zarr')             # [timetags, timetags] (e.g. ID900 stamps)
"""
import os

from .lv import read_v21, read_split, read_raw4, MODES, mode_mask   # noqa: F401
from .ttg import read_ttg, ttg_to_timetags, TTG_DTYPE, TTG2_DTYPE, TTG_TICK  # noqa: F401
from .raw import read_array, read_bits, sniff_dat   # noqa: F401
from .stamps import transitions_to_timetags, read_transitions_h5, read_zarr_stamps, sync_pps   # noqa: F401
from .metadata import Metadata, read_metadata, parse_filename, read_ts   # noqa: F401
from .scan import scan   # noqa: F401

__all__ = ['read', 'detect_format', 'FORMATS']

#: extension -> format name
FORMATS = {'.pnn': 'pnn', '.ttg': 'ttg',
           '.npz': 'npz', '.fs': 'npz', '.h5': 'h5', '.hdf5': 'h5', '.zarr': 'zarr'}


def detect_format(path):
    """Guess the format of ``path`` from its extension (and sidecar json).

    Raises ``ValueError`` if it cannot be decided - pass ``fmt=`` to
    :func:`read` explicitly then.
    """
    ext = os.path.splitext(str(path))[1].lower()
    if ext == '.dat':
        return sniff_dat(path)
    if ext in FORMATS:
        return FORMATS[ext]
    if ext == '.json':
        return 'split'
    raise ValueError('unknown file type %r; pass fmt= (one of: pnn, split, ttg, h5, zarr, array, bits, npz)' % ext)


def read(path, fmt=None, **kwargs):
    """Load ``path`` and return the natural Python object for its format.

    The result carries a ``.metadata`` attribute (:class:`Metadata`: shape,
    frame count, file-name attributes, raw sidecar) wherever the format has any.

    Extra keyword arguments go to the format reader:
    ``pnn``/``split`` -> :meth:`photonpacket.file.read` arguments (``div``,
    ``Nframes``, ``mode``...), ``ttg`` -> ``extended``, ``edges``, ``tick``,
    ``extras``; ``h5`` -> ``channels``, ``f_clock``,
    ``edge``, ``swap_states``, ``pps``; ``bits`` -> ``bits``, ``tick``, ``msb_first``; ``zarr`` -> ``arrays``, ``tick``, ``limit``.
    """
    fmt = fmt or detect_format(path)
    if fmt in ('pnn', 'split'):
        from ..file import file
        return file.read(path, **kwargs).getframeseries()
    if fmt == 'npz':
        from ..frameseries import loadfs
        return loadfs(path, **kwargs)
    md = read_metadata(path)
    if fmt == 'ttg':
        ext = kwargs.pop('extended', None)
        res = ttg_to_timetags(read_ttg(path, ext), **kwargs)
        for tt in res.values():
            tt.metadata = md
        return res
    if fmt == 'array':
        return read_array(path)
    if fmt == 'bits':
        res = read_bits(path, **kwargs)
        for tt in res.values():
            tt.metadata = md
        return res
    if fmt == 'h5':
        res = read_transitions_h5(path, **kwargs)
        for tt in res.values():
            tt.metadata = md
        return res
    if fmt == 'zarr':
        res = read_zarr_stamps(path, **kwargs)
        for tt in res:
            tt.metadata = md
        return res
    raise ValueError('unknown format %r' % fmt)
