"""
Measurement scans: series of files ``<name>-sr<N>.<ext>``.

The acquisition software saves every step ("sr" = sequence run) of a scan as
its own data file with its own metadata sidecar, optionally plus
``<name>_sequence.npy`` with the commands sent for each step.  :class:`scan`
collects such a series in numeric order and gives access to the scanned
control values::

    s = pp.io.scan('/data/2508 gemg2_dens', 'scan_wr')
    delay = s.values('mot_fpga2cl3.vi::::Tab Control[0]::DDS2 CH3::dds2 CH3\\npulses',
                     key=lambda v: v[0][3]['delay'])
    for value, runs in s.groups(delay).items():      # repeated scan points together
        tags = [s.read(i) for i in runs]
"""
import os
import re

import numpy as np

from .metadata import read_metadata

__all__ = ['scan']

_SR = re.compile(r'-sr(\d+)$')
_DATA_EXT = ('.pnn', '.dat', '.ttg', '.h5', '.zarr')


class scan:
    """A series of measurement files ``<name>-sr<N>.<ext>`` in ``folder``.

    Parameters
    ----------
    folder : str or path
    name : str
        file name stem before ``-sr<N>``
    ext : str, optional
        data file extension (default: the most common data extension present)

    Attributes
    ----------
    sr : list of int
        run numbers, ascending
    paths : list of str
        data files in the same order
    """

    def __init__(self, folder, name, ext=None):
        self.folder, self.name = str(folder), name
        found = {}
        for fn in os.listdir(self.folder):
            stem, e = os.path.splitext(fn)
            m = _SR.search(stem)
            if m and stem[:m.start()] == name and e.lower() in _DATA_EXT:
                found.setdefault(e.lower(), []).append((int(m.group(1)), os.path.join(self.folder, fn)))
        if not found:
            raise FileNotFoundError('no %s-sr<N> data files in %s' % (name, self.folder))
        if ext is None:
            ext = max(found, key=lambda k: len(found[k]))
        ext = ext if ext.startswith('.') else '.' + ext
        runs = sorted(found.get(ext.lower(), []))
        self.ext = ext
        self.sr = [r for r, _ in runs]
        self.paths = [p for _, p in runs]
        self._md = {}

    def __len__(self):
        return len(self.paths)

    def __iter__(self):
        return iter(zip(self.sr, self.paths))

    def __repr__(self):
        return '<scan %s: %d runs (sr %s..%s), %s>' % (
            self.name, len(self), self.sr[0], self.sr[-1], self.ext)

    def read(self, i, **kwargs):
        """Load run number ``i`` (position in the scan, not the sr number) with :func:`photonpacket.io.read`."""
        from . import read
        return read(self.paths[i], **kwargs)

    def metadata(self, i):
        """:class:`~photonpacket.io.metadata.Metadata` of run ``i`` (cached)."""
        if i not in self._md:
            self._md[i] = read_metadata(self.paths[i])
        return self._md[i]

    def sequence(self, allow_pickle=False):
        """The commands of ``<name>_sequence.npy`` (one list per scan step).

        The file is a pickled object array; unpickling runs code, so it is only
        loaded with ``allow_pickle=True`` - for files you trust.
        """
        path = os.path.join(self.folder, self.name + '_sequence.npy')
        if not allow_pickle:
            raise ValueError('%s is a pickle: pass allow_pickle=True if you trust it' % path)
        return np.load(path, allow_pickle=True)

    def values(self, ctrl_path, key=None, sequence=None):
        """The value of control ``ctrl_path`` for every run.

        Taken from each run's metadata (json ``rcv_ack`` controls); runs whose
        metadata lacks it fall back to ``sequence`` (from :meth:`sequence`), step
        ``sr % len(sequence)``.  ``key`` maps the raw value to what you need,
        e.g. ``key=lambda v: v[0][3]['delay']``.
        """
        out = []
        for i, sr in enumerate(self.sr):
            v = self.metadata(i).controls.get(ctrl_path)
            if v is None and sequence is not None:
                for cmd in sequence[sr % len(sequence)]:
                    if cmd['ctrl_path'] == ctrl_path:
                        v = cmd['Value']
            out.append(key(v) if (key is not None and v is not None) else v)
        return out

    def groups(self, values, decimals=12):
        """Indices of runs sharing a value: ``{value: [i, ...]}`` in ascending value order.

        Floats are rounded to ``decimals`` so that repeated scan points match.
        """
        g = {}
        for i, v in enumerate(values):
            k = round(v, decimals) if isinstance(v, float) else v
            g.setdefault(k, []).append(i)
        return dict(sorted(g.items()))
