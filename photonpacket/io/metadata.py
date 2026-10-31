"""
Metadata of photon files, across all generations of the acquisition software.

Where the information lives has changed over the years; :func:`read_metadata`
looks in all of these and returns one normalised :class:`Metadata`:

=================  =====================================================
generation         source
=================  =====================================================
newest             ``<name>.json`` version 20.xx (``ROI`` in ``other``)
                   or 3.xx (``save_params.ROI``, ``nframes``), or 1.x
                   control acknowledgements (``rcv_ack``, TTG files)
older              ``<name>.xml`` LabVIEW cluster dump (``ROI``, ``Nf``)
oldest             only the file name: ``...-fs512x512-Nf10k-...``
=================  =====================================================

Two more kinds of information are collected when present:

* ``controls`` - the LabVIEW control values a json reports in its ``rcv_ack``
  block (``{ctrl_path: value}``, e.g. pulse delays of a scan step);
* ``timestamps`` - ``<name>.ts``: big-endian ``u32`` LabVIEW times (seconds since
  1904) written per saved chunk, as ``datetime64[s]``.

The file name is *always* parsed too (``Metadata.attrs``), so values that a
newer sidecar does not carry can still be taken from the name.  File-name
syntax: ``-fs<X>x<Y>`` (frame shape) and ``-<key><number>[SI prefix]``,
e.g. ``-Nf10k`` or ``-nf10k`` = 10000 frames, ``-T5m`` = 5e-3.
"""
import os
import re
from dataclasses import dataclass, field

import numpy as np

from ..helpers import siprefix
from ..message import message

__all__ = ['Metadata', 'read_metadata', 'parse_filename', 'read_ts', 'controls_from_ack']

_ATTR = re.compile(r"-(?P<key>[A-Za-z_]+?)(?P<val>\d+(?:\.\d+)?)(?P<si>[yzafpnumkMGTPEZY]?)(?=[-_.]|$)")
_SHAPE = re.compile(r"-fs(?P<x>\d+)x(?P<y>\d+)")


def parse_filename(name):
    """Extract ``(shape, attrs)`` from a file name (directory and extension ignored).

    ``shape`` is ``(x, y)`` from ``-fs<X>x<Y>`` or ``None``; ``attrs`` maps
    every ``-<key><number>[SI]`` token to a float scaled by the SI prefix.
    """
    name = os.path.basename(str(name))
    stem, ext = os.path.splitext(name)
    if ext[1:].isalnum() and not ext[1:].isdigit():     # a real extension, not '.75-sr0' of 'II2.75-sr0'
        name = stem
    m = _SHAPE.search(name)
    shape = (int(m.group('x')), int(m.group('y'))) if m else None
    attrs = {}
    for m in _ATTR.finditer(name):
        if m.group('key') == 'fs':
            continue
        v = float(m.group('val'))
        if m.group('si'):
            v *= siprefix(m.group('si'))
        attrs[m.group('key')] = v
    return shape, attrs


@dataclass
class Metadata:
    """Normalised file metadata.

    Attributes
    ----------
    source : str
        ``'json'``, ``'xml'`` or ``'filename'`` - where shape/frames came from
    version : str or None
        format version reported by a json sidecar
    shape : tuple or None
        frame shape in pixels (x, y)
    nframes : int or None
        frame count recorded in the metadata
    attrs : dict
        numeric attributes parsed from the file name
    params : object
        the raw parsed sidecar (dict, or a ``LV305``/``LV2001`` object); ``{}`` if none
    path : str or None
        the sidecar file that was used
    controls : dict
        ``{ctrl_path: value}`` from a json ``rcv_ack`` block (empty if none)
    timestamps : ndarray of datetime64 or None
        acquisition wall-clock times from a ``.ts`` file
    error : str or None
        why a sidecar that exists could not be used (the file name was used instead)
    """
    source: str = 'filename'
    version: str = None
    shape: tuple = None
    nframes: int = None
    attrs: dict = field(default_factory=dict)
    params: object = field(default_factory=dict)
    path: str = None
    error: str = None
    controls: dict = field(default_factory=dict)
    timestamps: object = None

    def get(self, key, default=None):
        """Look ``key`` up in the sidecar first, then in the file-name attributes."""
        try:
            return self.params[key]
        except (KeyError, TypeError, AttributeError, IndexError):
            return self.attrs.get(key, default)


def _from_params(params):
    """(shape, nframes) from whichever structure the sidecar parser returned."""
    shape = nframes = None
    roi = None
    for getter in (lambda p: p.ROI, lambda p: p['ROI'], lambda p: p['save_params']['ROI'],
                   lambda p: p['other']['ROI']):
        try:
            roi = getter(params)
            break
        except (KeyError, TypeError, AttributeError, IndexError):
            continue
    if roi is not None and len(roi) >= 3:
        shape = (int(roi[0]), int(roi[2]))
    for getter in (lambda p: p.Nf, lambda p: p['Nf'], lambda p: p['nframes'],
                   lambda p: p['save_params']['nf'], lambda p: p.other.nf, lambda p: p.save_params.nf):
        try:
            nframes = int(getter(params))
            break
        except (KeyError, TypeError, AttributeError, ValueError, IndexError):
            continue
    return shape, nframes


LABVIEW_EPOCH_OFFSET = 2082844800   # seconds from 1904-01-01 to 1970-01-01


def read_ts(path):
    """Read a ``.ts`` file of big-endian ``u32`` LabVIEW times into ``datetime64[s]``."""
    t = np.fromfile(path, '>u4').astype(np.int64) - LABVIEW_EPOCH_OFFSET
    return t.astype('datetime64[s]')


def controls_from_ack(params):
    """Flatten a json ``rcv_ack`` block into ``{ctrl_path: value}`` (last value wins).

    Each acknowledged control is stored as ``ctrl_path: [[time, sender], value]``.
    """
    try:
        data = params['rcv_ack']['data'] if isinstance(params, dict) else params.rcv_ack.data
    except (KeyError, TypeError, AttributeError):
        return {}
    out = {}
    for entry in data or []:
        for path, v in (entry.get('values') or {}).items():
            out[path] = v[1] if isinstance(v, list) and len(v) == 2 else v
    return out


def read_metadata(path):
    """Collect everything known about the data file ``path``.

    Never fails because of a damaged sidecar: the problem is recorded in
    ``Metadata.error`` and the file name is used instead.
    """
    from .. import settings
    directory, base = os.path.split(str(path))
    name = os.path.splitext(base)[0]
    fshape, attrs = parse_filename(name)
    nf = attrs.get('Nf', attrs.get('nf'))
    md = Metadata(shape=fshape, nframes=int(nf) if nf is not None else None, attrs=attrs)
    for ext, parse, source in (('.json', settings.paramsparserjson, 'json'),
                               ('.xml', settings.paramsparserxlm, 'xml')):
        side = os.path.join(directory, name + ext)
        if not os.path.isfile(side) or side == str(path):
            continue
        try:
            params = parse(side)
        except Exception as e:           # sidecar formats keep changing: degrade, don't die
            md.error = '%s: %s' % (side, e)
            message('could not parse %s (%s); using file name' % (side, e), 1, False)
            continue
        shape, nframes = _from_params(params)
        md.source, md.params, md.path = source, params, side
        md.version = str(getattr(params, 'version', None) or
                         (params.get('version') if isinstance(params, dict) else None) or '') or None
        md.shape = shape or md.shape
        md.nframes = nframes or md.nframes
        md.error = None
        md.controls = controls_from_ack(params)
        break
    ts = os.path.join(directory, name + '.ts')
    if os.path.isfile(ts) and ts != str(path):
        try:
            md.timestamps = read_ts(ts)
        except (OSError, ValueError) as e:
            md.error = md.error or '%s: %s' % (ts, e)
    return md
