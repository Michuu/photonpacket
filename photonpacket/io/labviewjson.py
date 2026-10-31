"""Parser for the LabVIEW json parameter sidecars (``<name>.json``)."""
import json

from ..message import message


def parse(jsonfile):
    """Parse a LabVIEW json parameter file.

    LabVIEW writes one or two concatenated json documents; they are merged.
    Returns an :class:`LV305` (version 3.05) or :class:`LV2001` (20.01) object,
    the plain ``dict`` for other 3.x / 20.x versions, and for the oldest
    format (a list of ``{"path", "Value"}`` records) a ``{path: value}`` dict.
    """
    with open(jsonfile, 'r') as f:
        text = f.read()
    data, end = json.JSONDecoder().raw_decode(text)
    if isinstance(data, dict):
        version = str(data.get('version', ''))
        if version.startswith(('3.', '20.')):
            try:
                data.update(json.JSONDecoder().raw_decode(text[end:])[0])
            except ValueError:
                pass
            if version == '3.05':
                from .lvjson3 import LV305
                message('labviewjson: LV305', 3, False)
                return LV305(data)
            if version == '20.01':
                from .lvjson20 import LV2001
                message('labviewjson: LV2001', 3, False)
                return LV2001(data)
            message('labviewjson: json version %s (plain dict)' % version, 3, False)
            return data
        return data
    message('labviewjson: legacy path/value list', 3, False)
    return {rec['path']: rec['Value'] for rec in data}
