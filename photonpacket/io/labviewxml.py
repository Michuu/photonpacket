"""Parser for the LabVIEW xml parameter sidecars (``<name>.xml``, flattened LabVIEW clusters)."""
import xml.etree.ElementTree as et

SCALAR_TYPES = ('U32', 'I32', 'U16', 'I16', 'U8', 'I8', 'DBL', 'Boolean', 'String')
INT_TYPES = ('U32', 'I32', 'U16', 'I16', 'U8', 'I8')


def strtobool(v):
    """LabVIEW boolean text -> bool."""
    return str(v).strip().lower() in ('1', 'true', 't', 'yes', 'y', 'on')


def dtcast(val, dtype):
    """Convert the text of a LabVIEW scalar of type ``dtype`` to a Python value."""
    if dtype in INT_TYPES:
        return int(val)
    if dtype == 'DBL':
        return float(val)
    if dtype == 'Boolean':
        return strtobool(val)
    return val


def parse(xmlfile):
    """Parse a LabVIEW xml parameter file into ``{name: value}``.

    Scalars become int/float/bool/str, arrays of scalars lists.  Clusters
    that do not hold a named variant (structural noise) are skipped.
    """
    params = {}
    for cluster in et.parse(xmlfile).getroot().iter('Cluster'):
        try:
            key = cluster.find('String').find('Val').text.replace('\n', ' ')
            payload = cluster.find('LvVariant')[1]
        except (AttributeError, IndexError):
            continue
        dtype = payload.tag
        if dtype in SCALAR_TYPES:
            params[key] = dtcast(payload.find('Val').text, dtype)
        elif dtype == 'Array':
            for dt in SCALAR_TYPES:
                if payload.find(dt) is not None:
                    params[key] = [dtcast(v[1].text, dt) for v in payload.iter(dt)]
    return params
