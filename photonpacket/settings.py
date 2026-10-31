"""
Global settings.

Attributes
----------
verbose : int
    verbosity of progress messages (0 = silent, 1 = default, 3 = very chatty)
overwrite : bool
    progress messages overwrite each other on one line (set False for logs)
"""
import warnings

import matplotlib as mpl

verbose = 1
overwrite = True

_default_mpl = mpl.rcParams.copy()


def setup_matplotlib(default=False):
    """Apply the lab's matplotlib style (image origin lower, RdBu_r, STIX fonts).

    ``setup_matplotlib(default=True)`` restores the settings matplotlib had
    before this module was imported.  Called once at import.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if default:
            mpl.rcParams.update(_default_mpl)
            return
        mpl.rc('image', interpolation='none', origin='lower')
        mpl.rcParams['image.cmap'] = 'RdBu_r'
        mpl.rcParams['font.family'] = 'STIXGeneral'
        mpl.rcParams['mathtext.fontset'] = 'stixsans'
        mpl.rcParams['axes.linewidth'] = 0.5


setup_matplotlib()


def paramsparserxlm(path):
    """Parse a LabVIEW xml parameter file (lazy import avoids a circular import)."""
    from .io import labviewxml
    return labviewxml.parse(path)


def paramsparserjson(path):
    """Parse a LabVIEW json parameter file."""
    from .io import labviewjson
    return labviewjson.parse(path)
