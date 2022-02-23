'''
Verbosity parameter
default value is 1
'''
verbose = 1

'''
Overwrite in messages
'''
overwrite = True

'''
matplotlib defaults
'''
import matplotlib as mpl
default_mpl = mpl.rcParams.copy()
def setup_matplotlib(default=False):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if default:
            mpl.rcParams.update(default_mpl)
            return
        # map origin
        mpl.rc('image', interpolation='none', origin='lower')
        # colormap
        mpl.rcParams['image.cmap'] = 'RdBu_r'
        # fonts
        mpl.rcParams["font.family"] = "STIXGeneral"
        mpl.rcParams["mathtext.fontset"] = "stixsans"
        mpl.rcParams['axes.linewidth'] = 0.5

setup_matplotlib()
'''
Params file
'''
paramsext = 'xml'
from . import labviewxmlparse as lxp
from . import labviewjsonparse as ljp
paramsparserxlm = lxp.parse
paramsparserjson = ljp.parse