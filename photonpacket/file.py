"""Front-end for photon data files: :meth:`file.read` loads a file together with its metadata."""
#%%
import numpy as np
from .frameseries import frameseries
import re
import os
from . import settings
from .message import message, progress
from .helpers import siprefix
from .exceptions import InputError
from .io.lv import read_v21, mode_mask
from .io.metadata import read_metadata, parse_filename
# from scipy.sparse import dok_matrix, kron, csr_matrix, coo_matrix

class file:
    """A photon data file: path, name, metadata and the loaded photons. Use :meth:`file.read`."""
    Nframes = 0
    name = ''
    path = ''
    directory = ''
    nameversion = 0
    mode = 'fit'

    def __init__(self, path,name):
        """
        Create instance of class including path and name

        Parameters
        ----------
        path : string

        name : string
        """
        self.name = name
        self.path = path
        self.params = {}

    @staticmethod
    def createFromPath(path):
        # extract name of file from path
        (directory, name) = os.path.split(path)
        # remove file extension
        name = os.path.splitext(name)[0]
        # create file instance
        self = file(path, name)
        self.directory=directory
        return self

    def loadMetadata(self):
        """Read metadata (json / xml sidecar or file name, see :mod:`photonpacket.io.metadata`).

        Returns ``(Nf, shape)``; ``False`` for whatever is not known.  The full
        result is kept in ``self.metadata``.
        """
        md = read_metadata(self.path)
        self.metadata = md
        self.params = md.params
        self.nameversion = 1 if md.source == 'filename' else 2
        shape = np.array(md.shape) if md.shape is not None else False
        return (md.nframes or False, shape)

    def parsephotinfoMask(self, **kwargs):
        """Column selector for ``mode=`` (see :data:`photonpacket.io.lv.MODES`)."""
        mode = kwargs.get('mode', 'fit')
        mask = mode_mask(mode)
        self.mode = mode
        return mask

    @staticmethod
    def read(path, **kwargs):
        """
        Read photon data file

        Parameters
        ----------
        path : string
            path to file, passed to :func:`open`
        Nframes : int
            number of frames to read
        mode : string
            'fit' to extract photon positions as fitted by photon-finder (default)
            'max' to extract raw maximal photon positions

        Returns
        ----------
        file : :class:`file`
            instance of :class:`file` class
        """
        self = file.createFromPath(path)
        (Nf, shape) = self.loadMetadata()


        # try to set shape
        # if not possible, plan for shape detection
        shapedetect = True
        try:
            if isinstance(shape, np.ndarray):
                shapedetect = False
        except:
            pass
        shapedetect = kwargs.get('shapedetect',shapedetect)

        # try to extract number of frames from params or filename
        # if number given both in filename and as argument
        if 'Nframes' in kwargs and Nf:
            # select smaller
            maxframes = min(kwargs['Nframes'], Nf)
        # number given only by argument
        elif 'Nframes' in kwargs:
            maxframes = kwargs['Nframes']
        # number given only in params or filename
        elif Nf:
            maxframes = Nf
        # number not given, turn off frame number limit
        else:
            maxframes = -1
        div=kwargs.get('div',10)

        photinfoMask = self.parsephotinfoMask(**kwargs)

        if 'loadToFile' in dir(self.params):
            # see lvjson3 LV305.loadToFile
            self.params.loadToFile(self, path, maxframes)
        else:
            self.loadPhotonsV21(path, photinfoMask, maxframes)

        # rounding photons positions
        if kwargs.get('rounding',False):
            self.photons = np.array(np.round(np.array(self.photons,dtype=np.float64)/div),dtype=np.uint16)
        else:
            self.photons = np.array(self.photons//div,dtype=np.uint16)

        if shapedetect:
            if len(self.photons) == 0:
                raise InputError('%s contains no photons: cannot detect the frame shape' % path)
            # extent = largest coordinate + 1; already in the units of the divided positions
            self.shape = np.max(self.photons[:, 0:2], axis=0).astype(int) + 1
        else:
            # the recorded ROI is in pixels, positions are in 1/div pixel after division by `div`
            self.shape = np.array(np.round(shape * 10 / div), dtype=int)
        return self

    def loadPhotonsV21(self, path, photinfoMask, maxframes):
        "read interleaved v2.1 binary save files (numba scanner)"
        self.photons, self.idxs = read_v21(path, photinfoMask, maxframes)
        self.Nframes = len(self.idxs) - 1

    def getframeseries(self):
        """
        Get :class:`photonpacket.frameseries` from :class:`file`

        Parameters
        ----------

        Returns
        ----------
        fs : :class:`photonpacket.frameseries`
        """
        fs = frameseries(self.photons, self.idxs, self.shape, dtype=np.uint16)
        fs.metadata = getattr(self, 'metadata', None)
        return fs

    def getattribute(self, attr):
        """Value of a metadata attribute (sidecar first, then file name); ``False`` if unknown."""
        md = getattr(self, 'metadata', None)
        if md is None:
            self.loadMetadata()
            md = self.metadata
        v = md.get(attr, False)
        return v

    def getshapefromname(self):
        """Frame shape encoded in the file name (``-fs<X>x<Y>``) or ``False``."""
        shape, _ = parse_filename(self.name)
        return np.array(shape) if shape else False

    def getattributefromname(self, attr):
        """Numeric attribute from the file name (``-<attr><number>[SI]``) or ``False``."""
        return parse_filename(self.name)[1].get(attr, False)
