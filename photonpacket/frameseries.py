"""The :class:`frameseries` data model and helpers to combine series."""
import numpy as np
from .bincountnd import bincountnd
from scipy.spatial import KDTree
from scipy.spatial.distance import pdist, squareform
from matplotlib import pyplot as plt
from copy import deepcopy
from .message import message, progress

from .helpers import array_split as arraysplit

try:
    import pickle as pickle
except:
    import pickle

# main frameseries class

class frameseries:
    """Series of frames of photons: the master data class of photonpacket.

    Attributes
    ----------
    photons : ndarray (Nphotons, d)
    idxs : ndarray (Nframes+1,)
    N : ndarray (Nframes,)
        photons per frame
    shape : tuple
    Nframes : int

    See :class:`photonpacket.timetags.timetags` for the ``d=1`` (time tag) case.
    """
    N = np.array([])
    shape = (())
    Nframes = 0
    photons = np.array([])
    idxs = np.array([])
    dtype = np.uint16

    class fs_frames:
        """Indexable view of the individual frames of a frameseries (``fs.frames[i]``)."""
        def __init__(self, fs):
            """
            """
            self.fs =  fs

        def __getitem__(self, key):
            """
            """
            if isinstance(key, slice):
                start, stop, step = key.indices(self.fs.Nframes)
                frames = []
                i = start
                while i < stop:
                    frames.append(self.fs.photons[self.fs.idxs[i]:self.fs.idxs[i+1]])
                    i += step
                return np.array(frames, dtype=object)
            elif isinstance(key, list) or isinstance(key, np.ndarray):
                if max(key) > self.fs.Nframes:
                    raise KeyError
                else:
                    frames = []
                    for i in key:
                        frames.append(self.fs.photons[self.fs.idxs[i]:self.fs.idxs[i+1]])
                    return np.array(frames, dtype=object)
            elif isinstance(key, int):
                if key > self.fs.Nframes:
                    raise KeyError
                else:
                    st_idx = self.fs.idxs[key]
                    end_idx = self.fs.idxs[key+1]
                    photons = self.fs.photons[st_idx:end_idx]
                    return np.array([photons])
            else:
                raise TypeError

        def asarray(self):
            """All frames as an object array of per-frame photon arrays."""
            return np.array(arraysplit(self.fs.photons, self.fs.idxs[1:-1]), dtype=object)

        def __repr__(self):
            """Representation of the per-frame photon arrays."""
            return np.array(arraysplit(self.fs.photons, self.fs.idxs[1:-1]), dtype=object).__repr__()

    @classmethod
    def from_dict(cls, d):
        """
        Create `frameseries` object from dictionary

        Parameters
        ---------
        photons : :class:`numpy.ndarray`

        idxs : :class:`numpy.ndarray`

        shape : tuple

        cut : bool

        dtype : data-type
        """
        d = dict(d)
        photons =  d.pop('photons', [[]])
        idxs = d.pop('idxs', [])
        if len(photons)>1:
            shape = photons.max(0)
        shape = d.pop('shape', shape)
        fs = cls(photons, idxs, shape, cut = False)
        fs.__dict__.update(d)
        return fs

    def __init__(self, photons, idxs, shape, cut = True, dtype = np.uint16):
        """
        Create a frameseries from the flat photon array and the frame boundaries.

        Parameters
        ----------
        photons : ndarray, shape (Nphotons, d)
            coordinates of all photons, frame after frame
        idxs : ndarray, shape (Nframes+1,)
            frame ``i`` is ``photons[idxs[i]:idxs[i+1]]``
        shape : tuple of int
            extent of each coordinate
        cut : bool
            discard photons outside ``shape`` (default)
        dtype : data-type
            nominal photon dtype
        """
        self.photons = photons
        self.idxs = idxs #maybe from N?
        self.frames = frameseries.fs_frames(self)
        self.Nframes = len(idxs) - 1
        self.shape = shape
        self.dtype = dtype
        # calculate photon numbers
        self.N = np.diff(idxs) #from arg?
        # cut to rectangular shape if requested
        if cut:
            self.cuttoshape(self.shape)

    def __getitem__(self, key):
        """
        """
        if isinstance(key, slice):
            start, stop, step = key.indices(self.Nframes)
            frame_mask = np.full(self.Nframes, False)
            frame_mask[start:stop:step] = True
            ph_mask = np.repeat(frame_mask, self.N)
            photons = self.photons[ph_mask]
            N = self.N[frame_mask]
            idxs = np.r_[0, np.cumsum(N)]
            return self._derive(photons, idxs)
        elif isinstance(key, (list, np.ndarray)):
            frame_mask = self._frame_mask(key)
            ph_mask = np.repeat(frame_mask, self.N)
            N = self.N[frame_mask]
            return self._derive(self.photons[ph_mask], np.r_[0, np.cumsum(N)])
        elif isinstance(key, (int, np.integer)):
            if key < 0:
                key += self.Nframes
            if not 0 <= key < self.Nframes:
                raise IndexError('frame index out of range')
            st_idx = self.idxs[key]
            end_idx = self.idxs[key+1]
            photons = self.photons[st_idx:end_idx]
            return singleframe(photons, np.array([0, end_idx - st_idx]),
                               self.shape, cut=False, dtype=self.dtype)
        else:
            raise TypeError

    def _frame_mask(self, key):
        """Boolean frame mask from a boolean mask or a list/array of frame indices (vectorised)."""
        key = np.asarray(key)
        if key.dtype == bool:
            if key.shape != (self.Nframes,):
                raise IndexError('boolean frame mask of length %d for %d frames' % (len(key), self.Nframes))
            return key
        mask = np.zeros(self.Nframes, bool)
        if key.size:
            if key.max() >= self.Nframes or key.min() < -self.Nframes:
                raise IndexError('frame index out of range')
            mask[key] = True
        return mask

    def _derive(self, photons, idxs):
        """New series of the same class and metadata from a subset of photons."""
        return frameseries(photons, idxs, self.shape, cut=False, dtype=self.dtype)

    def __setitem__(self, key, fr):
        """
        """
        # fr is a numpy array
        if isinstance(fr, np.ndarray):

            # fr is a series of frames
            if fr.dtype == object:

                if isinstance(key, int) and len(fr) == 1:
                    pass
                elif isinstance(key, list) or isinstance(key, np.ndarray):
                    if len(key) == len(fr):
                        pass
                    else:
                        raise KeyError
                elif isinstance(key, slice):
                    pass
                else:
                    raise KeyError

            # fr is a single frame
            elif fr.dtype == self.dtype:
                if isinstance(key, int):
                    pass
                else:
                    # this does not make sense
                    raise KeyError
            else:
                raise TypeError

        # fr is a frameseries
        elif isinstance(fr, frameseries):
            if isinstance(key, int) and len(fr) == 1:
                pass
            elif isinstance(key, list) or isinstance(key, np.ndarray):
                if len(key) == len(fr):
                    pass
                else:
                    raise KeyError
            elif isinstance(key, slice):
                pass
            else:
                raise KeyError

        else:
            raise KeyError

    def store(self, fname):
        """
        Store the frameseries as a (non-pickled) ``.npz`` archive.

        Parameters
        ---------
        fname : string
            file name (``.npz`` is appended by numpy if missing)

        See Also
        ---------
        loadfs
        """
        extra = {k: getattr(self, k) for k in self._extra_fields}
        np.savez(fname, photons=self.photons, idxs=self.idxs,
                 shape=np.asarray(self.shape), cls=type(self).__name__, **extra)

    #: names of additional array attributes saved by :meth:`store` (see timetags)
    _extra_fields = ()

    def cuttoshape(self, shape):
        """
        Discard all photons outside ``0 <= x_c < shape[c]`` for every column
        ``c < len(shape)``.  Works for any number of columns (``d=1`` time
        tags as well as ``d=2`` camera frames).  Empty frames are kept.

        Parameters
        ---------
        shape : sequence of int
            new extent per coordinate
        """
        self.shape = shape
        ph = self.photons
        ok = np.ones(len(ph), dtype=bool)
        for c, s in enumerate(shape):
            if c < ph.shape[1]:
                ok &= (ph[:, c] >= 0) & (ph[:, c] < s)
        if ok.all():
            return
        frame_of = np.repeat(np.arange(self.Nframes), self.N)
        self.N = np.bincount(frame_of[ok], minlength=self.Nframes)
        self.photons = ph[ok]
        self.idxs = np.r_[0, np.cumsum(self.N)]

    def accumframes(self,first=0,nframes='all',**kwargs):
        """
        Accumulate all photons from frames ranging from first to first+nframes
        defaults to all frames

        Parameters
        ---------

        'kwargs' : minphotons, maxphotons (filters out frames), nphotons

        Returns
        ---------
        accum : :class:`numpy.ndarray`
        """
        # count photons in each pixel
        frame_mask = np.ones(self.N.shape[0],dtype=bool)

        if (nframes != 'all' or first != 0):
            if isinstance(first,int):
                first = max(0,min(first,self.N.shape[0]))
                if(nframes == 'all'):
                    nframes = max(self.N.shape[0] - first,0)
                nframes = max(0,min(nframes,self.N.shape[0]))
                nrest = max(self.N.shape[0] - first - nframes,0)
                frame_mask *= np.r_[np.zeros(first,dtype=bool),np.ones(nframes,dtype=bool),np.zeros(nrest,dtype=bool)]
            else:
                raise KeyError

        if 'minphotons' in kwargs:
            frame_mask *= (self.N >= kwargs['minphotons'])
        if 'maxphotons' in kwargs:
            frame_mask *= (self.N <= kwargs['maxphotons'])

        if 'coords' in kwargs:
            coords = kwargs['coords']
        else:
            coords = slice(0,2)

        mask = np.repeat(frame_mask, self.N)
        phts = self.photons[mask]

        if 'nphotons' in kwargs:
            nphotons = kwargs['nphotons']
            if (nphotons>0) and (len(phts)>nphotons):
                phts = phts[:nphotons]

        accum = bincountnd(np.array(phts[:,coords], dtype=self.dtype), self.shape)
        return accum

    def delneighbours(self, r=5, metric='euclidean'):
        """
        Find photon pairs that are too close to each other and remove second photon from the frame
        args: radius, metric (c.f. scipy.spatial.distance.pdist)
        """
        """
        This is an old version of delneighbours that does not actually delete all neigbours that should be deleted
        for i, frame in enumerate(self.frames):
            progress(i)
            if len(frame)>=2:
                kdt=KDTree(np.array(frame))
                ridx=[]
                kdtq=kdt.query_pairs(r,p=2.0)
                for pidx in kdtq:
                    if (pidx[1] not in ridx) and (pidx[0] not in ridx):
                        ridx.append(pidx[1])
                mask=np.ones(len(frame),dtype=bool)
                for j in ridx:
                    mask[j]=False
                self.N[i]=np.sum(mask)
                self.frames[i]=frame[mask]
        self.concat = np.concatenate(self.frames)
        """
        def outofrange(frame, rng):
            tmp = pdist(frame, metric)
            tmp = squareform(tmp)<rng
            plist = list(range(0,frame.shape[0]))
            for j in plist:
                tmp[:,j]=False
                for i in np.where(tmp[j])[0]:
                    try:
                        plist.remove(i)
                    except ValueError:
                        pass
            return plist

        masks = []
        newN = []
        for i in range(len(self.idxs)-1):
            frame = self.photons[self.idxs[i]:self.idxs[i+1]]
            tmp = self.idxs[i]+np.array(outofrange(frame, r),dtype=np.uint32)
            masks.append(tmp)
            newN.append(tmp.shape[0])
            progress(i)
        mask = np.array(np.hstack(masks),dtype=np.uint32)
        self.photons = self.photons[mask]
        self.N = np.array(newN)
        self.idxs = np.array(np.r_[0, np.cumsum(self.N)],dtype=np.int32)

    def accumautocoinc(self):
        """
        Histogram of all ordered pairs of distinct photons within a frame,
        ``hist[x1, x2, y1, y2]`` (see :func:`photonpacket.coinc.bincoincn`).
        """
        from .coinc import bincoincn
        return bincoincn(self, self, dtype=np.uint32)

    def rotate(self, angle, centerpoint):
        """
        Rotate coordinate system

        Parameters
        ---------
        angle :
        """
        cc_frames = np.array(self.photons, dtype=float) - centerpoint
        rcc_frames = np.zeros(shape=cc_frames.shape, dtype=cc_frames.dtype)
        rcc_frames[:,0] = cc_frames[:,0]*np.cos(angle) + cc_frames[:,1]*np.sin(angle)
        rcc_frames[:,1] = cc_frames[:,1]*np.cos(angle) - cc_frames[:,0]*np.sin(angle)
        rcc_frames += centerpoint
        self.photons = np.array(np.around(rcc_frames), dtype=self.dtype)
        self.cuttoshape(self.shape)

    def rescalediv(fs,factor):
        'rescale photon positions by factor = old_div / new_div'
        shpsc = lambda shp: tuple(np.array(np.round(np.array(shp)*factor),dtype=np.int32))
        shp = shpsc(fs.shape)
        phts = np.array(np.around(fs.photons*factor),dtype=fs.photons.dtype)
        fs.__init__(photons=phts,idxs=fs.idxs,shape=shp,cut=True,dtype=fs.dtype)

    def rescale(self, scale, centerpoint=None):
        """
        Rescale the coordinate system about ``centerpoint`` (in place).

        Photon coordinates become ``center + scale * (x - center)``, rounded
        to integers, and the shape is scaled accordingly; photons that leave
        the new shape are cut.

        Parameters
        ---------
        scale : float or sequence of float
            factor (per coordinate if a sequence)
        centerpoint : sequence, optional
            fixed point of the scaling (default: the origin)
        """
        d = self.photons.shape[1]
        scale = np.broadcast_to(np.asarray(scale, dtype=float), (d,))
        centre = np.zeros(d) if centerpoint is None else np.asarray(centerpoint, float)
        phts = centre + (self.photons.astype(float) - centre) * scale
        self.photons = np.maximum(np.around(phts), 0).astype(self.photons.dtype)
        shape = np.around(np.asarray(self.shape, float) * scale[:len(self.shape)]).astype(int)
        self.cuttoshape(tuple(shape))

    def len(self):
        """
        Get total length fo series of frames `Nframes`

        Parameters
        ---------
        """
        return self.Nframes

    def __len__(self):
        """
        Get total length of series of frames `Nframes`

        Parameters
        ---------
        """
        return self.Nframes

    def shift(self, n):
        """
        Rotate the frames cyclically (in place): frame ``n`` becomes frame 0.

        Useful to pair frame ``i`` of one series with frame ``i + n`` of another
        (e.g. as an uncorrelated control).

        Parameters
        ----------
        n : int
            number of frames to rotate by (negative: the other way)
        """
        n = n % self.Nframes if self.Nframes else 0
        self.photons = np.r_[self.photons[self.idxs[n]:], self.photons[:self.idxs[n]]]
        self.N = np.roll(self.N, -n)
        self.idxs = np.r_[0, np.cumsum(self.N)]

    def transform(self, transform):
        """
        Affine tranformation of photons.

        Parameters
        ---------
        transform : tuple
            (a,b,c,d,e,f), where ((a,b), (c,d)) is transformation matrix
            and (e,f) is the added vector
        """
        a, b, c, d, e, f=transform
        cc_frames = np.array(self.photons, dtype=float)
        rcc_frames = np.zeros(shape=cc_frames.shape, dtype=cc_frames.dtype)
        rcc_frames[:,0] = cc_frames[:,0]*a + cc_frames[:,1]*b + e
        rcc_frames[:,1] = cc_frames[:,1]*d + cc_frames[:,0]*c + f
        self.photons = np.array(np.around(rcc_frames), dtype=self.dtype)

        self.cuttoshape(self.shape)

    def append(self, fs):
        """
        Append antoher frameseries to current frameseries
        """
        self.idxs = np.concatenate([self.idxs, self.idxs[-1] + fs.idxs[1:]])
        self.N = np.concatenate([self.N, fs.N])
        self.photons = np.concatenate([self.photons, fs.photons])
        self.Nframes = self.Nframes + fs.Nframes

    def timeseries(self, samples=1000):
        """
        Get photon numbers as resampled time series
        """
        tmp = np.cumsum(self.N)[samples:]
        tmp2 = np.cumsum(self.N)[:-samples]
        return (tmp - tmp2) / float(samples)

    def plot(self, samples=1000):
        """
        Plot the series as a time series of photon number after resampling
        """
        plt.plot(self.timeseries(samples))

    def copy(self):
        """
        Copies the frameseries in memory and returns new object
        """
        return deepcopy(self)

    def mean(self, uncert=False):
        """Mean photon number per frame, see :func:`photonpacket.stat1d.mean`."""
        from .stat1d import mean
        return mean(self, uncert)

    def g2(self, uncert=False):
        """Normalised second-order moment of the photon number, see :func:`photonpacket.stat1d.g2`."""
        from .stat1d import g2
        return g2(self, uncert)

    def std(self, uncert=False):
        """Standard deviation of the photon number, see :func:`photonpacket.stat1d.std`."""
        from .stat1d import std
        return std(self, uncert)

    def thmodes(self, uncert=False):
        """Thermal mode number estimate, see :func:`photonpacket.stat1d.thmodes`."""
        from .stat1d import thmodes
        return thmodes(self, uncert)

    def var(self, uncert=False):
        """Variance of the photon number, see :func:`photonpacket.stat1d.var`."""
        from .stat1d import var
        return var(self, uncert)

    def imshow(self, **kwargs):
        """Show the accumulated image (:meth:`accumframes`); keyword arguments go to ``imshow``."""
        plt.imshow(self.accumframes(), **kwargs)

    def maskframes(self, frame_mask):
        """Keep only the frames where the boolean ``frame_mask`` is True (in place)."""
        mask = np.repeat(frame_mask, self.N)
        self.photons = self.photons[mask]
        self.N = self.N[frame_mask]
        self.idxs = np.r_[0, np.cumsum(self.N)]
        self.Nframes = len(self.idxs) - 1

    def delframes(self, max_photons=20):
        """Remove frames with more than ``max_photons`` photons (in place)."""
        frame_mask = self.N <= max_photons
        self.maskframes(frame_mask)

    def delsubsequent(self, Nf=10):
        """
        Delete Nf frames after photon is detected in one
        """
        tmp = np.cumsum(self.N)[Nf:]
        tmp2 = np.cumsum(self.N)[:-Nf]
        running_sum = (tmp - tmp2)
        frame_mask = np.concatenate([np.zeros(Nf+1,dtype=bool),running_sum[:-1]==0])
        self.maskframes(frame_mask)

    def delsubsmask(self, Nf=10):
        """
        Get the mask corresponding to delsubsequent function; does not alter the object
        """
        tmp = np.cumsum(self.N)[Nf:]
        tmp2 = np.cumsum(self.N)[:-Nf]
        running_sum = (tmp - tmp2)
        mask=np.concatenate([np.zeros(Nf+1,dtype=bool),running_sum[:-1]==0])
        return mask


class singleframe(frameseries):
    """A frameseries holding one frame; adds :meth:`scatter`."""

    def scatter(self):
        plt.scatter(self.photons[:,1], self.photons[:,0])


# functions

def fsconcat(fslist, shape='max'):
    """
    Concatenate series frame after frame (the result has the class of the first series).

    Parameters
    ----------
    fslist : list of frameseries
    shape : 'max', 'min' or tuple
        shape of the result: the largest / smallest shape of the inputs, or explicit
    """
    if isinstance(shape, str):
        shapes = np.array([fs.shape for fs in fslist])
        shape = tuple(shapes.max(0) if shape == 'max' else shapes.min(0))
    photons = np.concatenate([fs.photons for fs in fslist])
    N = np.concatenate([fs.N for fs in fslist])
    out = fslist[0]._derive(photons, np.r_[0, np.cumsum(N)])
    out.shape = shape
    return out


def fsmerge(fslist):
    """
    Merge series frame by frame: frame ``i`` of the result holds the photons of
    frame ``i`` of every input, in input order.  All inputs need the same number
    of frames and columns.
    """
    if len({fs.Nframes for fs in fslist}) != 1:
        raise ValueError('fsmerge needs series with equal numbers of frames')
    N = np.sum([fs.N for fs in fslist], axis=0)
    idxs = np.r_[0, np.cumsum(N)]
    out = np.empty((idxs[-1], fslist[0].photons.shape[1]), fslist[0].photons.dtype)
    offset = idxs[:-1].copy()                # where the next input's photons go, per frame
    for fs in fslist:
        dest = np.repeat(offset - fs.idxs[:-1], fs.N) + np.arange(fs.idxs[-1])
        out[dest] = fs.photons
        offset += fs.N
    return fslist[0]._derive(out, idxs)


def fsplot(fslist, samples=1000):
    """
    Plot multiple frameseries as photon number time series
    """
    for fs in fslist:
        fs.plot(samples)

def emptyframe(shape):
    return singleframe(np.empty(shape=(0, 2), dtype=np.uint16),
                       np.array([0, 0]), shape, cut=False)

def loadfs(fname, allow_pickle=False):
    """
    Load a frameseries saved with :meth:`frameseries.store`.

    Legacy pickled files (pre-0.3) are only read with ``allow_pickle=True``,
    because unpickling executes arbitrary code - use it for your own files only.
    """
    try:
        with np.load(fname, allow_pickle=False) as z:
            from .timetags import timetags
            cls = {'timetags': timetags}.get(str(z['cls']), frameseries)
            extra = {k: z[k] for k in cls._extra_fields if k in z.files}
            fs = cls(z['photons'], z['idxs'], tuple(z['shape']), cut=False, **extra)
            return fs
    except ValueError:
        if not allow_pickle:
            raise ValueError('%s is not an npz frameseries; pass allow_pickle=True '
                             'to read a legacy pickle you trust' % fname)
    with open(fname, 'rb') as f:
        fs = pickle.load(f)
    if not isinstance(fs, frameseries):
        raise TypeError('pickled object is not a frameseries')
    return fs
