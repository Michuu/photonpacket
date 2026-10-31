"""Regions of interest: geometric shapes combinable with ``&``, ``|``, ``^``, ``~``, used to select photons."""
import numpy as np
from matplotlib import pyplot as plt
from .frameseries import frameseries
from .helpers import array_split as arraysplit

class region(object):
    component_regions = ()
    logic = None
    corner = np.array([0,0])
    shape = np.array([0,0])

    def __init__(self, component_regions, logic):
        self.component_regions = component_regions
        self.logic = logic
        # reset of default somehow required
        self.corner = np.array([0,0])
        self.shape = np.array([0,0])
        if component_regions.__class__ == tuple:
            # top right corner
            trc = np.array([0,0])
            # interate over x, y coordinates
            for i in range(2):
                # bottom left corner
                self.corner[i] = min(component_regions[0].corner[i], component_regions[1].corner[i])
                # top right corner
                trc[i] = max(component_regions[0].corner[i]+component_regions[0].shape[i],
                 component_regions[1].corner[i]+component_regions[1].shape[i])
                # shape
                self.shape[i] = trc[i] - self.corner[i]
        else:
            self.corner = component_regions.corner

    def __and__(self, other):
        return region((self, other), 'and')

    def __or__(self, other):
        return region((self, other), 'or')

    def __xor__(self, other):
        return region((self, other), 'xor')

    def __invert__(self):
        return region(self, 'not')

    def getmask(self, frame):
        if self.logic == 'and':
            return self.component_regions[0].getmask(frame.copy()) & self.component_regions[1].getmask(frame.copy())
        elif self.logic == 'or':
            return self.component_regions[0].getmask(frame.copy()) | self.component_regions[1].getmask(frame.copy())
        elif self.logic == 'xor':
            return self.component_regions[0].getmask(frame.copy()) ^ self.component_regions[1].getmask(frame.copy())
        elif self.logic == 'not':
            return np.logical_not(self.component_regions.getmask(frame.copy()))

    def plot(self, **kwargs):
        if self.component_regions.__class__ == tuple:
            for reg in self.component_regions:
                reg.plot(**kwargs)
        else:
            self.component_regions.plot(**kwargs)

    def isinregion(self, R):
        """Is the point ``R`` inside the region (combining the component regions by ``logic``)?"""
        comp = self.component_regions
        if self.logic == 'not':
            return not comp.isinregion(R)
        a, b = comp[0].isinregion(R), comp[1].isinregion(R)
        return {'and': a and b, 'or': a or b, 'xor': a != b}[self.logic]

    def getframeseries(self, fs, reshape=False, dtype=None):
        """
        Select the photons inside the region; frames are kept (possibly empty).

        Parameters
        ----------
        fs : frameseries (or timetags)
        reshape : bool
            shift coordinates so that the region's bounding box starts at 0 and
            use the region's shape as the new shape
        dtype : data-type, optional
            dtype of the returned photons (default: unchanged)

        Returns
        -------
        a series of the same class as ``fs``
        """
        mask = np.asarray(self.getmask(fs.photons), dtype=bool)
        idxs = np.r_[0, np.cumsum(mask)][fs.idxs]
        photons = fs.photons[mask]
        if reshape:
            photons = self.reshape(photons)
        if dtype is not None:
            photons = photons.astype(dtype)
        out = fs._derive(photons, idxs)
        if reshape:
            out.shape = tuple(int(np.ceil(v)) for v in self.shape)
        return out

    def getcounts(self, fs):
        """
        Get total photon number in each frame

        Parameters
        ---------
        fs : :class:`photonpacket.frameseries`

        Returns
        ---------
        counts : :class:`numpy.ndarray`
            1D array of counts
        """

        cc_frames = np.array(fs.photons, dtype=np.uint32)
        csum = np.cumsum(fs.N)

        mask = self.getmask(cc_frames)

        cmask = np.cumsum(mask)
        cmask = np.insert(cmask, 0, 0)

        # cmask length = total number of photons, csum length = total number of frames
        # last element of csum = total number of photons
        # last element of cmask = total number of photons in region
        # we are selecting elements of cmask at points given by csum
        # from this we obtain a cumsum of photon counts cN inside region
        cN = cmask[csum]

        cN = np.insert(cN, 0, 0)

        # differentiation of cumsum photon photon counts from region
        # giving counts in this region
        N = cN - np.roll(cN, 1)
        return N[1:]


    def reshape(self, frame):
        """
        Reshape frame to have (0,0) bottom-left corner

        Parameters
        ---------
        frane : :class:`numpy.ndarray`

        Returns
        ---------
        counts : :class:`numpy.ndarray`
            photon frame
        """
        corner = np.round(np.asarray(self.corner, dtype=float)).astype(np.int64)
        out = frame.astype(np.int64)
        out[:, :len(corner)] -= corner
        out = np.clip(out, 0, None)
        return out.astype(frame.dtype)


class circle(region):
    """
    Circle region
    """
    r = 0
    x0 = 0
    y0 = 0
    shape = []
    corner = np.array([])

    def __init__(self, r, r0):
        """

        Parameters
        ---------
        r : int
            radius
        r0=(x0, y0) : (int, int)
            position of center
        """
        (x0, y0) = r0
        self.r = r
        self.x0 = x0
        self.y0 = y0
        self.shape = [2*r, 2*r]
        self.corner = np.array([self.x0-self.r, self.y0-self.r])

    def plot(self,reshaped = False, **kwargs):
        if 'ax' in kwargs:
            ax=kwargs.pop('ax')
        else:
            ax=plt.gca()

        if 'color' not in kwargs:
            kwargs['color']='r'
        if reshaped:
            c1=plt.Circle((self.y0-self.corner[1],self.x0-self.corner[0]),self.r,fill=False,**kwargs)
        else:
            c1=plt.Circle((self.y0,self.x0),self.r,fill=False,**kwargs)
        ax.add_artist(c1)

    def r2dist(self,R):
        return (self.x0-R[0])**2 + (self.y0-R[1])**2

    def isinregion(self,R):
        return (self.r2dist(R) < self.r**2)

    def getmask(self, frame):
        # signed arithmetic and no in-place change of the caller's photons
        dx = frame[:, 0].astype(np.int64) - self.x0
        dy = frame[:, 1].astype(np.int64) - self.y0
        return dx * dx + dy * dy < self.r ** 2


class rect(region):
    """
    Rectangle region
    """
    x0 = 0
    y0 = 0
    x1 = 0
    y1 = 0
    shape = []
    corner = np.array([])

    def __init__(self, r0, r1):
        """

        Parameters
        ---------
        r0=(x0, y0) : (int, int)
            bottom left corner
        r1=(x1, y1) : (int, int)
            top right corner
        """
        (x0,y0) = r0
        (x1,y1) = r1
        self.x0 = x0
        self.y0 = y0
        self.x1 = x1
        self.y1 = y1
        self.shape = [x1-x0, y1-y0]
        self.corner = np.array([self.x0, self.y0])

    def plot(self,color='r', **kwargs):
        v1 = np.array([[self.y0,self.y1],[self.x0,self.x0]])
        v2 = np.array([[self.y0,self.y0],[self.x0,self.x1]])
        v3 = np.array([[self.y1,self.y0],[self.x1,self.x1]])
        v4 = np.array([[self.y1,self.y1],[self.x1,self.x0]])
        if 'ax' in kwargs:
            ax = kwargs.pop('ax')
        else:
            ax=plt.gca()
        ax.plot(v1[0],v1[1],color=color,**kwargs)
        ax.plot(v2[0],v2[1],color=color,**kwargs)
        ax.plot(v3[0],v3[1],color=color,**kwargs)
        ax.plot(v4[0],v4[1],color=color,**kwargs)

    def isinregion(self,R):
        return bool(self.x0 < R[0] < self.x1 and self.y0 < R[1] < self.y1)

    def getmask(self, frame):
        # frame[:,0] = frame[:,0] - self.x0
        # frame[:,1] = frame[:,1] - self.y0
        mask1 = frame[:,0] > self.x0
        mask2 = frame[:,1] > self.y0
        mask3 = frame[:,0] < self.x1
        mask4 = frame[:,1] < self.y1
        return mask1 * mask2 * mask3 * mask4

class rect2(rect):
    """
    Rectangle defined by center
    """

    def __init__(self, rc, rab):
        """

        Parameters
        ---------
        rc=(xc, yc) : (int, int)
            position of center
        rab=(a, b) : (int, int)
            horizontal and vertical extent
        """
        (xc, yc) = rc
        (a, b) = rab
        x0 = xc - a
        y0 = yc - b
        x1 = xc + a
        y1 = yc + b
        super(rect2, self).__init__((x0, y0), (x1, y1))

class square(rect):
    """
    Square region
    """
    def __init__(self, a, rc):
        """

        Parameters
        ---------
        a : int
            extent
        rc=(xc, yc) : (int, int)
            position of center
        """
        (xc, yc) = rc
        x0 = xc - a
        y0 = yc - a
        x1 = xc + a
        y1 = yc + a
        super(square, self).__init__((x0, y0), (x1, y1))

class ring(region):
    """
    Ring region
    """
    r1 = 0
    r2 = 0
    x0 = 0
    y0 = 0
    shape = []
    corner = np.array([])


    def __init__(self,r1,r2, r0):
        """

        Parameters
        ---------
        r1 : int
            inner radius
        r2 : int
            outer radius
        r0=(x0, y0) : (int, int)
            position of center
        """
        (x0,y0) = r0
        self.r1 = r1
        self.r2 = r2
        self.x0 = x0
        self.y0 = y0
        self.shape = [2*r2, 2*r2]
        self.corner = np.array([self.x0-self.r2,self.y0-self.r2])

    def plot(self, reshaped = False):
        ax=plt.gca()
        if reshaped:
            c1=plt.Circle((self.y0-self.corner[1],self.x0-self.corner[0]),self.r1,fill=False,color='r')
            c2=plt.Circle((self.y0-self.corner[1],self.x0-self.corner[0]),self.r2,fill=False,color='g')
        else:
            c1=plt.Circle((self.y0,self.x0),self.r1,fill=False,color='r')
            c2=plt.Circle((self.y0,self.x0),self.r2,fill=False,color='g')
        ax.add_artist(c1)
        ax.add_artist(c2)

    def r2dist(self,R):
        return (self.x0-R[0])**2+(self.y0-R[1])**2

    def isinregion(self,R):
        return ((self.r2dist(R)>=self.r1**2) and (self.r2dist(R)<self.r2**2))

    def getmask(self, frame):
        dx = frame[:, 0].astype(np.int64) - self.x0
        dy = frame[:, 1].astype(np.int64) - self.y0
        r2 = dx * dx + dy * dy
        return (r2 >= self.r1 ** 2) & (r2 < self.r2 ** 2)


class ellipse(region):
    """
    Ellipse region (rotated by ``angle``)
    """
    a = 0
    b = 0
    x0 = 0
    y0 = 0
    angle = 0
    frames = []
    shape = []
    corner = np.array([])

    def __init__(self, a, b, r0, angle=0.0):
        """

        Parameters
        ---------
        a : float
            semi-axis along the direction ``angle``
        b : float
            semi-axis perpendicular to it
        r0=(x0,y0) : (int, int)
            position of center
        angle : float
            rotation angle (in radians) of the ``a`` axis w.r.t. the first
            coordinate axis
        """
        (x0, y0) = r0
        self.a = a
        self.b = b
        self.x0 = x0
        self.y0 = y0
        self.angle = angle
        # half-extent of the bounding box of the rotated ellipse
        c, s = np.cos(angle), np.sin(angle)
        hx = np.hypot(a * c, b * s)
        hy = np.hypot(a * s, b * c)
        self.shape = [int(np.ceil(2 * hx)), int(np.ceil(2 * hy))]
        self.corner = np.array([self.x0 - hx, self.y0 - hy])

    def _uv(self, x, y):
        c, s = np.cos(self.angle), np.sin(self.angle)
        dx, dy = x - self.x0, y - self.y0
        return (dx * c + dy * s) / self.a, (-dx * s + dy * c) / self.b

    def plot(self, **kwargs):
        t = np.linspace(0, 2 * np.pi, 200)
        c, s = np.cos(self.angle), np.sin(self.angle)
        x = self.x0 + self.a * np.cos(t) * c - self.b * np.sin(t) * s
        y = self.y0 + self.a * np.cos(t) * s + self.b * np.sin(t) * c
        kwargs.setdefault('color', 'r')
        plt.gca().plot(y, x, **kwargs)

    def isinregion(self, R):
        u, v = self._uv(R[0], R[1])
        return bool(u * u + v * v <= 1)

    def getmask(self, frame):
        u, v = self._uv(frame[:, 0].astype(float), frame[:, 1].astype(float))
        return u * u + v * v <= 1

class halfcircle(region):
    """
    Half disc: the part of the disc of radius ``r`` around ``r0`` on the side
    of the diameter towards the direction ``angle`` (radians from the first axis).
    """
    r = 0
    x0 = 0
    y0 = 0
    angle = 0
    frames = []
    shape = []
    corner = np.array([])

    def __init__(self, r, angle, r0):
        """

        Parameters
        ---------
        r : int
            radius
        angle : float
            direction of the filled half (in radians)
        r0=(x0, y0) : (int, int)
            position of center
        """
        (x0, y0) = r0
        self.r = r
        self.angle = angle
        self.x0 = x0
        self.y0 = y0
        # bounding box of the half disc (conservative: full disc box)
        self.shape = [2 * r, 2 * r]
        self.corner = np.array([self.x0 - r, self.y0 - r])

    def plot(self, **kwargs):
        t = np.linspace(self.angle - np.pi / 2, self.angle + np.pi / 2, 100)
        x = self.x0 + self.r * np.cos(t)
        y = self.y0 + self.r * np.sin(t)
        kwargs.setdefault('color', 'r')
        plt.gca().plot(np.r_[y, y[0]], np.r_[x, x[0]], **kwargs)

    def _inside(self, x, y):
        dx, dy = x - self.x0, y - self.y0
        return (dx * dx + dy * dy <= self.r ** 2) & \
               (dx * np.cos(self.angle) + dy * np.sin(self.angle) >= 0)

    def isinregion(self, R):
        return bool(self._inside(R[0], R[1]))

    def getmask(self, frame):
        return self._inside(frame[:, 0].astype(float), frame[:, 1].astype(float))

class line(region):
    """
    1d line
    """
    x0 = 0
    x1 = 0
    shape = []
    corner = np.array([])

    def __init__(self, x0, x1):
        """

        Parameters
        ---------
        r0=(x0, y0) : (int, int)
            bottom left corner
        r1=(x1, y1) : (int, int)
            top right corner
        """
        self.x0 = x0
        self.x1 = x1
        self.shape = [x1-x0, ]
        self.corner = np.array([self.x0, 0])

    def plot(self,color='r', **kwargs):
        y0=0
        y1=10
        v1 = np.array([[self.x0,self.x0],[y0,y1]])
        v2 = np.array([[self.x0,self.x1],[y0,y0]])
        v3 = np.array([[self.x1,self.x1],[y1,y0]])
        v4 = np.array([[self.x1,self.x0],[y1,y1]])
        plt.plot(v1[0],v1[1],color=color,**kwargs)
        plt.plot(v2[0],v2[1],color=color,**kwargs)
        plt.plot(v3[0],v3[1],color=color,**kwargs)
        plt.plot(v4[0],v4[1],color=color,**kwargs)

    def isinregion(self,R):
        return bool(self.x0 < R[0] < self.x1)

    def getmask(self, frame):
        mask1 = frame[:,0] > self.x0
        mask2 = frame[:,0] < self.x1
        return mask1 * mask2

class paramregion(region):
    """Region in the space of additional photon parameters (columns of files read with a non-standard ``mode``).

    Parameters
    ----------
    fcomp : callable
        applied to the array of the chosen parameter, returns ``True`` inside the region
    param : {'step', 'pixel_value'} or int
        which parameter: subsequent-radius-reduction step (column 2, default), pixel value
        (column 3), or any column number (e.g. the channel column of time-tag data)
    """
    PARAMS = {'step': 2, 'pixel_value': 3}

    def __init__(self, fcomp, param='step'):
        if isinstance(param, (int, np.integer)):
            self.paramid = int(param)
        elif param in self.PARAMS:
            self.paramid = self.PARAMS[param]
        else:
            raise ValueError('param must be a column number or one of %s' % ', '.join(self.PARAMS))
        self.fcomp = fcomp
        self.corner = np.array([0, 0])
        self.shape = np.array([0, 0])

    def plot(self, **kwargs):
        raise NotImplementedError('a parameter region has no geometric shape to plot')

    def __repr__(self):
        return 'paramregion(%r, param=%d)' % (self.fcomp, self.paramid)

    def getmask(self, frame):
        return self.fcomp(frame[:, self.paramid])
