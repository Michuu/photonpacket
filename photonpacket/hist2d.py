"""Joint photon-number histograms of two series."""
import matplotlib as mpl
import matplotlib.cm as cmx
import numpy as np
from matplotlib import pyplot as plt

from .helpers import opcolor
from .hist1d import hist1d


class hist2d:
    """Joint histogram ``hist[n1, n2]`` of the photon numbers in two regions/series.

    Parameters
    ----------
    hist : ndarray, shape (n1max+1, n2max+1)
        number of frames with ``n1`` photons in series 1 and ``n2`` in series 2
    bins : pair of ndarray
        bin edges along each axis
    """
    normed = False

    def __init__(self, hist, bins):
        self.hist = hist
        self.bins = bins
        self.N = np.sum(hist)

    @staticmethod
    def fromcount(N1, N2):
        """Joint histogram of two arrays of photon numbers."""
        edges = np.arange(max(np.max(N1), np.max(N2)) + 2)
        h, b1, b2 = np.histogram2d(N1, N2, bins=edges)
        return hist2d(h, (b1, b2))

    @staticmethod
    def fromfs(fs1, fs2):
        """Joint histogram of the photon numbers of two frameseries."""
        return hist2d.fromcount(fs1.N, fs2.N)

    def __getitem__(self, i):
        return self.gethist()[i]

    def setnorm(self, normed):
        """Make indexing and plotting return probabilities instead of counts."""
        self.normed = normed

    def gethist(self, normed=None):
        """The histogram as counts, or as probabilities if ``normed``."""
        normed = self.normed if normed is None else normed
        return self.hist / self.N if normed else self.hist

    # ---- plotting -----------------------------------------------------
    def plot(self, showvalues=False, normed=None, cmap=None, log=None, cut=None):
        """Colour map of the histogram; ``cut`` shows only the 3x3 corner (n <= 2)."""
        data = self.gethist(normed)
        X, Y = np.meshgrid(self.bins[0], self.bins[1])
        q = -1
        if cut:
            data, X, Y, q = data[:3, :3], X[:3, :3], Y[:3, :3], 2
        if log:
            norm = mpl.colors.LogNorm(vmin=np.min(data[np.nonzero(data)]), vmax=data.max())
        else:
            norm = mpl.colors.Normalize(vmin=data.min(), vmax=data.max())
        cplt = plt.pcolormesh(X, Y, data, cmap=cmap, norm=norm)
        ax = plt.gca()
        ax.set_xticks(self.bins[0][:q] + 0.5)
        ax.set_xticklabels(np.array(self.bins[0][:q], dtype=np.uint16))
        ax.set_yticks(self.bins[1][:q] + 0.5)
        ax.set_yticklabels(np.array(self.bins[1][:q], dtype=np.uint16))
        plt.xlabel('Region 1')
        plt.ylabel('Region 2')
        if showvalues:
            sm = cmx.ScalarMappable(norm=norm, cmap=cplt.get_cmap())
            fmt = '%.3e' if (self.normed if normed is None else normed) else '%d'
            for i, v in np.ndenumerate(data):
                plt.text(i[1] + 0.4, i[0] + 0.4, fmt % v, color=opcolor(sm.to_rgba(v)))

    def plot3d(self, normed=False, cmap=None, fill=0.7, alpha=0.95, log=False):
        """3-D bar plot of the histogram."""
        data = self.gethist(normed)
        X, Y = np.meshgrid(self.bins[0][:-1], self.bins[1][:-1])
        v = np.log10(data + 1.0) if log else data
        rng = v.max() - v.min()
        colors = plt.get_cmap(cmap)((v.flatten() - v.min()) / (rng if rng else 1))
        dx = fill * np.ones(X.size)
        ax = plt.figure().add_subplot(projection='3d') if not plt.gcf().axes else plt.gca()
        ax.bar3d(X.flatten('F'), Y.flatten('F'), np.zeros(X.size), dx, dx.copy(), v.flatten(),
                 color=colors, zsort='average', alpha=alpha)

    # ---- statistics ---------------------------------------------------
    def _values(self):
        return (self.bins[0][:-1].astype(float), self.bins[1][:-1].astype(float))

    def rawmoment(self, i, j):
        """Raw joint moment ``<n1^i n2^j>``."""
        v1, v2 = self._values()
        return np.sum(self.hist * np.outer(v1 ** i, v2 ** j)) / self.N

    def mariginal(self, axis):
        """Marginal photon-number histogram: ``axis=0`` is series 1, ``axis=1`` series 2."""
        return hist1d(np.sum(self.hist, axis=1 - axis), self.bins[axis])

    def csec(self, i, axis):
        """Cross-section at photon number ``i`` of the *other* axis (``axis`` is the one kept)."""
        if axis == 0:
            return hist1d(self.hist[:, i], self.bins[0])
        if axis == 1:
            return hist1d(self.hist[i, :], self.bins[1])
        raise ValueError('axis must be 0 or 1')

    def mean(self, axis=None):
        """Mean photon number of series ``axis``; the mean total number if ``None``."""
        if axis == 0:
            return self.rawmoment(1, 0)
        if axis == 1:
            return self.rawmoment(0, 1)
        if axis is None:
            return self.rawmoment(1, 0) + self.rawmoment(0, 1)
        raise ValueError('axis must be 0, 1 or None')

    def var(self, axis):
        """Photon-number variance of series ``axis``."""
        if axis == 0:
            return self.rawmoment(2, 0) - self.rawmoment(1, 0) ** 2
        if axis == 1:
            return self.rawmoment(0, 2) - self.rawmoment(0, 1) ** 2
        raise ValueError('axis must be 0 or 1')

    def covar(self):
        """Photon-number covariance."""
        return self.rawmoment(1, 1) - self.rawmoment(1, 0) * self.rawmoment(0, 1)

    cov = covar

    def corr(self):
        """Photon-number correlation coefficient."""
        return self.covar() / np.sqrt(self.var(0) * self.var(1))

    def g2(self):
        """Cross-correlation ``<n1 n2> / (<n1><n2>)``."""
        return self.rawmoment(1, 1) / (self.rawmoment(1, 0) * self.rawmoment(0, 1))

    def fanofactor(self):
        """Fano factor of the difference ``n1 - n2``."""
        return (self.var(0) + self.var(1) - 2 * self.covar()) / (self.mean(0) + self.mean(1))

    def Wfactor(self):
        """Mean-weighted noise reduction factor (see :func:`photonpacket.stat2d.Wfactor`)."""
        m1, m2 = self.mean(0), self.mean(1)
        v1, v2 = self._values()
        w = (v1[:, None] / m1 - v2[None, :] / m2) / np.sqrt(1 / m1 + 1 / m2)
        mean = np.sum(self.hist * w) / self.N
        return np.sum(self.hist * (w - mean) ** 2) / self.N

    def R2(self):
        """Cauchy-Schwarz parameter ``g2_12^2 / (g2_1 g2_2)``."""
        return self.g2() ** 2 / (self.mariginal(0).g2() * self.mariginal(1).g2())

    def p11(self):
        """Probability of exactly one photon in each series."""
        return self.hist[1, 1] / self.N

    def N11(self):
        """Number of frames with exactly one photon in each series."""
        return self.hist[1, 1]
