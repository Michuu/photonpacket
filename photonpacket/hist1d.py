"""Photon-number histograms of a single series."""
import numpy as np
from matplotlib import pyplot as plt


class hist1d:
    """Histogram of photon numbers per frame.

    Parameters
    ----------
    hist : ndarray
        counts per bin
    bins : ndarray
        bin edges (``len(hist) + 1``); for integer photon numbers bin ``k``
        is the value ``k``
    """

    def __init__(self, hist, bins):
        self.hist = hist
        self.bins = bins
        self.N = np.sum(hist)

    @staticmethod
    def fromcounts(N):
        """Histogram of an array of photon numbers ``N``."""
        h, bins = np.histogram(N, bins=np.arange(np.max(N) + 2))
        return hist1d(h, bins)

    @staticmethod
    def fromfs(fs, density=False, min=0, max=None, offset=1):
        """Histogram of the photon numbers of a frameseries.

        Parameters
        ----------
        density : bool
            passed to :func:`numpy.histogram`
        min, max : int
            first and last bin value (default 0 and ``max(N) + offset``)
        offset : int
            extra empty bins above the maximal photon number
        """
        vmax = np.max(fs.N) + offset if max is None else max
        h, bins = np.histogram(fs.N, bins=np.arange(min, vmax + 2), density=density)
        return hist1d(h, bins)

    @property
    def values(self):
        """Photon number of each bin."""
        return self.bins[:-1]

    def plot(self, log=False, normed=False):
        """Bar plot of the histogram (probabilities if ``normed``)."""
        plt.bar(self.values, self.hist / self.N if normed else self.hist, log=log)

    def _avg(self, power):
        return np.average(self.values.astype(float) ** power, weights=self.hist)

    def mean(self):
        """Mean photon number."""
        return self._avg(1)

    def mean2(self):
        """Squared mean photon number."""
        return self._avg(1) ** 2

    def avgn2(self):
        """Mean of the squared photon number."""
        return self._avg(2)

    def var(self):
        """Photon number variance."""
        return self.avgn2() - self.mean2()

    def g2(self):
        """Normalised second-order moment ``<n(n-1)> / <n>^2``."""
        return 1.0 + (self.avgn2() - self.mean2() - self.mean()) / self.mean2()

    def thmodes(self):
        """Number of modes assuming thermal statistics."""
        return self.mean2() / (self.avgn2() - self.mean2() - self.mean())

    def qmandel(self):
        """Mandel Q parameter."""
        return (self.var() - self.mean()) / self.mean()
