r"""
Photon-number statistics of a single series.

Every function accepts a frameseries (any subclass, e.g. timetags) or an array of
photon numbers per frame.  With ``uncert=True`` the result is an
:class:`uncertainties.ufloat` whose standard error is propagated from the *joint*
sampling distribution of all moments involved (their covariance is estimated from
the data), so that e.g. :math:`g^{(2)} = \langle n(n-1)\rangle / \langle n\rangle^2`
gets a correct error bar.
"""
import numpy as np
from scipy.stats import moment
from uncertainties import correlated_values, umath

from .frameseries import frameseries


def _counts(s):
    """photon number per frame of a frameseries (any subclass) or a plain array"""
    if isinstance(s, frameseries):
        return s.N
    if isinstance(s, np.ndarray):
        return s
    raise ValueError('expected a frameseries or an array of photon numbers')


def moments(samples, uncert=False):
    """Sample means of several per-frame quantities, optionally as correlated ufloats.

    Parameters
    ----------
    samples : list of arrays of equal length (one value per frame)
    uncert : bool
        return ufloats with the covariance of the means (sample covariance / n)

    Returns
    -------
    list of floats or of correlated ufloats
    """
    X = np.array([np.asarray(x, dtype=float) for x in samples])
    means = X.mean(axis=1)
    if not uncert:
        return list(means)
    cov = np.atleast_2d(np.cov(X)) / X.shape[1]
    return list(correlated_values(means, cov))


def centralmoment(s, m):
    """Central moment of order ``m`` of the photon number."""
    return moment(_counts(s), m)


def rawmoment(s, m, uncert=False):
    r"""Raw moment :math:`\langle n^m \rangle`."""
    N = _counts(s).astype(float)
    return moments([N ** m], uncert)[0]


def mean(s, uncert=False):
    r"""
    Mean photon number :math:`\langle n \rangle = \sum_i n_i / N_{frames}`.

    Examples
    --------
    >>> fs.mean()
    0.553
    """
    return rawmoment(s, 1, uncert)


def var(s, uncert=False):
    r"""Photon-number variance :math:`\langle n^2 \rangle - \langle n \rangle^2`."""
    N = _counts(s).astype(float)
    m1, m2 = moments([N, N * N], uncert)
    return m2 - m1 ** 2


def std(s, uncert=False):
    """Photon-number standard deviation."""
    v = var(s, uncert)
    return umath.sqrt(v) if uncert else np.sqrt(v)


def g2(s, uncert=False):
    r"""Second-order autocorrelation :math:`g^{(2)} = \langle n(n-1) \rangle / \langle n \rangle^2`
    (1 for Poissonian, 2 for single-mode thermal light, < 1 for sub-Poissonian light)."""
    N = _counts(s).astype(float)
    f, m = moments([N * (N - 1), N], uncert)
    return f / m ** 2


def qmandel(fs, uncert=False):
    r"""
    Mandel Q parameter

    .. math:: Q = (\Delta^2 n - \langle n \rangle) / \langle n \rangle

    ``Q = 0`` for Poissonian, ``Q > 0`` for super- and ``Q < 0`` for
    sub-Poissonian photon statistics.
    """
    N = _counts(fs).astype(float)
    m1, m2 = moments([N, N * N], uncert)
    return (m2 - m1 ** 2 - m1) / m1


def subbinomial(fs, N, uncert=False):
    r"""
    Sub-binomial parameter

    .. math:: Q_B = Q + \langle n \rangle / N

    after Sperling, Vogel and Agarwal [1]_, where :math:`Q` is the Mandel parameter and
    :math:`N` the number of detection channels (modes/pixels/time bins) the photons are
    distributed over.  :math:`Q_B = 0` for binomial statistics, :math:`Q_B < 0` is
    nonclassical sub-binomial light.

    References
    ----------
    .. [1] J. Sperling, W. Vogel, and G. S. Agarwal, "Sub-binomial light",
       `Phys. Rev. Lett. 109, 093601 (2012) <https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.109.093601>`_.
    """
    n = _counts(fs).astype(float)
    m1, m2 = moments([n, n * n], uncert)
    return (m2 - m1 ** 2 - m1) / m1 + m1 / N


def thmodes(fs, uncert=False):
    r"""
    Number of modes estimated assuming thermal statistics

    .. math:: M = \langle n \rangle^2 / (\Delta^2 n - \langle n \rangle)

    See Also
    --------
    qmandel : related Mandel Q parameter
    """
    N = _counts(fs).astype(float)
    m1, m2 = moments([N, N * N], uncert)
    return m1 ** 2 / (m2 - m1 ** 2 - m1)
