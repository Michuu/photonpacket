r"""
Photon-number correlations between two series (same frames).

Functions accept two frameseries or two arrays of photon numbers per frame.  With
``uncert=True`` the uncertainty is propagated from the joint sampling distribution of
all moments involved (see :func:`photonpacket.stat1d.moments`).
"""
import functools

import numpy as np
from uncertainties import umath

from .frameseries import frameseries
from .exceptions import FrameSeriesLenError
from .stat1d import moments


def checkfs(fs1, fs2):
    """Raise :class:`FrameSeriesLenError` if two frameseries differ in frame count."""
    if len(fs1) != len(fs2):
        raise FrameSeriesLenError()


def checkcounts(N1, N2):
    """Raise :class:`FrameSeriesLenError` if two count arrays differ in length."""
    if N1.shape[0] != N2.shape[0]:
        raise FrameSeriesLenError()


def _pair(s1, s2):
    if isinstance(s1, frameseries) and isinstance(s2, frameseries):
        checkfs(s1, s2)
        return s1.N.astype(float), s2.N.astype(float)
    if isinstance(s1, np.ndarray) and isinstance(s2, np.ndarray):
        checkcounts(s1, s2)
        return s1.astype(float), s2.astype(float)
    raise ValueError('expected two frameseries or two arrays of photon numbers')


def prepcounts(func):
    """Decorator: call ``func(N1, N2, ...)`` with photon numbers from frameseries or arrays."""
    @functools.wraps(func)
    def countsfunc(s1, s2, *args, **kwargs):
        return func(*_pair(s1, s2), *args, **kwargs)
    return countsfunc


@prepcounts
def rawmoment(N1, N2, i, j, uncert=False):
    r"""Raw joint moment :math:`\langle n_1^i n_2^j \rangle`."""
    return moments([N1 ** i * N2 ** j], uncert)[0]


@prepcounts
def g2(N1, N2, uncert=False):
    r"""Cross-correlation :math:`g^{(2)}_{12} = \langle n_1 n_2 \rangle / (\langle n_1 \rangle \langle n_2 \rangle)`."""
    a, b, c = moments([N1 * N2, N1, N2], uncert)
    return a / (b * c)


@prepcounts
def covar(N1, N2, uncert=False):
    r"""Photon-number covariance :math:`\langle n_1 n_2 \rangle - \langle n_1 \rangle \langle n_2 \rangle`."""
    a, b, c = moments([N1 * N2, N1, N2], uncert)
    return a - b * c


def cov(s1, s2, uncert=False):
    """Short for :func:`covar`."""
    return covar(s1, s2, uncert)


@prepcounts
def corr(N1, N2, uncert=False):
    """Pearson correlation coefficient of the photon numbers."""
    a, b, c, d, e = moments([N1 * N2, N1, N2, N1 * N1, N2 * N2], uncert)
    sq = umath.sqrt if uncert else np.sqrt
    return (a - b * c) / sq((d - b ** 2) * (e - c ** 2))


@prepcounts
def fanofactor(N1, N2, uncert=False):
    r"""Fano factor of the photon-number difference,
    :math:`\mathrm{Var}(n_1 - n_2) / (\langle n_1 \rangle + \langle n_2 \rangle)`
    (< 1: noise reduction below the shot-noise level)."""
    a, b, c, d, e = moments([N1 * N2, N1, N2, N1 * N1, N2 * N2], uncert)
    return ((d - b ** 2) + (e - c ** 2) - 2 * (a - b * c)) / (b + c)


@prepcounts
def Wfactor(N1, N2):
    r"""Mean-weighted noise reduction factor:
    :math:`\mathrm{Var}(n_1/\langle n_1\rangle - n_2/\langle n_2\rangle) / (1/\langle n_1\rangle + 1/\langle n_2\rangle)`."""
    m1, m2 = N1.mean(), N2.mean()
    return np.var(N1 / m1 - N2 / m2) / (1.0 / m1 + 1.0 / m2)


@prepcounts
def R2(N1, N2, uncert=False):
    r"""Cauchy-Schwarz parameter :math:`R = (g^{(2)}_{12})^2 / (g^{(2)}_{11} g^{(2)}_{22})
    = \langle n_1 n_2 \rangle^2 / (\langle n_1(n_1-1) \rangle \langle n_2(n_2-1) \rangle)`
    (R > 1 violates the classical Cauchy-Schwarz inequality)."""
    a, f1, f2 = moments([N1 * N2, N1 * (N1 - 1), N2 * (N2 - 1)], uncert)
    return a ** 2 / (f1 * f2)
