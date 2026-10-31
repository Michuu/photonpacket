"""Compat wrappers with the signatures of the old Cython ``accum`` module."""
import numpy as np
from .. import kernels as K
from . import coinc as _c


def concat_coinc(p1, i1, p2, i2):
    c = K.coinc_frames([p1, p2], [i1, i2], mode='collect')
    return _c._interleave(c, 2, p1.shape[1])


def concat_autocoinc(p1, i1):
    c = K.coinc_frames([p1, p1], [i1, i1], rel=K.make_rel(2, [0, 0]), mode='collect')
    return _c._interleave(c, 2, p1.shape[1])


def concat_coinc3(p1, i1, p2, i2, p3, i3, constr=None):
    c = _c._interleave(K.coinc_frames([p1, p2, p3], [i1, i2, i3], mode='collect'), 3, p1.shape[1])
    return c if constr is None else c[constr(c)]


def concat_coinc4(p1, i1, p2, i2, p3, i3, p4, i4, constr=None):
    c = _c._interleave(K.coinc_frames([p1, p2, p3, p4], [i1, i2, i3, i4], mode='collect'), 4, p1.shape[1])
    return c if constr is None else c[constr(c)]


def _frames(p, i):
    return [p[a:b] for a, b in zip(i[:-1], i[1:])]


def accum_bincoinc(p1, i1, p2, i2, accum):
    W = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
    K.coinc_frames([p1, p2], [i1, i2], W=W, col=np.array([0, 0, 1, 1]), hist=accum)


def accum_bincoinc_4d_sd(p1, i1, p2, i2, accum, shape):
    W = np.array([[1, 1], [1, -1], [1, 1], [1, -1]])
    shift = np.array([0, shape[0] - 1, 0, shape[1] - 1])
    K.coinc_frames([p1, p2], [i1, i2], W=W, col=np.array([0, 0, 1, 1]), shift=shift, hist=accum)


def accum_bincoincsd(p1, i1, p2, i2, accum, signs, shape):
    s, shift = _c._sd(signs, shape)
    K.coinc_frames([p1, p2], [i1, i2], W=np.array([[1, s[0]], [1, s[1]]]), col=np.array([0, 1]),
                   shift=shift, hist=accum)


def accum_bincoinc4sd(p1, i1, p2, i2, accum, signs, shape):
    s, shift = _c._sd(signs, shape, 2)
    W = np.array([[1, s[0], 1, s[0]], [1, s[1], 1, s[1]]])
    K.coinc_frames([p1, p2, p1, p2], [i1, i2, i1, i2], rel=K.make_rel(4, [0, 1, 0, 1], 'less'),
                   W=W, col=np.array([0, 1]), shift=shift, hist=accum)


def accum_bincoinc4sd2(p1, i1, p2, i2, p3, i3, p4, i4, accum, signs, shape):
    s, shift = _c._sd(signs, shape, 2)
    W = np.array([[1, s[0], 1, s[0]], [1, s[1], 1, s[1]]])
    K.coinc_frames([p1, p2, p3, p4], [i1, i2, i3, i4], W=W, col=np.array([0, 1]), shift=shift, hist=accum)


def accum_binautocoincsd(p1, i1, accum, signs, shape, **kwargs):
    s = np.array(signs)
    shift = np.where(s == -1, (np.array(accum.shape) + 1) // 2 - 1, 0)
    K.coinc_frames([p1, p1], [i1, i1], rel=K.make_rel(2, [0, 0]),
                   W=np.array([[1, s[0]], [1, s[1]]]), col=np.array([0, 1]), shift=shift, hist=accum,
                   nmin=kwargs.get('minphotons', 1), nmax=kwargs.get('maxphotons', -1))
