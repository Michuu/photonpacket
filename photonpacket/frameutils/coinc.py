"""Compat wrappers with the signatures of the old Cython ``coinc`` module."""
import numpy as np
from .. import kernels as K


def _interleave(c, n, d):
    """collected layout (slot-major) -> legacy layout (x1,x2,y1,y2)"""
    return c.reshape(len(c), n, d).transpose(0, 2, 1).reshape(len(c), n * d)


def coinc(frame1, frame2):
    c = K.coinc_frames([frame1, frame2], [np.array([0, len(frame1)]), np.array([0, len(frame2)])], mode='collect')
    return _interleave(c, 2, frame1.shape[1])


def _single(frames):
    return [np.array([0, len(f)]) for f in frames]


def coinc3(f1, f2, f3):
    c = K.coinc_frames([f1, f2, f3], _single([f1, f2, f3]), mode='collect')
    return _interleave(c, 3, f1.shape[1])


def coinc4(f1, f2, f3, f4):
    c = K.coinc_frames([f1, f2, f3, f4], _single([f1, f2, f3, f4]), mode='collect')
    return _interleave(c, 4, f1.shape[1])


def coinc4_2(f1, f2):
    fr = [f1, f2, f1, f2]
    c = K.coinc_frames(fr, _single(fr), rel=K.make_rel(4, [0, 1, 0, 1], 'less'), mode='collect')
    return _interleave(c, 4, f1.shape[1])


def autocoinc(frame):
    c = K.coinc_frames([frame, frame], _single([frame] * 2), rel=K.make_rel(2, [0, 0]), mode='collect')
    return _interleave(c, 2, frame.shape[1])


def _bin(frames, same, hist, W, col, shift, mode='diff'):
    K.coinc_frames(frames, _single(frames), rel=K.make_rel(len(frames), same, mode),
                   W=W, col=col, shift=shift, hist=hist)


_ID4 = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])


def bincoinc(frame1, frame2, hist):
    W = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
    _bin([frame1, frame2], [0, 1], hist, W, np.array([0, 0, 1, 1]), np.zeros(4))


def binautocoinc(frame, hist):
    W = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
    _bin([frame, frame], [0, 0], hist, W, np.array([0, 0, 1, 1]), np.zeros(4))


def _sd(signs, shape, mult=1):
    s = np.array(signs)
    shift = np.where(s == -1, mult * (np.array(shape) - 1), 0)
    return s, shift


def bincoincsd(frame1, frame2, hist, signs, shape):
    s, shift = _sd(signs, shape)
    W = np.array([[1, s[0]], [1, s[1]]])
    _bin([frame1, frame2], [0, 1], hist, W, np.array([0, 1]), shift)


def bincoinc_4d_sd(frame1, frame2, hist, shape):
    W = np.array([[1, 1], [1, -1], [1, 1], [1, -1]])
    shift = np.array([0, shape[0] - 1, 0, shape[1] - 1])
    _bin([frame1, frame2], [0, 1], hist, W, np.array([0, 0, 1, 1]), shift)


def binautocoincsd(frame1, hist, signs, shape):
    s = np.array(signs)
    shift = np.where(s == -1, (np.array(hist.shape) + 1) // 2 - 1, 0)
    W = np.array([[1, s[0]], [1, s[1]]])
    _bin([frame1, frame1], [0, 0], hist, W, np.array([0, 1]), shift)


def bincoinc4sd(frame1, frame2, hist, signs, shape):
    s, shift = _sd(signs, shape, 2)
    W = np.array([[1, s[0], 1, s[0]], [1, s[1], 1, s[1]]])
    _bin([frame1, frame2, frame1, frame2], [0, 1, 0, 1], hist, W, np.array([0, 1]), shift, 'less')


def bincoinc4sd2(f1, f2, f3, f4, hist, signs, shape):
    s, shift = _sd(signs, shape, 2)
    W = np.array([[1, s[0], 1, s[0]], [1, s[1], 1, s[1]]])
    _bin([f1, f2, f3, f4], [0, 1, 2, 3], hist, W, np.array([0, 1]), shift)


def bincount2d(cframe, hist):
    ok = (cframe[:, 0] < hist.shape[0]) & (cframe[:, 1] < hist.shape[1])
    np.add.at(hist, (cframe[ok, 0], cframe[ok, 1]), 1)
