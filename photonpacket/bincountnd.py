"""N-dimensional counting."""
import numpy as np


def bincountnd(array, shape):
    """Multidimensional histogram of integer coordinates; the n-d ``numpy.bincount``.

    Parameters
    ----------
    array : ndarray, shape (N, d)
        one row of non-negative integer coordinates per event
    shape : tuple of int
        size of each of the ``d`` dimensions; events outside are an error

    Returns
    -------
    ndarray of shape ``shape`` with the number of events in each cell.
    """
    shape = tuple(int(s) for s in shape)
    flat = np.ravel_multi_index(tuple(np.asarray(array, dtype=np.int64).T), shape)
    return np.bincount(flat, minlength=int(np.prod(shape))).reshape(shape)
