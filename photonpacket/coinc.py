"""
N-fold coincidences between frame series (any order, any dimensionality).

This is the high-level interface to :func:`photonpacket.kernels.coinc_frames`.
Every function takes :class:`~photonpacket.frameseries.frameseries` objects
(2-D camera frames, ``d=2``) or :class:`~photonpacket.timetags.timetags`
(``d=1``) - anything with ``.photons``, ``.idxs`` and ``.shape``.

Passing the *same* series several times means "several photons from the same
frame": ``coincn(fs, fs, fs, same_distinct=True)`` is the third-order
autocoincidence (all ordered triples of distinct photons), and
``mode='less'`` visits each unordered triple once.
"""
import numpy as np
from . import kernels as K

__all__ = ['coincn', 'bincoincn', 'sumdiff_hist', 'count_coincn', 'g2map', 'g2_region_map']


def _slots(series):
    """series per slot -> (photons list, idxs list, same-ids)"""
    ids = {}
    same = [ids.setdefault(id(s), len(ids)) for s in series]
    return [s.photons for s in series], [s.idxs for s in series], same


def _rel(series, mode):
    same = _slots(series)[2]
    return K.make_rel(len(series), same, mode)


def coincn(*series, mode='diff', nmin=1, nmax=-1):
    """Collect all n-fold coincidences.

    Parameters
    ----------
    *series : frameseries
        one per slot; repeat an object to take several photons from it
    mode : {'diff', 'less'}
        for slots from the same series: all ordered tuples of distinct photons
        ('diff') or each unordered combination once ('less')
    nmin, nmax : int
        use only frames with ``nmin <= N <= nmax`` photons

    Returns
    -------
    ndarray, shape (Ncoinc, sum of d)
        coordinates of slot 0, then slot 1, ...
    """
    ph, ix, _ = _slots(series)
    return K.coinc_frames(ph, ix, rel=_rel(series, mode), mode='collect', nmin=nmin, nmax=nmax)


def count_coincn(*series, mode='diff', nmin=1, nmax=-1):
    """Number of n-fold coincidences (no memory for the tuples)."""
    ph, ix, _ = _slots(series)
    return K.coinc_frames(ph, ix, rel=_rel(series, mode), mode='count', nmin=nmin, nmax=nmax)


def bincoincn(*series, mode='diff', dtype=np.uint32, nmin=1, nmax=-1):
    """Full histogram of n-fold coincidences.

    The output has ``n*d`` dimensions ordered ``(x_1..x_n, y_1..y_n, ...)``
    - for two 2-D series this is the familiar ``hist[x1, x2, y1, y2]``.
    """
    d = series[0].photons.shape[1]
    n = len(series)
    shape = []
    for c in range(d):
        shape += [int(s.shape[c]) for s in series]
    W = np.zeros((n * d, n), np.int64)
    col = np.zeros(n * d, np.int64)
    for c in range(d):
        for k in range(n):
            W[c * n + k, k] = 1
            col[c * n + k] = c
    hist = np.zeros(shape, dtype)
    ph, ix, _ = _slots(series)
    return K.coinc_frames(ph, ix, rel=_rel(series, mode), W=W, col=col, hist=hist, nmin=nmin, nmax=nmax)


def sumdiff_hist(*series, signs=None, mode='diff', dtype=np.uint32, nmin=1, nmax=-1):
    """Histogram in total sum/difference variables.

    For every coordinate ``c`` the n photons are combined as
    ``sum_k signs[c][k] * x_k[c]`` (default signs: ``+`` for the first photon
    and ``-`` for the others, i.e. a difference; for two photons
    ``signs=[(1,1),(1,-1)]`` gives (sum in x, difference in y)).  The result
    is shifted so that all values are non-negative.
    """
    d = series[0].photons.shape[1]
    n = len(series)
    if signs is None:
        signs = [[1] + [-1] * (n - 1)] * d
    W = np.array(signs, np.int64).reshape(d, n)
    shift = np.zeros(d, np.int64)
    shape = []
    for c in range(d):
        ext = [int(s.shape[c]) - 1 for s in series]
        lo = sum(W[c, k] * ext[k] for k in range(n) if W[c, k] < 0)
        hi = sum(W[c, k] * ext[k] for k in range(n) if W[c, k] > 0)
        shift[c] = -lo
        shape.append(hi - lo + 1)
    hist = np.zeros(shape, dtype)
    ph, ix, _ = _slots(series)
    return K.coinc_frames(ph, ix, rel=_rel(series, mode), W=W, col=np.arange(d), shift=shift,
                          hist=hist, nmin=nmin, nmax=nmax)


def g2map(a, b=None, binsize=1, col=0, mode='diff'):
    """Frame-resolved second-order correlation map ``g2(x_a, x_b)``.

    Counts coincidences of one photon of ``a`` at coordinate ``x_a`` (column
    ``col``) with one photon of ``b`` at ``x_b`` *in the same frame*, and
    divides by the accidental level expected for uncorrelated photons,
    ``h_a(x_a) h_b(x_b) / Nframes`` (``h`` = photons per bin summed over frames).

    The typical use is time-resolved photon pairs - e.g. write and read photons
    of a quantum memory - where each frame is one experimental repetition::

        coinc, acc, g2 = pp.coinc.g2map(write_tags, read_tags, binsize=8)

    Parameters
    ----------
    a, b : frameseries / timetags
        ``b=None`` correlates ``a`` with itself (distinct photons only)
    binsize : int
        coordinate bin size (time tags are usually binned coarser than the clock tick)
    col : int
        photon column to correlate (0 = time for tags, x for camera frames)

    Returns
    -------
    coinc : ndarray (nbins_a, nbins_b)  measured coincidences
    acc : ndarray                        accidental coincidences
    g2 : ndarray                         ``coinc / acc`` (NaN where ``acc == 0``)
    """
    same = b is None or b is a
    b = a if same else b
    na = -(-int(a.shape[col]) // binsize)
    nb = -(-int(b.shape[col]) // binsize)
    pa = (a.photons[:, col:col + 1].astype(np.int64) // binsize)
    pb = pa if same else (b.photons[:, col:col + 1].astype(np.int64) // binsize)
    hist = np.zeros((na, nb), np.int64)
    K.coinc_frames([pa, pb], [a.idxs, b.idxs], rel=K.make_rel(2, [0, 0] if same else [0, 1], mode),
                   W=np.array([[1, 0], [0, 1]]), col=np.array([0, 0]), hist=hist)
    ha = np.bincount(pa[:, 0], minlength=na)[:na].astype(float)
    hb = ha if same else np.bincount(pb[:, 0], minlength=nb)[:nb].astype(float)
    acc = np.outer(ha, hb) / a.Nframes
    # for uncorrelated (Poissonian) photons <n_u n_v> = <n_u><n_v> and, for distinct photons of
    # one series, <n_u (n_u - 1)> = <n_u>^2 - so the same formula holds on the diagonal
    if same and mode == 'less':
        acc /= 2                         # each unordered pair is counted once
    with np.errstate(divide='ignore', invalid='ignore'):
        g2 = np.where(acc > 0, hist / acc, np.nan)
    return hist, acc, g2


def _disc(radius):
    """Disc kernel with the same membership rule as :class:`photonpacket.region.circle`."""
    r = int(np.ceil(radius))
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y < radius ** 2).astype(float)


def g2_region_map(fs, region, radius=0, min_mean=0.0):
    """Cross-correlation g2 between a reference region and a disc around every pixel.

    For every pixel ``p`` this is ``stat2d.g2(N_ref, N_disc(p))`` with ``N_ref`` the photon
    number in ``region`` and ``N_disc(p)`` the photon number in a disc of ``radius``
    around ``p`` (``radius=0``: the pixel itself) - computed in one pass instead of
    one region selection per pixel: the photon image weighted by each frame's
    ``N_ref`` gives ``<N_ref N_disc>`` after convolution with the disc.

    Photons inside the reference region are left out of the discs, so the map
    near the reference shows no self-correlation.

    Parameters
    ----------
    fs : frameseries (2-D)
    region : region
        the reference region
    radius : float
        disc radius in pixels
    min_mean : float
        pixels whose disc holds fewer photons per frame on average are NaN

    Returns
    -------
    g2 : ndarray of the frame shape
    mean : ndarray, mean photon number per frame in the disc around each pixel
    """
    from scipy.signal import fftconvolve
    inside = np.asarray(region.getmask(fs.photons), dtype=bool)
    frame_of = np.repeat(np.arange(fs.Nframes), fs.N)
    n_ref = np.bincount(frame_of[inside], minlength=fs.Nframes).astype(float)
    shape = tuple(int(s) for s in fs.shape[:2])
    ph = fs.photons[~inside, :2].astype(np.int64)
    ok = (ph[:, 0] < shape[0]) & (ph[:, 1] < shape[1])
    flat = np.ravel_multi_index((ph[ok, 0], ph[ok, 1]), shape)
    w = n_ref[frame_of[~inside][ok]]
    img = np.bincount(flat, minlength=shape[0] * shape[1]).reshape(shape).astype(float)
    wimg = np.bincount(flat, weights=w, minlength=shape[0] * shape[1]).reshape(shape)
    if radius > 0:
        k = _disc(radius)
        img = np.round(fftconvolve(img, k, mode='same'), 6)
        wimg = np.round(fftconvolve(wimg, k, mode='same'), 6)
    mean = img / fs.Nframes
    with np.errstate(divide='ignore', invalid='ignore'):
        g2 = (wimg / fs.Nframes) / (n_ref.mean() * mean)
    g2[(mean <= min_mean) | ~np.isfinite(g2)] = np.nan
    return g2, mean
