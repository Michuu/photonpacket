"""
Numba kernels: the compute core of photonpacket.

This module replaces the former Cython extensions (``frameutils.coinc``,
``frameutils.accum``, ``frameutils.arraysplit``, ``index_raw_file``).

Everything here works on the *flat frameseries layout*::

    photons : (Nphotons, d) integer array   - d coordinates per photon
    idxs    : (Nframes+1,)  integer array   - frame i is photons[idxs[i]:idxs[i+1]]

with any integer dtype (numba compiles one specialisation per dtype; there is
no fused-type list to maintain any more).  A time-tag series is simply the
``d == 1`` case.

N-fold coincidences
-------------------
All coincidence functionality is built on a single enumerator,
:func:`coinc_frames`, which walks every *n*-tuple of photons ("slots") of one
frame, where each slot draws from one frameseries.  Slots that draw from the
same series are related by a rule (``rel``):

* ``REL_NONE``  (0) - slots are unrelated (different series, or repetition allowed)
* ``REL_DIFF``  (1) - the two photons must be different photons
* ``REL_LESS``  (2) - strictly increasing photon index (each unordered
  combination is visited exactly once)

Every tuple is projected onto the output coordinates by a small integer linear
map: ``out[j] = shift[j] + sum_k W[j,k] * photons_k[row_k, col[j]]``.  Sum and
difference variables, full n-dimensional histograms and plain 1-D correlation
histograms are all special cases (see :mod:`photonpacket.coinc`).
"""
import numpy as np
from numba import njit

REL_NONE, REL_DIFF, REL_LESS = 0, 1, 2

MODE_COUNT, MODE_FILL, MODE_BIN = 0, 1, 2

#: largest coincidence array (bytes) that ``coinc_frames(mode='collect')`` will allocate
COLLECT_LIMIT = 4 * 1024 ** 3

__all__ = ['REL_NONE', 'REL_DIFF', 'REL_LESS', 'coinc_frames', 'make_rel',
           'scan_blocks', 'scan_index_words', 'gather_blocks', 'corr_frames',
           'unwrap_counter']


# --------------------------------------------------------------------------
# generic n-fold enumerator
# --------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def _walk_frame(phs, starts, cnts, rel, W, col, shift, hshape, mode, out, nout, hist):
    """Enumerate all valid n-tuples of one frame.

    ``phs`` is a tuple of n photon arrays (one per slot), ``starts``/``cnts``
    the frame slice per slot.  Depending on ``mode`` the tuples are counted,
    written to ``out`` (starting at row ``nout``) or binned into the flat
    ``hist``.  Returns the updated number of tuples.
    """
    n = len(phs)
    nd = W.shape[0]
    rows = np.empty(n, np.int64)          # chosen row per slot
    # level L handles slot n-1-L, so slot 0 changes fastest (legacy ordering)
    level = 0
    rows[n - 1] = -1
    count = 0
    while level >= 0:
        slot = n - 1 - level
        rows[slot] += 1
        if rows[slot] >= cnts[slot]:
            level -= 1
            continue
        ok = True
        for l2 in range(level):
            s2 = n - 1 - l2                # already fixed slot, s2 > slot
            r = rel[slot, s2]
            if r == REL_DIFF:
                if rows[slot] == rows[s2]:
                    ok = False
                    break
            elif r == REL_LESS:
                if rows[slot] >= rows[s2]:
                    ok = False
                    break
        if not ok:
            continue
        if level < n - 1:
            level += 1
            rows[n - 1 - level] = -1
            continue
        # a complete tuple
        if mode == MODE_FILL:
            c = 0
            for k in range(n):
                for j in range(phs[k].shape[1]):
                    out[nout + count, c] = phs[k][starts[k] + rows[k], j]
                    c += 1
        elif mode == MODE_BIN:
            flat = 0
            inside = True
            for j in range(nd):
                v = shift[j]
                for k in range(n):
                    if W[j, k] != 0:
                        v += W[j, k] * np.int64(phs[k][starts[k] + rows[k], col[j]])
                if v < 0 or v >= hshape[j]:
                    inside = False
                    break
                flat = flat * hshape[j] + v
            if inside:
                hist[flat] += 1
        count += 1
    return count


@njit(cache=True, nogil=True)
def _frames_loop(phs, idxs, rel, W, col, shift, hshape, mode, out, hist, nmin, nmax):
    n = len(phs)
    nf = idxs[0].shape[0] - 1
    starts = np.empty(n, np.int64)
    cnts = np.empty(n, np.int64)
    total = 0
    for f in range(nf):
        skip = False
        for k in range(n):
            starts[k] = idxs[k][f]
            cnts[k] = idxs[k][f + 1] - idxs[k][f]
            if cnts[k] == 0 or cnts[k] < nmin or (nmax >= 0 and cnts[k] > nmax):
                skip = True
        if skip:
            continue
        total += _walk_frame(phs, starts, cnts, rel, W, col, shift, hshape,
                             mode, out, total, hist)
    return total


def make_rel(n, same=None, mode='diff'):
    """Build the ``rel`` matrix for ``n`` slots.

    Parameters
    ----------
    n : int
        number of slots (the coincidence order)
    same : sequence of int, optional
        series id per slot (default: all distinct series, no relation).
        Slots sharing an id are drawn from the same series.
    mode : {'diff', 'less'}
        relation for slots of the same series: 'diff' visits all ordered
        tuples of distinct photons (legacy ``autocoinc``); 'less' visits every
        unordered combination once (legacy ``coinc4_2``).
    """
    rel = np.zeros((n, n), np.int64)
    if same is None:
        return rel
    r = {'diff': REL_DIFF, 'less': REL_LESS}[mode]
    for a in range(n):
        for b in range(a + 1, n):
            if same[a] == same[b]:
                rel[a, b] = r
    return rel


def _prep(photons, idxs):
    n = len(photons)
    if len(idxs) != n:
        raise ValueError('need one idxs array per photons array')
    dt = np.result_type(*[p.dtype for p in photons])
    phs = tuple(np.ascontiguousarray(p, dtype=dt) for p in photons)
    ix = tuple(np.ascontiguousarray(i, dtype=np.int64) for i in idxs)
    if len({len(i) for i in ix}) != 1:
        raise ValueError('all series must have the same number of frames')
    return phs, ix


def coinc_frames(photons, idxs, rel=None, mode='bin', W=None, col=None,
                 shift=None, hist=None, nmin=1, nmax=-1):
    """Frame-by-frame n-fold coincidences (the single generic kernel).

    Parameters
    ----------
    photons : sequence of (N_k, d_k) arrays
        one array per *slot*; repeat an array to draw several slots from the
        same series.  Arrays are cast to a common integer dtype.
    idxs : sequence of arrays
        matching frame index arrays
    rel : (n, n) int array, optional
        slot relations, see :func:`make_rel` (default: all unrelated)
    mode : {'bin', 'collect', 'count'}
        'bin' adds tuples into ``hist`` (modified in place and returned);
        'collect' returns an array with the photon coordinates of all tuples
        side by side, shape ``(Ncoinc, sum(d_k))``; 'count' returns only the
        number of tuples.
    W, col, shift : arrays
        projection for mode 'bin' (see module docstring); ``W`` has shape
        ``(ndim_out, n)``, ``col`` and ``shift`` ``(ndim_out,)``.
    hist : ndarray
        C-contiguous histogram with ``ndim_out`` dimensions (mode 'bin').
        Tuples falling outside it are ignored.
    nmin, nmax : int
        only frames where every involved series has between ``nmin`` and
        ``nmax`` photons are used (``nmax < 0``: unlimited).  ``nmin >= 1``
        always, as empty frames cannot contribute.
    """
    phs, ix = _prep(photons, idxs)
    n = len(phs)
    rel = np.zeros((n, n), np.int64) if rel is None else np.asarray(rel, np.int64)
    nmin = max(int(nmin), 1)
    dummy_out = np.empty((0, 0), phs[0].dtype)
    dummy_hist = np.empty(0, np.int64)
    W_ = np.zeros((1, n), np.int64) if W is None else np.ascontiguousarray(W, np.int64)
    col_ = np.zeros(W_.shape[0], np.int64) if col is None else np.ascontiguousarray(col, np.int64)
    shift_ = np.zeros(W_.shape[0], np.int64) if shift is None else np.ascontiguousarray(shift, np.int64)
    hshape = np.zeros(W_.shape[0], np.int64)
    if mode == 'count':
        return _frames_loop(phs, ix, rel, W_, col_, shift_, hshape, MODE_COUNT,
                            dummy_out, dummy_hist, nmin, nmax)
    if mode == 'collect':
        total = _frames_loop(phs, ix, rel, W_, col_, shift_, hshape, MODE_COUNT,
                             dummy_out, dummy_hist, nmin, nmax)
        nbytes = total * sum(p.shape[1] for p in phs) * phs[0].dtype.itemsize
        if nbytes > COLLECT_LIMIT:
            raise MemoryError(
                '%d coincidences (%.1f GB) - too many to collect. Histogram them instead '
                "(mode='bin', bincoincn, sumdiff_hist), use shorter frames, or raise "
                'photonpacket.kernels.COLLECT_LIMIT. For continuous time tags use '
                'photonpacket.timecorr (g2_delay, g3_delay, coinc_window).' % (total, nbytes / 1e9))
        out = np.empty((total, sum(p.shape[1] for p in phs)), phs[0].dtype)
        _frames_loop(phs, ix, rel, W_, col_, shift_, hshape, MODE_FILL,
                     out, dummy_hist, nmin, nmax)
        return out
    if mode == 'bin':
        if hist is None or W is None:
            raise ValueError("mode 'bin' needs hist and W")
        if not hist.flags.c_contiguous:
            raise ValueError('hist must be C-contiguous')
        if hist.ndim != W_.shape[0]:
            raise ValueError('hist.ndim must equal W.shape[0]')
        hshape = np.array(hist.shape, np.int64)
        _frames_loop(phs, ix, rel, W_, col_, shift_, hshape, MODE_BIN,
                     dummy_out, hist.reshape(-1), nmin, nmax)
        return hist
    raise ValueError("mode must be 'bin', 'collect' or 'count'")


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# windowed correlation histograms (frames and continuous streams)
# --------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def _corr_frames(phs, idxs, rel, W, col, lo2, bs, hshape, sortcol, wlo2, whi2, hist, nmin):
    n = len(phs)
    nd = W.shape[0]
    nf = idxs[0].shape[0] - 1
    st = np.empty(n, np.int64)
    cnt = np.empty(n, np.int64)
    rlo = np.zeros(n, np.int64)          # candidate rows [rlo, rhi) per slot (frame-relative)
    rhi = np.zeros(n, np.int64)
    plo = np.zeros(n, np.int64)
    phi = np.zeros(n, np.int64)
    rows = np.empty(n, np.int64)
    total = 0
    for f in range(nf):
        skip = False
        for k in range(n):
            st[k] = idxs[k][f]
            cnt[k] = idxs[k][f + 1] - idxs[k][f]
            if cnt[k] < nmin:
                skip = True
        if skip:
            continue
        for k in range(n):
            plo[k] = 0
            phi[k] = 0
        for i in range(cnt[0]):
            rows[0] = i
            if sortcol >= 0:
                x0 = np.int64(phs[0][st[0] + i, sortcol])
                for k in range(1, n):
                    while plo[k] < cnt[k] and 2 * (np.int64(phs[k][st[k] + plo[k], sortcol]) - x0) < wlo2[k]:
                        plo[k] += 1
                    if phi[k] < plo[k]:
                        phi[k] = plo[k]
                    while phi[k] < cnt[k] and 2 * (np.int64(phs[k][st[k] + phi[k], sortcol]) - x0) < whi2[k]:
                        phi[k] += 1
                    rlo[k] = plo[k]
                    rhi[k] = phi[k]
            else:
                for k in range(1, n):
                    rlo[k] = 0
                    rhi[k] = cnt[k]
            if n == 1:
                continue
            if n == 2 and nd == 1:
                # one-axis pairs (every g2(tau)): constants hoisted out of the hot loop
                diff = rel[0, 1] == REL_DIFF
                less = rel[0, 1] == REL_LESS
                w0, w1, c0, l2, b2, hs = W[0, 0], W[0, 1], col[0], lo2[0], 2 * bs[0], hshape[0]
                v0 = w0 * np.int64(phs[0][st[0] + i, c0])
                ph1 = phs[1]
                s1 = st[1]
                for r1 in range(rlo[1], rhi[1]):
                    if (diff and r1 == i) or (less and r1 <= i):
                        continue
                    num = 2 * (v0 + w1 * np.int64(ph1[s1 + r1, c0])) - l2
                    if num >= 0:
                        b = num // b2
                        if b < hs:
                            hist[b] += 1
                            total += 1
                continue
            if n == 2:
                # pairs: a direct loop (no tuple bookkeeping)
                diff = rel[0, 1] == REL_DIFF
                less = rel[0, 1] == REL_LESS
                for r1 in range(rlo[1], rhi[1]):
                    if (diff and r1 == i) or (less and r1 <= i):
                        continue
                    flat = 0
                    inside = True
                    for j in range(nd):
                        v = W[j, 0] * np.int64(phs[0][st[0] + i, col[j]]) + \
                            W[j, 1] * np.int64(phs[1][st[1] + r1, col[j]])
                        num = 2 * v - lo2[j]
                        if num < 0:
                            inside = False
                            break
                        b = num // (2 * bs[j])
                        if b >= hshape[j]:
                            inside = False
                            break
                        flat = flat * hshape[j] + b
                    if inside:
                        hist[flat] += 1
                        total += 1
                continue
            # depth-first enumeration of slots 1..n-1 within their candidate ranges
            level = 1
            rows[1] = rlo[1] - 1
            while level >= 1:
                rows[level] += 1
                if rows[level] >= rhi[level]:
                    level -= 1
                    continue
                ok = True
                for a in range(level):
                    r = rel[a, level]
                    if r == REL_DIFF:
                        if rows[a] == rows[level]:
                            ok = False
                            break
                    elif r == REL_LESS:
                        if rows[a] >= rows[level]:
                            ok = False
                            break
                if not ok:
                    continue
                if level < n - 1:
                    level += 1
                    rows[level] = rlo[level] - 1
                    continue
                flat = 0
                inside = True
                for j in range(nd):
                    v = np.int64(0)
                    for k in range(n):
                        if W[j, k] != 0:
                            v += W[j, k] * np.int64(phs[k][st[k] + rows[k], col[j]])
                    num = 2 * v - lo2[j]
                    if num < 0:
                        inside = False
                        break
                    b = num // (2 * bs[j])
                    if b >= hshape[j]:
                        inside = False
                        break
                    flat = flat * hshape[j] + b
                if inside:
                    hist[flat] += 1
                    total += 1
    return total


def corr_frames(photons, idxs, W, col, lo2, binsize, shape, rel=None, sortcol=-1, wlo2=None, whi2=None,
                hist=None, nmin=1):
    """Histogram of linear combinations of photon n-tuples that occur in the same frame.

    The generic engine behind :func:`photonpacket.correlate`.  Slot 0 runs over all its
    photons; with ``sortcol >= 0`` (photons sorted along that column within every frame)
    slot ``k`` only visits photons with ``wlo2[k] <= 2 (x_k - x_0) < whi2[k]`` on that
    column, found by monotone two-pointer sweeps - so a continuous stream (one huge frame)
    costs O(N + tuples in the window) instead of O(N^n).

    Output coordinate ``j`` is ``v_j = sum_k W[j,k] x_k[col[j]]``, binned as
    ``(2 v_j - lo2[j]) // (2 binsize[j])`` into ``shape[j]`` bins (doubled integers make
    half-integer bin edges exact).  Returns ``(hist, total)``.
    """
    phs, ix = _prep(photons, idxs)
    n = len(phs)
    rel = np.zeros((n, n), np.int64) if rel is None else np.asarray(rel, np.int64)
    W = np.ascontiguousarray(W, np.int64)
    shape = tuple(int(s) for s in shape)
    if hist is None:
        hist = np.zeros(shape, np.int64)
    wlo2 = np.zeros(n, np.int64) if wlo2 is None else np.asarray(wlo2, np.int64)
    whi2 = np.zeros(n, np.int64) if whi2 is None else np.asarray(whi2, np.int64)
    total = _corr_frames(phs, ix, rel, W, np.asarray(col, np.int64), np.asarray(lo2, np.int64),
                         np.asarray(binsize, np.int64), np.array(shape, np.int64), int(sortcol),
                         wlo2, whi2, hist.reshape(-1), max(int(nmin), 1))
    return hist, total


# --------------------------------------------------------------------------
# binary file scanning / gathering (replacement for index_raw_file etc.)
# --------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def scan_blocks(buf, maxblocks):
    """Scan a LabVIEW v2.1 body: repeated ``>i4 nph, >i4 nc`` + ``nph*nc`` ``>u2``.

    ``buf`` is the file as ``uint8``.  Returns ``(nph, offsets, nc, nblocks)``
    where ``offsets`` are byte positions of the payload of each block.
    Truncated trailing blocks are dropped.
    """
    n = buf.shape[0]
    cap = 1024
    nph = np.empty(cap, np.int64)
    off = np.empty(cap, np.int64)
    pos = 0
    nb = 0
    nc0 = -1
    while pos + 8 <= n and (maxblocks <= 0 or nb < maxblocks):
        a = (np.int64(buf[pos]) << 24) | (np.int64(buf[pos + 1]) << 16) | \
            (np.int64(buf[pos + 2]) << 8) | np.int64(buf[pos + 3])
        c = (np.int64(buf[pos + 4]) << 24) | (np.int64(buf[pos + 5]) << 16) | \
            (np.int64(buf[pos + 6]) << 8) | np.int64(buf[pos + 7])
        if nc0 < 0:
            nc0 = c
        if a < 0 or c != nc0 or pos + 8 + 2 * a * c > n:
            break
        if nb == cap:
            cap *= 2
            nph2 = np.empty(cap, np.int64)
            off2 = np.empty(cap, np.int64)
            nph2[:nb] = nph[:nb]
            off2[:nb] = off[:nb]
            nph = nph2
            off = off2
        nph[nb] = a
        off[nb] = pos + 8
        nb += 1
        pos += 8 + 2 * a * c
    return nph[:nb], off[:nb], nc0, nb


@njit(cache=True, nogil=True)
def gather_blocks(buf, nph, offsets, nc, out):
    """Copy big-endian ``u2`` payloads of the blocks into ``out`` (N, nc)."""
    r = 0
    for b in range(nph.shape[0]):
        p = offsets[b]
        for i in range(nph[b]):
            for j in range(nc):
                out[r, j] = (np.uint16(buf[p]) << 8) | np.uint16(buf[p + 1])
                p += 2
            r += 1


@njit(cache=True, nogil=True)
def scan_index_words(words):
    """Index a raw ``>u2`` stream of ``x0, nph, y0, nc`` headers (legacy ``index_raw_file``).

    Each header word ``nph`` is the number of ``u2`` words to advance to the
    next header (this is the behaviour of the former Cython routine).
    Returns ``(idxs, nc_first)``; ``idxs`` are word offsets.
    """
    n = words.shape[0]
    idxs = [np.int64(0)]
    i = 0
    nc0 = 0
    while i + 4 <= n:
        if i == 0:
            nc0 = np.int64(words[3])
        step = np.int64(words[i + 1])
        if step <= 0:
            break
        i += step
        idxs.append(np.int64(i))
    return np.array(idxs), nc0


@njit(cache=True)
def unwrap_counter(x, modulus):
    """Unwrap a free-running counter that wraps at ``modulus``.

    Consecutive differences are taken modulo ``modulus``, so the result is
    monotonic provided the counter never advances by a full period between
    two samples.  Starts at ``x[0]``.
    """
    out = np.empty(x.shape[0], np.int64)
    if x.shape[0] == 0:
        return out
    acc = np.int64(x[0])
    out[0] = acc
    for i in range(1, x.shape[0]):
        d = (np.int64(x[i]) - np.int64(x[i - 1])) % modulus
        acc += d
        out[i] = acc
    return out
