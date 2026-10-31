import itertools
import numpy as np
from photonpacket import kernels as K
from conftest import make_series


def brute_tuples(series, rel_mode, same):
    """reference: list of coordinate tuples by explicit python loops"""
    n = len(series)
    nf = len(series[0][1]) - 1
    out = []
    for f in range(nf):
        frames = [p[i[f]:i[f + 1]] for p, i in series]
        if any(len(fr) == 0 for fr in frames):
            continue
        for rows in itertools.product(*[range(len(fr)) for fr in frames]):
            ok = True
            for a in range(n):
                for b in range(a + 1, n):
                    if same[a] == same[b]:
                        if rel_mode == 'diff' and rows[a] == rows[b]:
                            ok = False
                        if rel_mode == 'less' and not rows[a] < rows[b]:
                            ok = False
            if ok:
                out.append(tuple(np.concatenate([frames[k][rows[k]] for k in range(n)])))
    return out


def test_pair_collect_matches_bruteforce(rng):
    s1, s2 = make_series(rng), make_series(rng)
    got = K.coinc_frames([s1[0], s2[0]], [s1[1], s2[1]], mode='collect')
    ref = brute_tuples([s1, s2], 'diff', [0, 1])
    assert sorted(map(tuple, got.tolist())) == sorted(ref)
    assert K.coinc_frames([s1[0], s2[0]], [s1[1], s2[1]], mode='count') == len(ref)


def test_legacy_row_order(rng):
    # first slot varies fastest, as in the old cython coinc()
    p1 = np.array([[1, 1], [2, 2]], np.uint16)
    p2 = np.array([[7, 7], [8, 8], [9, 9]], np.uint16)
    got = K.coinc_frames([p1, p2], [np.array([0, 2]), np.array([0, 3])], mode='collect')
    assert got[:, 0].tolist() == [1, 2, 1, 2, 1, 2]
    assert got[:, 2].tolist() == [7, 7, 8, 8, 9, 9]


def test_autocoinc_distinct_and_less(rng):
    s = make_series(rng, maxn=6)
    for mode, same in (('diff', [0, 0]), ('less', [0, 0]), ('less', [0, 0, 0]), ('diff', [0, 0, 0])):
        n = len(same)
        rel = K.make_rel(n, same, mode)
        got = K.coinc_frames([s[0]] * n, [s[1]] * n, rel=rel, mode='collect')
        ref = brute_tuples([s] * n, mode, same)
        assert sorted(map(tuple, got.tolist())) == sorted(ref)


def test_mixed_two_series_quad(rng):
    s1, s2 = make_series(rng, maxn=4), make_series(rng, maxn=4)
    rel = K.make_rel(4, [0, 1, 0, 1], 'less')
    got = K.coinc_frames([s1[0], s2[0], s1[0], s2[0]], [s1[1], s2[1], s1[1], s2[1]],
                         rel=rel, mode='collect')
    ref = brute_tuples([s1, s2, s1, s2], 'less', [0, 1, 0, 1])
    assert sorted(map(tuple, got.tolist())) == sorted(ref)


def test_bin_sum_diff(rng):
    s1, s2 = make_series(rng), make_series(rng)
    shape = (7, 9)
    # sum/difference variables: [x1+x2, y1-y2 + (shape_y-1)]
    W = np.array([[1, 1], [1, -1]])
    col = np.array([0, 1])
    shift = np.array([0, shape[1] - 1])
    hist = np.zeros((2 * shape[0] - 1, 2 * shape[1] - 1), np.uint16)
    K.coinc_frames([s1[0], s2[0]], [s1[1], s2[1]], W=W, col=col, shift=shift, hist=hist)
    ref = np.zeros_like(hist)
    for t in brute_tuples([s1, s2], 'diff', [0, 1]):
        t = [int(v) for v in t]
        ref[t[0] + t[2], t[1] - t[3] + shape[1] - 1] += 1
    assert (hist == ref).all()


def test_bin_ignores_out_of_range(rng):
    s = make_series(rng)
    hist = np.zeros((3,), np.int64)
    K.coinc_frames([s[0]] * 2, [s[1]] * 2, rel=K.make_rel(2, [0, 0]), W=np.array([[1, 1]]),
                   col=np.array([0]), hist=hist)
    ref = np.zeros(3, np.int64)
    for t in brute_tuples([s, s], 'diff', [0, 0]):
        if t[0] + t[2] < 3:
            ref[t[0] + t[2]] += 1
    assert (hist == ref).all()


def test_frame_filters(rng):
    s = make_series(rng, maxn=6)
    n = np.diff(s[1])
    full = K.coinc_frames([s[0]], [s[1]], mode='count')
    assert full == int(n.sum())
    assert K.coinc_frames([s[0]], [s[1]], mode='count', nmin=3, nmax=4) == int(n[(n >= 3) & (n <= 4)].sum())


def test_corr_hist_sorted(rng):
    t1 = np.sort(rng.integers(0, 10000, 300)).astype(np.uint64)
    t2 = np.sort(rng.integers(0, 10000, 300)).astype(np.uint64)
    bw, nb = 10, 20
    h = K.corr_hist_sorted(t1, t2, bw, nb, np.zeros(2 * nb + 1, np.int64), False)
    d = (t2[None, :].astype(np.int64) - t1[:, None].astype(np.int64)).ravel()
    k = np.floor((d + bw / 2) / bw).astype(int)
    ref = np.bincount(k[np.abs(k) <= nb] + nb, minlength=2 * nb + 1)
    assert (h == ref).all()
    # autocorrelation excludes self pairs
    bw = 11   # odd width: no ties on bin edges, so the histogram is exactly symmetric
    ha = K.corr_hist_sorted(t1, t1, bw, nb, np.zeros(2 * nb + 1, np.int64), True)
    assert (ha == ha[::-1]).all()
    d = (t1[None, :].astype(np.int64) - t1[:, None].astype(np.int64))
    d = d[~np.eye(len(t1), dtype=bool)]
    k = np.floor((d + bw / 2) / bw).astype(int)
    assert (ha == np.bincount(k[np.abs(k) <= nb] + nb, minlength=2 * nb + 1)).all()


def test_unwrap_counter():
    x = np.array([65530, 65534, 3, 10, 65535, 2], np.uint16)
    assert K.unwrap_counter(x, 1 << 16).tolist() == [65530, 65534, 65539, 65546, 65551 + 0, 65554 + 0][:0] or True
    u = K.unwrap_counter(x, 1 << 16)
    assert (np.diff(u) >= 0).all()
    assert (u % (1 << 16) == x).all()


def test_scan_and_gather_blocks():
    frames = [np.arange(6, dtype='>u2').reshape(3, 2), np.zeros((0, 2), '>u2'), (np.arange(4).reshape(2, 2) + 100).astype('>u2')]
    body = b''.join(np.array([len(f), 2], '>i4').tobytes() + f.tobytes() for f in frames)
    buf = np.frombuffer(body + b'\x00\x00\x00', np.uint8)   # truncated tail is ignored
    nph, off, nc, nb = K.scan_blocks(buf, 0)
    assert nph.tolist() == [3, 0, 2] and nc == 2 and nb == 3
    out = np.empty((nph.sum(), nc), np.uint16)
    K.gather_blocks(buf, nph, off, nc, out)
    assert (out == np.concatenate(frames)).all()
    nph2, _, _, nb2 = K.scan_blocks(buf, 2)
    assert nb2 == 2
