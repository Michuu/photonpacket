import itertools
import numpy as np
import pytest
import photonpacket as pp


def tags_in_frames(rng, nframes=4000, rate=3.0, T=200):
    n = rng.poisson(rate, nframes)
    t = np.concatenate([np.sort(rng.integers(0, T, k)) for k in n])
    return pp.timetags(t, np.r_[0, np.cumsum(n)], shape=T)


def camera(rng, nframes=3000, rate=2.0, shape=(12, 15)):
    n = rng.poisson(rate, nframes)
    idx = np.r_[0, np.cumsum(n)]
    ph = np.stack([rng.integers(0, s, idx[-1]) for s in shape], 1).astype(np.uint16)
    return pp.frameseries(ph, idx, shape)


def test_pruned_sweep_equals_unpruned_in_frames(rng):
    a, b = tags_in_frames(rng), tags_in_frames(rng)
    r1 = pp.correlate(a, b, window=30, binsize=3)
    r2 = pp.correlate(a, b, window=30, binsize=3, sort=False)
    assert (r1.counts == r2.counts).all() and r1.counts.sum() > 0
    ra1, ra2 = pp.correlate(a, window=30, binsize=3), pp.correlate(a, window=30, binsize=3, sort=False)
    assert (ra1.counts == ra2.counts).all() and (ra1.counts == ra1.counts[::-1]).all()


def test_camera_g2_displacement_counts_and_accidentals(rng):
    a, b = camera(rng), camera(rng)
    r = pp.correlate(a, b, window=(4, 5))
    assert r.counts.shape == (9, 11) and r.lags[0].tolist() == list(range(-4, 5))
    ref = np.zeros((9, 11))
    for f in range(a.Nframes):
        for p in a[f].photons.astype(int):
            for q in b[f].photons.astype(int):
                d = q - p
                if abs(d[0]) <= 4 and abs(d[1]) <= 5:
                    ref[d[0] + 4, d[1] + 5] += 1
    assert (r.counts == ref).all()
    ha, hb = a.accumframes().astype(float), b.accumframes().astype(float)
    acc = np.zeros((9, 11))
    for dx, dy in itertools.product(range(-4, 5), range(-5, 6)):
        sa = ha[max(0, -dx):ha.shape[0] - max(0, dx), max(0, -dy):ha.shape[1] - max(0, dy)]
        sb = hb[max(0, dx):, max(0, dy):][:sa.shape[0], :sa.shape[1]]
        acc[dx + 4, dy + 5] = (sa * sb).sum() / a.Nframes
    assert np.allclose(r.accidentals, acc)
    assert np.nanmean(r.g2) == pytest.approx(1, abs=0.05)          # independent photons


def test_sign_combination_matches_sumdiff_hist(rng):
    a, b = camera(rng), camera(rng)
    legacy = pp.sumdiff_hist(a, b, signs=[(1, 1), (1, -1)])    # x_a + x_b, y_a - y_b
    r = pp.correlate(a, b, combine=(1, -1), normalize=None)
    # correlate centres both axes; the sum axis covers -(Lx-1)..2(Lx-1): compare overlapping values
    sx = r.lags[0].astype(int)
    sy = r.lags[1].astype(int)
    for i, x in enumerate(sx):
        for j, y in enumerate(sy):
            if 0 <= x < legacy.shape[0] and 0 <= y + 14 < legacy.shape[1]:
                assert r.counts[i, j] == legacy[x, y + 14]
    assert r.counts.sum() == legacy.sum()


def test_absolute_map_equals_g2map(rng):
    a, b = tags_in_frames(rng), tags_in_frames(rng)
    c, acc, g = pp.g2map(a, b, binsize=20)
    r = pp.correlate(a, b, combine='abs', binsize=20)
    assert (r.counts == c).all() and np.allclose(r.accidentals, acc)


def test_trace_normalisation_removes_slow_drifts(rng):
    # stationary-looking photons whose rate drifts slowly: 'flat' sees bunching, 'trace' does not
    T = 2_000_000
    rate = 0.02 * (1 + 0.8 * np.sin(np.linspace(0, 6 * np.pi, T // 1000)))
    n = rng.poisson(rate * 1000)
    t = np.sort(np.repeat(np.arange(len(n)) * 1000, n) + rng.integers(0, 1000, n.sum()))
    tt = pp.timetags.from_stamps(t.astype(np.int64))
    flat = pp.correlate(tt, window=200, binsize=20, normalize='flat')
    trace = pp.correlate(tt, window=200, binsize=20, normalize='trace', trace_bin=20000)
    assert np.nanmean(flat.g2) > 1.2
    assert np.nanmean(trace.g2) == pytest.approx(1, abs=0.05)


def test_stream_without_window_is_refused(rng):
    t = pp.timetags.from_stamps(np.sort(rng.integers(0, 10 ** 12, 100)).astype(np.int64))
    with pytest.raises(ValueError):
        pp.correlate(t)
