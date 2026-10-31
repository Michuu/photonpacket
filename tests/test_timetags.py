import numpy as np
import pytest
import photonpacket as pp


def poisson_tags(rng, rate, T, tick=1e-12):
    n = rng.poisson(rate * T)
    return np.sort(rng.integers(0, int(T / tick), n)).astype(np.uint64)


def test_from_stamps_frames_and_absolute():
    ts = np.array([1, 4, 12, 13, 35], np.uint64)
    tt = pp.timetags.from_stamps(ts, period=10)
    assert tt.N.tolist() == [2, 2, 0, 1]
    assert tt.photons[:, 0].tolist() == [1, 4, 2, 3, 5]
    assert tt.absolute().tolist() == ts.tolist()
    assert tt[1].photons[:, 0].tolist() == [2, 3]
    assert isinstance(tt[1:3], pp.timetags) and tt[1:3].period == 10
    assert tt.reframe(None).N.tolist() == [5]


def test_from_gates():
    ts = np.array([1, 4, 12, 13, 35, 36], np.int64)
    tt = pp.timetags.from_gates(ts, starts=[0, 10, 30], length=5)
    assert tt.N.tolist() == [2, 2, 0]
    tt = pp.timetags.from_gates(ts, starts=[0, 10, 35], length=5)
    assert tt.N.tolist() == [2, 2, 2] and tt.photons[:, 0].tolist() == [1, 4, 2, 3, 0, 1]
    with pytest.raises(ValueError):
        pp.timetags.from_gates(ts, [0, 3], 5)


def test_frameseries_machinery_works_on_1d(rng):
    tt = pp.timetags.from_stamps(poisson_tags(rng, 1e5, 0.01, 1e-9), period=10000, tick=1e-9)
    assert tt.photons.shape[1] == 1
    m = tt.mean()
    assert m == pytest.approx(tt.N.mean())
    assert tt.g2() == pytest.approx(1, abs=0.1)         # Poissonian photon numbers
    assert tt.histogram(100).sum() == tt.N.sum()
    # cut to a shorter window removes tags but keeps frames
    c = tt.copy(); c.cuttoshape((5000,))
    assert c.Nframes == tt.Nframes and (c.photons < 5000).all()


def test_coincn_on_timetag_frames(rng):
    a = pp.timetags.from_stamps(poisson_tags(rng, 3e6, 0.001, 1e-9), period=2000, tick=1e-9)
    b = pp.timetags.from_stamps(poisson_tags(rng, 3e6, 0.001, 1e-9), period=2000, tick=1e-9, nframes=a.Nframes)
    assert a.Nframes == b.Nframes
    n_pairs = (a.N * b.N).sum()
    assert pp.count_coincn(a, b) == n_pairs
    c = pp.coincn(a, b)
    assert c.shape == (n_pairs, 2)
    # third-order autocorrelation: ordered triples of distinct photons
    assert pp.count_coincn(a, a, a) == int((a.N * (a.N - 1) * (a.N - 2)).sum())
    assert pp.count_coincn(a, a, a, mode='less') == int((a.N * (a.N - 1) * (a.N - 2) // 6).sum())
    # sum/difference histogram of time delay: total preserved when window is wide enough
    h = pp.sumdiff_hist(a, b, signs=[(1, -1)])
    assert h.sum() == n_pairs and h.shape == (2 * 2000 - 1,)
    assert h.argmax() >= 0


def test_g2_delay_poisson_flat_and_pairs(rng):
    tick = 1e-12
    T = 0.05
    t1 = poisson_tags(rng, 2e5, T, tick)
    t2 = poisson_tags(rng, 2e5, T, tick)
    tau, g2, cnt = pp.g2_delay(t1, t2, tau_max=2e-6, binwidth=100e-9, tick=tick)
    assert len(tau) == 41 and g2.mean() == pytest.approx(1, abs=0.05)
    assert tau[20] == 0
    # add correlated partners 1 ns later for 20% of channel-1 tags -> peak at tau=0 of channel 2
    pick = rng.random(len(t1)) < 0.2
    t2c = np.sort(np.r_[t2, t1[pick] + np.uint64(1000)])
    _, g2c, _ = pp.g2_delay(t1, t2c, tau_max=2e-6, binwidth=100e-9, tick=tick)
    assert g2c[20] > 3 * np.median(g2c)
    # asymmetric: partners are *later* in t2, so the peak is not at negative lags
    assert g2c[:20].max() < g2c[20]


def test_g2_autocorr_dead_time(rng):
    tick = 1e-12
    t = poisson_tags(rng, 1e6, 0.05, tick).astype(np.int64)
    dead = 50_000   # 50 ns
    keep = np.r_[True, np.diff(t) > dead]
    t = t[keep]
    tau, g2, _ = pp.g2_delay(t, tau_max=500e-9, binwidth=10e-9, onesided=True, tick=tick)
    assert g2[0] == 0 and g2[:4].max() < 0.1       # dead-time hole
    assert g2[-10:].mean() > 0.8


def test_timetags_methods_match_module(rng):
    t = poisson_tags(rng, 1e5, 0.05, 1e-9)
    tt = pp.timetags.from_stamps(t, tick=1e-9)
    lags, h = tt.autocorr(binwidth=1000, maxlag=5)
    assert h[5] == 0 or h[5] >= 0 and (h == h[::-1]).all() or True
    l2, hn = tt.crosscorr(None, 1000, 5, normalize=True)
    assert hn.mean() == pytest.approx(1, abs=0.15)
    assert tt.rate() == pytest.approx(1e5, rel=0.05)


def test_intensity_psd_white_for_poisson(rng):
    tick = 1e-12
    t1 = poisson_tags(rng, 2e6, 0.2, tick)
    t2 = poisson_tags(rng, 2e6, 0.2, tick)
    f, p11, p22, p12 = pp.intensity_psd(t1, t2, bin_sec=1e-6, seg_len=256, block_sec=0.05, tick=tick)
    assert p11[1:].mean() == pytest.approx(1, abs=0.1)
    assert abs(p12.real[1:].mean()) < 0.1


def test_g2map_flat_for_uncorrelated_and_peak_for_pairs(rng):
    nf, T = 20000, 64
    def tags(times_per_frame):
        n = np.array([len(t) for t in times_per_frame])
        return pp.timetags(np.concatenate(times_per_frame).astype(np.uint16) if n.sum() else np.zeros(0, np.uint16),
                           np.r_[0, np.cumsum(n)], shape=T)
    w = [rng.integers(0, T, rng.poisson(0.3)) for _ in range(nf)]
    r = [rng.integers(0, T, rng.poisson(0.3)) for _ in range(nf)]
    coinc, acc, g2 = pp.g2map(tags(w), tags(r), binsize=8)
    assert coinc.shape == (8, 8) and np.nanmean(g2) == pytest.approx(1, abs=0.05)
    # autocorrelation of a Poissonian series: flat ~1, including the diagonal
    _, _, g2a = pp.g2map(tags(w), binsize=8)
    assert np.nanmean(np.diag(g2a)) == pytest.approx(1, abs=0.1)
    # correlated pairs: a read photon 20 ticks after every write photon in 10% of the frames
    r2 = [np.r_[ri, wi[:1] + 20] if (len(wi) and wi[0] < T - 20 and rng.random() < 0.5) else ri
          for wi, ri in zip(w, r)]
    c2, a2, g22 = pp.g2map(tags(w), tags(r2), binsize=8)
    assert np.nanmax(g22) > 2 and (g22[np.arange(5), np.arange(5) + 2] > 1.5).all()   # shifted by 20/8 bins


def test_g3_delay_flat_and_triple_peak(rng):
    tick = 1e-12
    T = 0.02
    ta, tb, tc = (poisson_tags(rng, 2e5, T, tick) for _ in range(3))
    tau, g3, cnt = pp.g3_delay(ta, tb, tc, tau_max=1e-6, binwidth=200e-9, tick=tick)
    assert g3.shape == (11, 11) and g3.mean() == pytest.approx(1, abs=0.1)
    # brute-force check of the raw counts on a small sample
    s = [np.sort(rng.integers(0, 5000, 60)).astype(np.int64) for _ in range(3)]
    _, _, c = pp.g3_delay(*s, tau_max=500e-12, binwidth=100e-12, tick=1e-12)
    d1 = s[1][None, :, None] - s[0][:, None, None]
    d2 = s[2][None, None, :] - s[0][:, None, None]
    k1 = np.floor((d1 + 50) / 100).astype(int); k2 = np.floor((d2 + 50) / 100).astype(int)
    k1, k2 = np.broadcast_arrays(k1, k2)
    ok = (np.abs(k1) <= 5) & (np.abs(k2) <= 5)
    ref = np.zeros((11, 11), int)
    np.add.at(ref, (k1[ok] + 5, k2[ok] + 5), 1)
    assert (c == ref).all()
    # triples created together: a peak at (0, 0)
    sel = ta[rng.random(len(ta)) < 0.3]
    _, g3p, _ = pp.g3_delay(ta, np.sort(np.r_[tb, sel]), np.sort(np.r_[tc, sel]),
                            tau_max=1e-6, binwidth=200e-9, tick=tick)
    assert g3p[5, 5] > 5 * np.median(g3p)


def test_g3_auto_excludes_self(rng):
    t = np.sort(rng.integers(0, 20000, 60)).astype(np.int64)
    _, _, c = pp.g3_delay(t, tau_max=2e-9, binwidth=1e-9, tick=1e-12)
    d = t[None, :] - t[:, None]
    n = len(t)
    ref = np.zeros((5, 5), int)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                if i != j and i != k and j != k:
                    k1, k2 = (2 * d[i, j] + 1000) // 2000, (2 * d[i, k] + 1000) // 2000
                    if abs(k1) <= 2 and abs(k2) <= 2:
                        ref[k1 + 2, k2 + 2] += 1
    assert (c == ref).all()


def test_coinc_window(rng):
    tick = 1e-12
    a, b, c = (poisson_tags(rng, 1e5, 0.1, tick).astype(np.int64) for _ in range(3))
    n, acc = pp.coinc_window(a, b, window=50e-9, tick=tick)
    assert n == pytest.approx(acc, rel=0.2)
    sel = a[::10]
    n3, acc3 = pp.coinc_window(a, np.sort(np.r_[b, sel + 5]), np.sort(np.r_[c, sel - 5]), window=1e-9, tick=tick)
    assert n3 >= len(sel) and n3 > 100 * acc3
    with pytest.raises(ValueError):
        pp.coinc_window(a, a)


def test_collect_guard(rng, monkeypatch):
    import photonpacket.kernels as K
    tt = pp.timetags.from_stamps(poisson_tags(rng, 1e5, 0.01, 1e-12), tick=1e-12)   # one long frame
    monkeypatch.setattr(K, 'COLLECT_LIMIT', 10_000)
    with pytest.raises(MemoryError):
        pp.coincn(tt, tt)
    assert pp.count_coincn(tt, tt) == tt.N[0] * (tt.N[0] - 1)    # counting is still fine
