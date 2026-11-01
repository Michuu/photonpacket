import numpy as np
import pytest
import photonpacket as pp
from conftest import make_series


def fs_from(rng, **kw):
    ph, idx = make_series(rng, **kw)
    return pp.frameseries(ph, idx, (7, 9), cut=False)


def test_legacy_accum_api_matches_new(rng):
    a, b = fs_from(rng), fs_from(rng)
    h = pp.accum.accumcoinc(a, b)
    assert h.shape == (7, 7, 9, 9)
    assert h.sum() == (a.N * b.N).sum()
    assert (h == pp.bincoincn(a, b)).all()
    sd = pp.accum.coinchist(a, b, (1, -1))
    assert sd.sum() == h.sum()
    assert (sd == pp.sumdiff_hist(a, b, signs=[(1, 1), (1, -1)])).all()
    auto = pp.accum.autocoinchist(a, (1, 1))
    assert auto.sum() == (a.N * (a.N - 1)).sum()
    c2 = pp.accum.accumcoinc2d(a, b)
    assert c2.sum() == h.sum()


def test_legacy_frameutils_names(rng):
    import importlib
    C = importlib.import_module('photonpacket.frameutils.coinc')
    # flat names, as exported by the old Cython package (used all over the lab scripts)
    for name in ('autocoinc', 'concat_coinc', 'concat_coinc3', 'concat_coinc4', 'coinc', 'coinc3',
                 'coinc4', 'coinc4_2', 'arraysplit', 'accum_bincoinc'):
        assert callable(getattr(pp.frameutils, name)), name
    fs = fs_from(rng)
    assert len(pp.frameutils.concat_autocoinc(fs.photons, fs.idxs)) == (fs.N * (fs.N - 1)).sum()
    a = rng.integers(0, 5, (3, 2)).astype(np.uint16)
    b = rng.integers(0, 5, (4, 2)).astype(np.uint16)
    c = C.coinc(a, b)
    assert c.shape == (12, 4) and (c[:3, 0] == a[:, 0]).all() and (c[:3, 1] == b[0, 0]).all()
    assert C.coinc4_2(a, b).shape == (18, 8)
    assert C.autocoinc(a).shape == (6, 4)


def test_getitem_and_cut(rng):
    fs = fs_from(rng)
    assert fs[3].photons.shape[0] == fs.N[3] and fs[-1].Nframes == 1
    sub = fs[[0, 2, 5]]
    assert sub.N.tolist() == fs.N[[0, 2, 5]].tolist()
    with pytest.raises(IndexError):
        fs[10 ** 6]
    c = fs.copy(); c.cuttoshape((3, 4))
    assert (c.photons[:, 0] < 3).all() and (c.photons[:, 1] < 4).all() and c.Nframes == fs.Nframes
    assert c.N.sum() == c.idxs[-1]


def test_rescale_and_store(rng, tmp_path):
    fs = fs_from(rng)
    fs.rescale(2.0)
    assert fs.shape == (14, 18)
    p = tmp_path / 'a.npz'
    fs.store(p)
    back = pp.loadfs(str(p))
    assert type(back) is pp.frameseries and (back.photons == fs.photons).all() and tuple(back.shape) == (14, 18)


def test_regions():
    fr = np.array([[5, 5], [5, 8], [1, 1], [9, 9]], np.uint16)
    e = pp.region.ellipse(4, 2, (5, 5), 0.0)
    assert e.getmask(fr).tolist() == [True, False, False, False]
    e90 = pp.region.ellipse(4, 2, (5, 5), np.pi / 2)         # long axis along the 2nd coordinate
    assert e90.getmask(np.array([[5, 8], [8, 5]], np.uint16)).tolist() == [True, False]
    assert e.isinregion((5, 5)) and not e.isinregion((5, 8))
    h = pp.region.halfcircle(4, 0.0, (5, 5))
    assert h.getmask(fr).tolist() == [True, True, False, False]
    assert pp.rect((0, 0), (6, 6)).isinregion((3, 3)) and not pp.rect((0, 0), (6, 6)).isinregion((7, 3))
    # a timetags series can be gated with the 1-d `line` region
    tt = pp.timetags.from_stamps(np.array([1, 5, 12, 18], np.uint64), period=10)
    g = pp.region.line(0, 4).getframeseries(tt)
    assert g.N.tolist() == [1, 1]   # tags at 1 and 2 (rel. to frame start) survive
    assert isinstance(g, pp.timetags) and g.period == 10
    # reshape shifts to the region corner without unsigned wrap-around
    fs = pp.frameseries(np.array([[5, 5], [50, 50], [6, 7]], np.uint16), np.array([0, 2, 3]), (60, 60))
    sub = pp.rect((4, 4), (10, 10)).getframeseries(fs, reshape=True)
    assert sub.photons.tolist() == [[1, 1], [2, 3]] and sub.N.tolist() == [1, 1] and sub.photons.dtype == np.uint16


def test_region_logic_and_param_region():
    a, b = pp.rect((0, 0), (6, 6)), pp.rect((3, 3), (9, 9))
    assert (a & b).isinregion((4, 4)) and not (a & b).isinregion((1, 1))
    assert (a | b).isinregion((1, 1)) and (a ^ b).isinregion((1, 1)) and not (a ^ b).isinregion((4, 4))
    assert (~a).isinregion((8, 8))
    pr = pp.region.paramregion(lambda v: v > 1, param='step')
    fr = np.array([[0, 0, 1], [0, 0, 5]])
    assert pr.getmask(fr).tolist() == [False, True]
    with pytest.raises(ValueError):
        pp.region.paramregion(lambda v: v, param='nope')


def test_subbinomial_and_hist2d(rng):
    # binomial photon numbers over N channels: Q_B = 0
    N = 20
    counts = rng.binomial(N, 0.3, 200000)
    assert pp.stat1d.subbinomial(counts, N) == pytest.approx(0, abs=0.02)
    assert pp.stat1d.qmandel(counts) == pytest.approx(-0.3, abs=0.02)
    n1, n2 = rng.poisson(2.0, 100000), rng.poisson(2.0, 100000)
    h = pp.hist2d.fromcount(n1, n2)
    assert h.mean(0) == pytest.approx(n1.mean()) and h.var(1) == pytest.approx(n2.var())
    assert h.g2() == pytest.approx(pp.stat2d.g2(n1, n2)) and h.corr() == pytest.approx(pp.stat2d.corr(n1, n2))
    assert h.mariginal(0).mean() == pytest.approx(n1.mean())
    assert pp.hist1d.fromcounts(n1).qmandel() == pytest.approx(pp.stat1d.qmandel(n1))


def test_accumautocoinc(rng):
    fs = fs_from(rng)
    h = fs.accumautocoinc()
    assert h.shape == (7, 7, 9, 9) and h.sum() == (fs.N * (fs.N - 1)).sum()


def test_circle_ring_exact_on_uint16_and_do_not_mutate():
    # 256 px away: (256**2) % 65536 == 0 - the old in-place uint16 arithmetic counted it as inside
    ph = np.array([[300, 300], [300 + 256, 300], [300, 300 - 256], [302, 301]], np.uint16)
    orig = ph.copy()
    assert pp.circle(5, (300, 300)).getmask(ph).tolist() == [True, False, False, True]
    assert pp.ring(1, 5, (300, 300)).getmask(ph).tolist() == [False, False, False, True]
    assert (ph == orig).all()
    fs = pp.frameseries(ph, np.array([0, 4]), (1000, 1000), cut=False)
    assert pp.circle(5, (300, 300)).getframeseries(fs).N.tolist() == [2]
    assert (fs.photons == orig).all()


def test_uncertainties_match_bootstrap():
    rng = np.random.default_rng(0)
    m = rng.exponential(0.05, 20000)
    n1, n2 = rng.poisson(m), rng.poisson(m)
    for f in (lambda a, b, **k: pp.stat1d.g2(a, **k), pp.stat2d.g2, pp.stat2d.R2,
              lambda a, b, **k: pp.stat1d.var(a, **k), lambda a, b, **k: pp.stat1d.thmodes(a, **k)):
        u = f(n1, n2, uncert=True)
        assert u.n == pytest.approx(f(n1, n2))
        idx = [rng.integers(0, len(n1), len(n1)) for _ in range(150)]
        boot = np.std([f(n1[i], n2[i]) for i in idx])
        assert 0.6 < u.s / boot < 1.6          # was several times too large before


def test_g2_region_map_equals_direct_g2():
    rng = np.random.default_rng(5)
    nf, shape = 20000, (40, 60)
    n = rng.poisson(0.8, nf)
    idx = np.r_[0, np.cumsum(n)]
    ph = np.stack([rng.integers(0, s, idx[-1]) for s in shape], 1)
    # correlated pairs: a photon at (10,10) comes with a partner at (30,45) in 5% of the frames
    pair = rng.random(nf) < 0.05
    extra = np.repeat(np.array([[10, 10], [30, 45]]), pair.sum(), 0).reshape(2, -1, 2).transpose(1, 0, 2).reshape(-1, 2)
    frames = np.repeat(np.arange(nf), n)
    allf = np.r_[frames, np.repeat(np.flatnonzero(pair), 2)]
    allp = np.r_[ph, extra]
    o = np.argsort(allf, kind='stable')
    fs = pp.frameseries(allp[o].astype(np.uint16), np.r_[0, np.cumsum(np.bincount(allf, minlength=nf))], shape)
    ref = pp.circle(3, (10, 10))
    g2, mean = pp.g2_region_map(fs, ref, radius=3)
    direct = pp.stat2d.g2(ref.getframeseries(fs), pp.circle(3, (30, 45)).getframeseries(fs))
    assert g2[30, 45] == pytest.approx(direct, rel=1e-9)
    assert g2[30, 45] > 3 * np.nanmedian(g2)          # the partner mode stands out


def test_shift_rotates_frames_with_their_photons():
    fs = pp.frameseries(np.array([[1, 1], [2, 2], [3, 3]], np.uint16), np.array([0, 1, 1, 3]), (5, 5), cut=False)
    fs.shift(1)
    assert fs.N.tolist() == [0, 2, 1] and fs[1].photons[:, 0].tolist() == [2, 3] and fs[2].photons[:, 0].tolist() == [1]
    fs.shift(-1)
    assert fs.N.tolist() == [1, 0, 2] and fs.photons[:, 0].tolist() == [1, 2, 3]
