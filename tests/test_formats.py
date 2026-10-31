import numpy as np
import pytest
import photonpacket as pp
from photonpacket.io import ttg


# ------------------------------------------------------------------ TTG ----
def make_ttg(njump, edge, tim, extended=False):
    rec = np.zeros(len(njump), ttg.TTG2_DTYPE if extended else ttg.TTG_DTYPE)
    rec['njump'], rec['edge'], rec['tim'] = njump, edge, tim
    return rec


def test_ttg_unwrap_and_channels(tmp_path):
    # frame counter wraps 16 bit between records 2 and 3
    nj = np.array([65534, 65535, 65535, 1, 1, 3], np.uint16)
    edge = np.array([1, 2, 1, 1, 3, 2], np.uint8)
    tim = np.array([10, 20, 30, 40, 50, 60], np.uint16)
    p = tmp_path / 'x.ttg'
    make_ttg(nj, edge, tim).tofile(p)
    out = pp.io.read(str(p))
    assert sorted(out) == [1, 2]
    w, r = out[1], out[2]
    assert w.photons[:, 0].tolist() == [10, 30, 40, 50]
    # unwrapped frame numbers: 0, 1, 1, 3, 3, 5  (65535 -> 1 advances by 2)
    assert w.Nframes == r.Nframes == 6
    assert w.N.tolist() == [1, 1, 0, 2, 0, 0]
    assert r.N.tolist() == [0, 1, 0, 1, 0, 1]


def test_ttg_extended_size_detection(tmp_path):
    p7, p9 = tmp_path / 'a.ttg', tmp_path / 'b.ttg'
    make_ttg([1, 2], [1, 1], [5, 6]).tofile(p7)
    make_ttg([70000, 70001], [1, 1], [5, 6], True).tofile(p9)
    assert pp.io.read(str(p7))[1].photons[:, 0].tolist() == [5, 6]
    assert pp.io.read(str(p9))[1].Nframes == 2
    (tmp_path / 'c.ttg').write_bytes(b'\0' * 63)    # divisible by both 7 and 9, no content
    with pytest.raises(ValueError):
        pp.io.read_ttg(str(tmp_path / 'c.ttg'))
    # 63*k bytes with real content: decided by parsing (real files hit this, e.g. 31689 bytes)
    rng = np.random.default_rng(0)
    for ext, n in ((False, 9 * 50), (True, 7 * 50)):
        nj = np.cumsum(rng.integers(0, 3, n)) % (1 << (32 if ext else 16))
        p = tmp_path / ('amb%d.ttg' % ext)
        make_ttg(nj, rng.choice([1, 2], n), rng.integers(0, 2000, n), ext).tofile(p)
        assert p.stat().st_size % 63 == 0
        assert pp.io.read_ttg(str(p)).dtype == (pp.io.TTG2_DTYPE if ext else pp.io.TTG_DTYPE)


# --------------------------------------------------------- camera files ----
def write_v21(path, frames, nc=2):
    with open(path, 'wb') as f:
        for fr in frames:
            f.write(np.array([len(fr), nc], '>i4').tobytes())
            f.write(np.asarray(fr).astype('>u2').tobytes())


def test_file_read_v21_via_file_and_io(tmp_path):
    frames = [np.array([[10, 20], [30, 40]]), np.zeros((0, 2), int), np.array([[50, 60]])]
    p = tmp_path / 'run-fs10x10.pnn'
    write_v21(p, frames)
    fs = pp.io.read(str(p), div=10)
    assert fs.N.tolist() == [2, 0, 1]
    assert fs.photons.tolist() == [[1, 2], [3, 4], [5, 6]]
    assert pp.io.read(str(p), div=10, Nframes=1).Nframes == 1   # exactly one frame


def test_store_load_roundtrip(tmp_path):
    tt = pp.timetags.from_stamps(np.array([5, 17, 18, 40], np.uint64), period=10, tick=1e-9, channel=3)
    p = tmp_path / 'tt.npz'
    tt.store(p)
    back = pp.loadfs(str(p))
    assert isinstance(back, pp.timetags)
    assert back.photons.tolist() == tt.photons.tolist() and back.N.tolist() == tt.N.tolist()
    assert (back.tick, back.period, back.channel) == (1e-9, 10, 3)


def test_split_format_via_json(tmp_path):
    import json
    d = str(tmp_path)
    n = np.array([2, 0, 1])
    ph = np.array([[10, 20], [30, 40], [50, 60]], '>u2')
    open(d + '/p.pos', 'wb').write(ph.tobytes())
    open(d + '/p.idx', 'wb').write(np.stack([n, np.cumsum(n)], 1).astype('>i4').tobytes())
    j = {"version": "3.05", "ctrl_params": [],
         "save_params": {"element sekwencji": "a", "krok sekwencji": 1, "poczatek_nazwy": "x",
                         "ROI": [8, 0, 8, 0], "nf": 3},
         "file_names": {"positions": d + "/p.pos", "indexes": d + "/p.idx", "json": d + "/r.json", "sequence": ""},
         "seconds since 1Jan1904": "0", "end": "", "Nph": 3, "nframes": 3}
    json.dump(j, open(d + '/r.json', 'w'))
    open(d + '/r.pnn', 'wb').close()
    fs = pp.io.read(d + '/r.pnn', fmt='pnn', div=10)
    assert fs.N.tolist() == [2, 0, 1] and fs.photons.tolist() == [[1, 2], [3, 4], [5, 6]]


# ------------------------------------------------- transition records ----
def test_transitions_edges_and_h5(tmp_path):
    h5py = pytest.importorskip('h5py')
    stamps = np.array([10, 20, 25, 30, 40], np.int64)
    prev = np.array([0b00, 0b11, 0b01, 0b11, 0b00], np.uint8)
    nxt = np.array([0b11, 0b01, 0b11, 0b10, 0b00], np.uint8)
    # transitions: t10 both rise; t20 ch1 falls; t25 ch1 rises; t30 ch0 falls; t40 nothing
    p = tmp_path / 'tr.h5'
    with h5py.File(p, 'w') as f:
        f['prev_states'], f['next_states'], f['stamps'] = prev, nxt, stamps
    r = pp.io.read(str(p), channels=2, f_clock=100.0)
    assert r[0].absolute().tolist() == [0] and r[1].absolute().tolist() == [0, 15]
    assert r[1].tick == pytest.approx(0.01) and r[0].t0 == 10
    f = pp.io.read(str(p), channels=2, edge='fall', f_clock=100.0)
    assert f[0].absolute().tolist() == [20] and f[1].absolute().tolist() == [10]
    with pytest.raises(ValueError):
        pp.io.transitions_to_timetags(prev.astype(np.int8), nxt.astype(np.int8), stamps)


def test_zarr_stamps(tmp_path):
    zarr = pytest.importorskip('zarr')
    p = str(tmp_path / 'raw.zarr')
    g = zarr.open_group(p, mode='w')
    g['arr_0'] = np.array([5, 9, 30], np.uint64)
    g['arr_1'] = np.array([6, 7], np.uint64)
    a, b = pp.io.read(p)
    assert a.absolute().tolist() == [5, 9, 30] and b.channel == 1 and a.tick == 1e-12


def test_windows_gating():
    ts = np.array([1, 4, 12, 13, 35, 36, 50], np.int64)
    tt = pp.timetags.from_windows(ts, starts=[0, 10, 35], stops=[5, 14, 40])
    assert tt.N.tolist() == [2, 2, 2] and tt.photons[:, 0].tolist() == [1, 4, 2, 3, 0, 1]
    assert tt.shape == (5,)
    with pytest.raises(ValueError):
        pp.timetags.from_windows(ts, [5, 0], [9, 5])


# ------------------------------------------------------ old .dat flavours ----
def test_dat_flavours_are_told_apart(tmp_path):
    frames = [np.array([[10, 20], [30, 40]]), np.array([[50, 60]])]
    cam = tmp_path / 'rampa-sr0.dat'
    write_v21(cam, frames)
    arr = tmp_path / 'img-sr1.dat'
    img = np.arange(12, dtype=float).reshape(3, 4)
    arr.write_bytes(np.array([3, 4], '>i4').tobytes() + img.astype('>f8').tobytes())
    bits = tmp_path / 'pom-sr2.dat'
    np.array([0, 0b0110_0000, 0, 0b0100_0000, 0b0000_0001], 'u1').tofile(bits)
    assert pp.io.detect_format(str(cam)) == 'pnn'
    assert pp.io.detect_format(str(arr)) == 'array'
    with pytest.raises(ValueError):                      # a bit stream is not guessed
        pp.io.detect_format(str(bits))
    assert pp.io.read(str(cam), div=10).N.tolist() == [2, 1]
    assert (pp.io.read(str(arr)) == img).all()


def test_dat_camera_with_xml_sidecar_metadata(tmp_path):
    cam = tmp_path / 'rampa-sr0.dat'
    write_v21(cam, [np.array([[10, 20]])] * 3)
    cl = lambda k, t, v: ('<Cluster><String><Val>%s</Val></String><LvVariant><Name/><%s><Val>%s</Val></%s></LvVariant></Cluster>' % (k, t, v, t))
    (tmp_path / 'rampa-sr0.xml').write_text('<Root>' + cl('Nf', 'I32', 2) + '</Root>')
    fs = pp.io.read(str(cam), div=10)
    assert fs.metadata.source == 'xml' and fs.Nframes == 2      # frame count taken from the xml


def test_bits_stream(tmp_path):
    p = tmp_path / 'pom.dat'
    np.array([0, 0b0110_0000, 0, 0b0100_0000, 0b0000_0001], 'u1').tofile(p)
    r = pp.io.read(str(p), fmt='bits', tick=10e-9)
    assert sorted(r) == [0, 5, 6]
    assert r[5].absolute().tolist() == [1] and r[6].absolute().tolist() == [1, 3] and r[0].absolute().tolist() == [4]
    assert r[6].tick == 10e-9
    m = pp.io.read(str(p), fmt='bits', msb_first=True)          # '01100000' = channels 1 and 2
    assert sorted(m) == [1, 2, 7] and m[1].absolute().tolist() == [1, 3] and m[2].absolute().tolist() == [1]
    # coincidence of two channels in the same clock cycle = identical tick
    assert pp.io.read_bits(str(p), bits=[5, 6])[5].N.sum() == 1


def test_h5_swap_states(tmp_path):
    h5py = pytest.importorskip('h5py')
    p = tmp_path / 'sw.h5'
    with h5py.File(p, 'w') as f:
        f['prev_states'], f['next_states'] = np.array([1, 0], np.uint8), np.array([0, 1], np.uint8)
        f['stamps'] = np.array([4, 9], np.int64)
    assert pp.io.read(str(p), channels=1, f_clock=1.0)[0].absolute().tolist() == [5]           # rise at the 2nd stamp
    assert pp.io.read(str(p), channels=1, swap_states=True, f_clock=1.0)[0].absolute().tolist() == [0]


def _device(stamps_by_channel, channels=4):
    """transition records (rise + fall 10 ticks later) for given rising-edge stamps per channel"""
    ev = []
    for ch, ts in stamps_by_channel.items():
        ev += [(int(t), ch, 1) for t in ts] + [(int(t) + 10, ch, 0) for t in ts]
    ev.sort()
    state, prevs, nows, stamps = 0, [], [], []
    for t, ch, up in ev:
        prevs.append(state)
        state = (state | (1 << ch)) if up else (state & ~(1 << ch))
        nows.append(state)
        stamps.append(t)
    return np.array(prevs, np.uint8), np.array(nows, np.uint8), np.array(stamps, np.int64)


def test_pps_clock_detection_and_sync(tmp_path):
    h5py = pytest.importorskip('h5py')
    rng = np.random.default_rng(3)
    f = 10**9
    t_true = np.sort(rng.uniform(0.2, 59.5, 2000))               # true event times (s)
    epoch = 1651628530                                          # UTC seconds
    devs = []
    for name, ppm, off in (('ph', 3.2, 0.0123), ('ev', -0.95, 0.0071)):
        # integer arithmetic: device ticks ~1.6e18 are beyond float64 ns resolution
        clock = lambda t: epoch * f + np.round(off * f + t * f * (1 + ppm * 1e-6)).astype(np.int64)
        pps = clock(np.arange(0, 60.0))
        prev, nxt, st = _device({0: clock(t_true), 3: pps})
        p = tmp_path / (name + '.h5')
        with h5py.File(p, 'w') as h:
            h['prev_states'], h['next_states'], h['stamps'] = prev, nxt, st.astype(np.uint64)
        devs.append(pp.io.read(str(p)))
    assert devs[0][0].tick == pytest.approx(1e-9)               # 1 GHz detected from the PPS
    ph, ev = pp.io.sync_pps(*devs, pps=3)
    assert ph[0].t0 == ev[0].t0 == epoch * f
    # after sync both devices agree on the event times to within a few ns, despite 4 ppm drift
    d = ph[0].absolute() - ev[0].absolute()
    assert np.abs(d).max() <= 3
    assert np.abs(ph[0].absolute() * 1e-9 - t_true).max() < 5e-9


def test_gating_helpers():
    starts, stops = pp.timecorr.on_periods([10, 50, 55, 90], [20, 60, 100])
    assert starts.tolist() == [10, 50, 90] and stops.tolist() == [20, 60, 100]
    t = np.array([5, 10, 19, 20, 52, 70, 95])
    assert pp.timecorr.inside(t, starts, stops).tolist() == [False, True, True, False, True, False, True]
    # overlapping windows: a tag belongs to every window containing it
    tt = pp.timetags.from_windows(np.array([1, 4, 6]), starts=[0, 3], stops=[5, 8])
    assert tt.N.tolist() == [2, 2] and tt.photons[:, 0].tolist() == [1, 4, 1, 3]
