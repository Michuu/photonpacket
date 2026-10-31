import pytest
import json
import numpy as np
import photonpacket as pp
from photonpacket.io import metadata as M


def test_filename_parsing():
    shape, a = M.parse_filename('/x/run3-fs512x256-Nf10k-T5m-gain2.5.pnn')
    assert shape == (512, 256)
    assert a['Nf'] == 10000 and abs(a['T'] - 5e-3) < 1e-12 and a['gain'] == 2.5
    assert M.parse_filename('plain.pnn') == (None, {})


def test_oldest_generation_filename_only(tmp_path):
    p = tmp_path / 'r-fs8x6-Nf2.pnn'
    p.write_bytes(b'')
    md = pp.io.read_metadata(str(p))
    assert (md.source, md.shape, md.nframes) == ('filename', (8, 6), 2)


def test_xml_generation(tmp_path):
    (tmp_path / 'a.pnn').write_bytes(b'')
    (tmp_path / 'a.xml').write_text(
        '<Cluster><Cluster><String><Val>ROI</String></Cluster></Cluster>')   # malformed on purpose
    md = pp.io.read_metadata(str(tmp_path / 'a.pnn'))
    assert md.error and md.source == 'filename'            # degrade, do not die


def test_json_generations(tmp_path):
    base = {"ctrl_params": [], "file_names": {"positions": "p", "indexes": "i", "json": "j", "sequence": ""},
            "seconds since 1Jan1904": "0"}
    v3 = dict(base, version="3.05", save_params={"element sekwencji": "a", "krok sekwencji": 1,
              "poczatek_nazwy": "x", "ROI": [64, 0, 32, 0], "nf": 7}, nframes=7, Nph=1, end="")
    (tmp_path / 'a.pnn').write_bytes(b''); (tmp_path / 'a.json').write_text(json.dumps(v3))
    md = pp.io.read_metadata(str(tmp_path / 'a.pnn'))
    assert (md.source, md.version, md.shape, md.nframes) == ('json', '3.05', (64, 32), 7)
    v20 = dict(base, version=20.01, rcv_ack={"ack": "", "data": []}, other={"seconds since 1Jan1904": "0", "ROI": [10, 0, 20, 0], "nf": 9})
    (tmp_path / 'b.pnn').write_bytes(b''); (tmp_path / 'b.json').write_text(json.dumps(v20))
    md = pp.io.read_metadata(str(tmp_path / 'b.pnn'))
    assert (md.source, md.version, md.shape, md.nframes) == ('json', '20.01', (10, 20), 9)


def test_metadata_attached_to_read_results(tmp_path):
    p = tmp_path / 'x-Nf3-T2u.ttg'
    rec = np.zeros(2, pp.io.TTG_DTYPE); rec['edge'] = 1; rec['njump'] = [0, 1]
    rec.tofile(p)
    tt = pp.io.read(str(p))[1]
    assert tt.metadata.attrs['Nf'] == 3 and abs(tt.metadata.get('T') - 2e-6) < 1e-15


def test_xml_sidecar(tmp_path):
    (tmp_path / 'a.pnn').write_bytes(b'')
    cl = lambda k, t, v: ('<Cluster><String><Val>%s</Val></String><LvVariant><Name/><%s><Val>%s</Val></%s></LvVariant></Cluster>' % (k, t, v, t))
    arr = ('<Cluster><String><Val>ROI</Val></String><LvVariant><Name/><Array><Dimsize>4</Dimsize>' +
           ''.join('<I32><Name/><Val>%d</Val></I32>' % v for v in (64, 0, 32, 0)) + '</Array></LvVariant></Cluster>')
    (tmp_path / 'a.xml').write_text('<Root>' + cl('Nf', 'I32', 12) + arr + cl('exposure', 'DBL', '0.5') + '</Root>')
    md = pp.io.read_metadata(str(tmp_path / 'a.pnn'))
    assert (md.source, md.nframes, md.shape) == ('xml', 12, (64, 32))
    assert md.get('exposure') == 0.5


def ack_json(delay):
    """json 1.0 'rcv_ack' sidecar as written next to TTG files"""
    return json.dumps({"version": 1.0, "rcv_ack": {"ack": ".*", "data": [
        {"addr": ["10.0.0.1", 1], "time": 1.0,
         "values": {"prog.vi::::delay": [[1.0, "self"], delay], "prog.vi::::MCT": [[1.0, "self"], 0.004]}}]}})


def test_rcv_ack_controls_and_ts(tmp_path):
    (tmp_path / 'a-sr0.ttg').write_bytes(b'')
    (tmp_path / 'a-sr0.json').write_text(ack_json(1e-4))
    t = np.array([3664372659, 3664372660], '>u4')        # LabVIEW seconds since 1904
    t.tofile(tmp_path / 'a-sr0.ts')
    md = pp.io.read_metadata(str(tmp_path / 'a-sr0.ttg'))
    assert md.version == '1.0' and md.controls == {'prog.vi::::delay': 1e-4, 'prog.vi::::MCT': 0.004}
    assert str(md.timestamps[0]) == '2020-02-12T17:17:39'     # UTC


def test_scan_series(tmp_path):
    rec = np.zeros(1, pp.io.TTG_DTYPE)
    rec['edge'] = 1
    for sr in (0, 1, 2, 3, 10):                          # numeric, not lexical, order
        rec.tofile(tmp_path / ('scan-sr%d.ttg' % sr))
        (tmp_path / ('scan-sr%d.json' % sr)).write_text(ack_json([1e-4, 2e-4][sr % 2]))
    (tmp_path / 'other-sr0.ttg').write_bytes(b'')
    s = pp.io.scan(str(tmp_path), 'scan')
    assert s.sr == [0, 1, 2, 3, 10] and len(s) == 5 and s.ext == '.ttg'
    v = s.values('prog.vi::::delay')
    assert v == [1e-4, 2e-4, 1e-4, 2e-4, 1e-4]
    assert s.groups(v) == {1e-4: [0, 2, 4], 2e-4: [1, 3]}
    assert s.values('prog.vi::::delay', key=lambda x: x * 1e6)[1] == 200.0
    assert 1 in s.read(0)
    with pytest.raises(ValueError):
        s.sequence()                                     # pickles need explicit consent


def test_oldest_filename_with_decimal_before_sr():
    # real 2017 file name: '-II2.75-sr0' must not be cut at '.75-sr0'; lower-case nf is the frame count
    n = 'pom1-maloFotonow-tw10.00u-tg35.00u-dw5.24G-fs250x450-nf1000k-T70-fT11k-II2.75-sr0'
    for name in (n, n + '.dat'):
        shape, a = M.parse_filename(name)
        assert shape == (250, 450) and a['II'] == 2.75 and a['sr'] == 0 and a['nf'] == 1e6
        assert a['tw'] == pytest.approx(10e-6) and a['dw'] == pytest.approx(5.24e9)
