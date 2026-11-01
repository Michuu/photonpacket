"""Frames of the optomechanical-memory experiments (shared by the cs-paper examples)."""
import os

import photonpacket as pp


def frames(root, folder, prefix, length_us):
    """Shutter-gated frames after each write trigger; tag times in 100 ns units as in the
    original analysis (``uint32(t * 1e7)``)."""
    read = lambda name: pp.io.read(os.path.join(root, folder, '%s_%s.h5' % (prefix, name)),
                                   edge=('rise', 'fall'))
    photons, events = pp.io.sync_pps(read('mitochondria'), read('dragons'), pps=(3, 'rise'))
    start, stop = pp.timecorr.on_periods(events[0, 'rise'].absolute(), events[0, 'fall'].absolute())
    trig = events[1, 'rise'].absolute()
    trig = trig[pp.timecorr.inside(trig, start, stop)]
    fr = pp.timetags.from_windows(photons[0, 'rise'].absolute(), trig, trig + length_us * 1000, tick=1e-9)
    return pp.timetags(fr.photons // 100, fr.idxs, shape=length_us * 10, tick=1e-7)


def low_rate(root):
    """The low-rate (Cauchy-Schwarz) runs cauchy5b-d, 2 ms frames."""
    return pp.fsconcat([frames(root, '05', p, 2000) for p in ('cauchy5b', 'cauchy5c', 'cauchy5d')])
