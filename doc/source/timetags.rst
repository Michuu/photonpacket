Time tags
=========

A :class:`~photonpacket.timetags.timetags` object holds the arrival times of the photons of
one detection channel as **integer clock ticks**, organised in frames.  Time tags are the
``d = 1`` case of the frameseries, so everything in :doc:`camera` and :doc:`coincidences`
applies too.

Creating time tags
------------------

.. code-block:: python

   import numpy as np
   import photonpacket as pp

   rng = np.random.default_rng(3)
   stamps = np.sort(rng.integers(0, 10**9, 5000)).astype(np.uint64)    # picoseconds

   continuous = pp.timetags.from_stamps(stamps, tick=1e-12)                    # one frame
   periodic   = pp.timetags.from_stamps(stamps, period=10**6, tick=1e-12)      # 1 us frames
   gated      = pp.timetags.from_windows(stamps, starts=[0, 5 * 10**8], stops=[10**8, 6 * 10**8])
   print(continuous, periodic.N[:5], gated.N)

* ``period`` frames are the natural form for pulsed experiments (frame = repetition);
  statistics such as ``periodic.g2()`` then describe the photon number per pulse.
* ``from_windows`` / ``from_gates`` cut arbitrary gates, for example shutter-open periods.
* ``reframe(period)`` re-cuts existing tags into different frames.

Several time taggers, gating
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Recordings of different devices are aligned with their PPS inputs, then gated by a shutter
and cut into frames after each trigger::

    photons, events = pp.io.sync_pps(pp.io.read('det.h5', edge=('rise', 'fall')),
                                     pp.io.read('ctrl.h5', edge=('rise', 'fall')),
                                     pps=(3, 'rise'))
    start, stop = pp.timecorr.on_periods(events[0, 'rise'].absolute(), events[0, 'fall'].absolute())
    trig = events[1, 'rise'].absolute()
    trig = trig[pp.timecorr.inside(trig, start, stop)]           # triggers while the shutter is open
    frames = pp.timetags.from_windows(photons[0, 'rise'].absolute(), trig, trig + 10**6, tick=1e-9)

Time helpers: ``absolute()`` (ticks), ``seconds()``, ``rate()``, ``duration``,
``histogram(binsize)`` (arrival-time histogram inside the frame).

Delay histograms and g2(τ)
--------------------------

These are front-ends of :func:`photonpacket.correlate` in physical units; see
:doc:`correlations` for the general function (other coordinates, orders, normalisations).

.. code-block:: python

   t1 = stamps
   t2 = np.sort(np.r_[rng.integers(0, 10**9, 5000), t1[::5] + 3000]).astype(np.uint64)

   # cross-correlation of two channels, normalised: g2 = 1 for uncorrelated light
   tau, g2, counts = pp.g2_delay(t1, t2, tau_max=20e-9, binwidth=1e-9, tick=1e-12)

   # autocorrelation of one channel; onesided -> start/multi-stop histogram, tau >= 0
   tau, g2a, _ = pp.g2_delay(t1, tau_max=20e-9, binwidth=1e-9, onesided=True, tick=1e-12)

The two-pointer algorithm never forms the pair matrix, so recordings with 10⁸ tags are fine.
The same is available as methods: ``tags.crosscorr(other, binwidth, maxlag)`` and
``tags.autocorr(...)`` return raw counts or, with ``normalize=True``, g2.

Higher orders
-------------

.. code-block:: python

   t3 = np.sort(np.r_[rng.integers(0, 10**9, 5000), t1[::5] - 2000]).astype(np.uint64)

   # g3(tau_1, tau_2): histogram of (t2 - t1, t3 - t1) over photon triples, normalised
   tau, g3, counts = pp.g3_delay(t1, t2, t3, tau_max=10e-9, binwidth=1e-9, tick=1e-12)

   # n-fold coincidences of different channels within a window, and the accidental level
   n, accidental = pp.coinc_window(t1, t2, t3, window=5e-9, tick=1e-12)

Both are sweeps over sorted tags - no list of pairs or triples is ever built.  For frame-based
data use the n-fold functions of :doc:`coincidences` instead.

Frame-resolved correlations
---------------------------

When each frame is one repetition of an experiment (write/read sequences, pulsed sources),
:func:`~photonpacket.coinc.g2map` correlates photon times *within* frames and normalises by
the accidental level ``h_a(t_a) h_b(t_b) / N_frames``:

.. code-block:: python

   a = pp.timetags.from_stamps(t1, period=10**5, tick=1e-12)
   b = pp.timetags.from_stamps(t2, period=10**5, tick=1e-12, nframes=a.Nframes)
   coinc, acc, g2map = pp.g2map(a, b, binsize=1000)

See :doc:`examples` for a quantum-memory measurement analysed this way.

Intensity noise
---------------

.. code-block:: python

   tr = pp.trace(t1, binwidth=1e-6, tick=1e-12)        # counts per 1 us bin
   f, P11, P22, P12 = pp.intensity_psd(t1, t2, bin_sec=1e-6, seg_len=256,
                                       block_sec=0.0005, tick=1e-12)

The spectra are normalised to shot noise (1 for Poissonian light); the real part of the
cross-spectrum ``P12`` isolates intensity noise common to both detectors.

Coincidences between tags
-------------------------

When the tags share frames (periodic or gated), every n-fold coincidence function applies:

.. code-block:: python

   a = pp.timetags.from_stamps(t1, period=10**5, tick=1e-12)
   b = pp.timetags.from_stamps(t2, period=10**5, tick=1e-12, nframes=a.Nframes)
   print(pp.count_coincn(a, b))
   delay_hist = pp.sumdiff_hist(a, b, signs=[(1, -1)])       # histogram of t_a - t_b

Gating with regions
-------------------

``line(t0, t1)`` is a one-dimensional region, so the usual region logic works on tags:

.. code-block:: python

   window = pp.line(1000, 5000)
   inside = window.getframeseries(periodic)
