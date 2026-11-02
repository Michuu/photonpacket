Correlation functions
=====================

All correlation functions in photonpacket are one operation: a histogram of photon pairs
(or n-tuples) that occur together - in the same camera frame, the same trigger period, or
the same continuous recording - divided by what uncorrelated photons would give.
:func:`photonpacket.correlate` does it for any coordinates, any order and any of these cases;
:func:`~photonpacket.timecorr.g2_delay`, :func:`~photonpacket.timecorr.g3_delay` and
:func:`~photonpacket.coinc.g2map` are convenience front-ends.

.. code-block:: python

   import numpy as np
   import photonpacket as pp

   rng = np.random.default_rng(0)

Time delays in a continuous stream
----------------------------------

A recording is one long frame.  The ``window`` bounds the delays, and because the tags are
sorted in time, only partners within the window are ever visited - the cost grows with
the number of pairs in the window, not with the square of the number of photons.

.. code-block:: python

   t1 = np.sort(rng.integers(0, 10**10, 20000))                       # ps
   t2 = np.sort(np.r_[rng.integers(0, 10**10, 20000), t1[::4] + 2000])
   a = pp.timetags.from_stamps(t1, tick=1e-12)
   b = pp.timetags.from_stamps(t2, tick=1e-12)

   r = pp.correlate(a, b, window=20000, binsize=1000)    # +-20 ns in 1 ns bins
   print(r)                                               # counts, accidentals, g2, err, lags
   peak = r.lags_s[0][np.nanargmax(r.g2)]                 # 2 ns
   auto = pp.correlate(a, window=20000, binsize=1000)     # one series: distinct photons only

   # the same in seconds, as before
   tau, g2, counts = pp.g2_delay(a, b, tau_max=20e-9, binwidth=1e-9)

Higher orders take more series: ``pp.correlate(a, b, c, window=...)`` histograms
``(t_b - t_a, t_c - t_a)`` - :math:`g^{(3)}(\tau_1, \tau_2)`.

Displacements on a camera
-------------------------

The same call with two coordinates gives :math:`g^{(2)}(\Delta x, \Delta y)` within camera
frames - here for photon pairs born at the same spot:

.. code-block:: python

   nf = 20000
   n = rng.poisson(0.5, nf)
   pairs = rng.random(nf) < 0.05                                       # 5% of frames: a pair
   idx = np.r_[0, np.cumsum(n + 2 * pairs)]
   ph = rng.integers(0, 40, (idx[-1], 2))
   start = idx[:-1][pairs] + n[pairs]
   ph[start + 1] = np.clip(ph[start] + rng.integers(-1, 2, (pairs.sum(), 2)), 0, 39)
   fs = pp.frameseries(ph.astype(np.uint16), idx, (40, 40))

   r = pp.correlate(fs, window=(6, 6))                    # autocorrelation, +-6 px
   print(r.g2[6, 6], r.g2[0, 0])                          # strongly bunched at zero, ~1 far away

``combine`` chooses what is histogrammed:

* ``'diff'`` (default): displacements ``x_k - x_0`` - g2(tau), g2(dx, dy), g3(tau1, tau2);
* signs, e.g. ``(1, -1)`` (two series): ``x_a + x_b`` in the first, ``x_a - x_b`` in the second
  coordinate - the sum coordinates of momentum-anticorrelated pairs;
* ``'abs'``: absolute coordinates of every photon - maps such as ``g2(t_write, t_read)``
  (:func:`~photonpacket.coinc.g2map`).

Normalisation
-------------

The accidental level is a physical assumption, so it is explicit:

* ``'frames'`` - frames are independent repetitions; accidentals are the correlation of the
  accumulated photon histograms divided by the number of frames.  Correct for any beam or
  pulse shape (default for frame data).
* ``'flat'`` - one stationary stream: :math:`N_a N_b \delta (T - |\Delta|) / T^2` per bin of
  width :math:`\delta` (default for a single-frame stream).
* ``'trace'`` - a stream whose intensity drifts: the correlation of count traces binned at
  ``trace_bin``.  This removes correlations slower than ``trace_bin`` and so changes what g2
  means; it is never chosen automatically.

.. code-block:: python

   flat = pp.correlate(a, window=20000, binsize=1000, normalize='flat')
   drift = pp.correlate(a, window=20000, binsize=1000, normalize='trace', trace_bin=10**7)
   raw = pp.correlate(a, b, window=20000, binsize=1000, normalize=None)    # counts only

Each result carries ``counts``, ``accidentals``, ``g2`` (their ratio), ``err`` (Poissonian)
and the bin centres ``lags`` (``lags_s`` in seconds for time tags), so the normalisation can
always be inspected.
