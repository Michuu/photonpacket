Coincidences of any order
=========================

A *coincidence* of order *n* is an *n*-tuple of photons from the **same frame**.  The engine
(:func:`photonpacket.kernels.coinc_frames`) enumerates them frame by frame in compiled code;
the front-end functions of :mod:`photonpacket.coinc` take frame series - one per photon of
the tuple.  Passing the *same* series several times takes several photons from one frame.

.. code-block:: python

   import numpy as np
   import photonpacket as pp

   rng = np.random.default_rng(2)
   def series(rate, shape=(8, 8), nframes=2000):
       n = rng.poisson(rate, nframes); idxs = np.r_[0, np.cumsum(n)]
       ph = np.stack([rng.integers(0, s, idxs[-1]) for s in shape], 1).astype(np.uint16)
       return pp.frameseries(ph, idxs, shape)
   a, b = series(1.0), series(1.5)

Counting, collecting, histogramming
-----------------------------------

.. code-block:: python

   print(pp.count_coincn(a, b))               # photon pairs, one from each series
   print(pp.count_coincn(a, a))               # ordered pairs of distinct photons in a
   print(pp.count_coincn(a, a, a, mode='less'))   # each unordered triple once
   tuples = pp.coincn(a, b)                    # array (Ncoinc, 4): x_a, y_a, x_b, y_b

   h4 = pp.bincoincn(a, b)                     # full histogram [x_a, x_b, y_a, y_b]
   print(h4.shape)

``mode`` decides how photons from the *same* series are combined: ``'diff'`` (default) visits
all ordered tuples of distinct photons, ``'less'`` every unordered combination once.

Sum and difference variables
----------------------------

Correlations of entangled photons are usually sharp in a *sum* or *difference* of coordinates.
:func:`~photonpacket.coinc.sumdiff_hist` histograms those directly:

.. code-block:: python

   # sum in x, difference in y of one photon from a and one from b
   sd = pp.sumdiff_hist(a, b, signs=[(1, 1), (1, -1)])
   print(sd.shape)                             # (2*8-1, 2*8-1)

   # fourth order: two photons from each series, total sum / difference
   sd4 = pp.accum.coinchist4(a, b, (1, -1))

The ``accum`` module keeps the historic function names (``accumcoinc``, ``coinchist``,
``autocoinchist`` ...); they are thin wrappers around the same engine.

Accidentals
-----------

The accidental-coincidence background from the photon-number histograms:

.. code-block:: python

   acc = pp.accum.acchist(a.accumframes(), b.accumframes(), signs=(1, -1), Nframes=a.Nframes)

Writing your own projection
---------------------------

Every histogram is "project each tuple with a small integer linear map, then bin":
``out[j] = shift[j] + sum_k W[j,k] * photons_k[row_k, col[j]]``.  Anything not covered by the
helpers can be built by calling :func:`photonpacket.kernels.coinc_frames` with your own
``W``, ``col``, ``shift`` and histogram.
