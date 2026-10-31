Concepts
========

One data model: the frameseries
-------------------------------

Everything in photonpacket is a :class:`~photonpacket.frameseries.frameseries`: a list of
*frames*, each holding a variable number of photons.  It is stored flat, which keeps it
compact and lets the compiled kernels sweep it without Python overhead:

.. code-block:: python

   import numpy as np
   import photonpacket as pp

   photons = np.array([[3, 4], [5, 1],  [2, 2],  [7, 7], [0, 9], [8, 8]], dtype=np.uint16)
   idxs    = np.array([0, 2, 2, 6])         # frame i = photons[idxs[i]:idxs[i+1]]
   fs = pp.frameseries(photons, idxs, shape=(10, 10))

   print(fs.Nframes, fs.N)                  # 3 frames with 2, 0 and 4 photons
   print(fs[0].photons)                     # frame 0
   print(fs[[0, 2]].N)                      # a sub-series of frames 0 and 2

``photons`` has one row per photon and ``d`` columns.  What the columns mean is up to the data:

================  ===========  ==========================================================
class             ``d``        columns
================  ===========  ==========================================================
``frameseries``   2 (or more)  *x, y* pixel of the photon (+ optional fit parameters)
``timetags``      1            arrival time within the frame, in integer clock ticks
================  ===========  ==========================================================

:class:`~photonpacket.timetags.timetags` *is* a frameseries with ``d = 1`` plus time-specific
extras (tick length, absolute times, delay histograms), so photon statistics, selection and
coincidences work identically for images and for time tags.  A frame is whatever your experiment
repeats: a camera exposure, a trigger period, a gate, or - for continuous tags - the whole
recording.

Empty frames are kept on purpose: they are essential for photon-number statistics.

Where to go next
----------------

* camera photons, statistics and regions: :doc:`camera`
* coincidences of any order: :doc:`coincidences`
* time tags, g2(τ), noise spectra: :doc:`timetags`
* loading data and metadata: :doc:`formats`
