Camera photons: statistics and regions
======================================

The examples use synthetic photons; real data is loaded as shown in :doc:`formats`.

.. code-block:: python

   import numpy as np
   import photonpacket as pp

   rng = np.random.default_rng(1)
   n = rng.poisson(rng.exponential(0.5, 5000))          # thermal-like photon numbers
   idxs = np.r_[0, np.cumsum(n)]
   photons = np.stack([rng.integers(0, 64, idxs[-1]),
                       rng.integers(0, 64, idxs[-1])], 1).astype(np.uint16)
   fs = pp.frameseries(photons, idxs, shape=(64, 64))

Photon-number statistics
------------------------

.. code-block:: python

   print(fs.mean(), fs.var(), fs.g2())     # g2 ~ 2 for thermal light
   print(fs.thmodes())                     # number of thermal modes
   print(pp.stat1d.qmandel(fs))            # Mandel Q: 0 Poissonian, >0 bunched, <0 sub-Poissonian
   print(pp.stat1d.subbinomial(fs, N=64*64))
   print(fs.mean(uncert=True))             # with statistical uncertainty (uncertainties package)

Between two series (equal number of frames):

.. code-block:: python

   other = fs.copy()
   print(pp.stat2d.g2(fs, other), pp.stat2d.corr(fs, other), pp.stat2d.R2(fs, other))

Joint and marginal photon-number histograms:

.. code-block:: python

   h = pp.hist2d.fromfs(fs, other)
   print(h.g2(), h.mariginal(0).mean(), h.p11())
   print(pp.hist1d.fromfs(fs).hist[:5])

Images
------

.. code-block:: python

   img = fs.accumframes()                  # photon counts per pixel, shape (64, 64)
   img_first = fs.accumframes(first=0, nframes=1000, minphotons=1, maxphotons=3)

Regions of interest
-------------------

Regions are shapes in pixel coordinates; combine them with ``&``, ``|``, ``^`` and ``~``:

.. code-block:: python

   left  = pp.rect((0, 0), (32, 64))
   disc  = pp.circle(10, (40, 40))
   roi   = left | disc
   sub = roi.getframeseries(fs)            # photons inside the region, same frames
   print(sub.N.sum(), roi.isinregion((5, 5)))

Available shapes: :class:`~photonpacket.region.rect`, ``rect2``, ``square``, ``circle``,
``ring``, ``ellipse`` (rotated), ``halfcircle``, the 1-D ``line`` and
:class:`~photonpacket.region.paramregion` for cuts on extra photon parameters.

Editing a series
----------------

.. code-block:: python

   fs.delframes(max_photons=5)             # drop frames with more than 5 photons (in place)
   fs.rotate(0.1, centerpoint=(32, 32))
   fs.rescale(2.0)
   combined = pp.fsconcat([fs, fs])
   fs.store('series.npz'); back = pp.loadfs('series.npz')
