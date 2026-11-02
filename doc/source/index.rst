photonpacket
============

Photonpacket analyses photon data from single-photon experiments:

* **camera frames** from single-photon sensitive cameras (each photon has an *x, y* position),
* **time tags** from time-to-digital converters and time controllers (each photon has an arrival time),

with photon-number statistics, regions of interest and **n-fold coincidences** that work the
same way for both.  Heavy loops are compiled with `numba <https://numba.pydata.org>`_ - there
is no build step.

.. code-block:: python

   import numpy as np
   import photonpacket as pp

   rng = np.random.default_rng(0)
   t1 = np.sort(rng.integers(0, 10**10, 20000)).astype(np.uint64)     # time stamps in ps
   t2 = np.sort(np.r_[rng.integers(0, 10**10, 20000), t1[::4] + 2000]).astype(np.uint64)
   tau, g2, counts = pp.g2_delay(t1, t2, tau_max=50e-9, binwidth=1e-9, tick=1e-12)
   print(tau[g2.argmax()] * 1e9, 'ns')       # the correlation peak sits at +2 ns

Installation
------------

.. code-block:: console

   $ uv pip install -e .            # or: pip install -e .
   $ uv pip install -e .[h5,zarr]   # optional readers for HDF5 / zarr stamps
   $ uv run --extra dev pytest      # run the tests

Python 3.10 or newer.  The first call of each numba kernel compiles it (a few seconds) and the
result is cached on disk.

.. toctree::
   :maxdepth: 2
   :caption: Guide

   concepts
   camera
   coincidences
   correlations
   timetags
   formats
   examples
   migration

.. toctree::
   :maxdepth: 1
   :caption: Reference

   api
