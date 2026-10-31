Migrating from 0.2
==================

* **No compilation.** The Cython extensions are replaced by numba kernels; ``setup.py`` and
  ``build.py`` are gone and ``pyproject.toml`` uses setuptools.
* **Names are kept.** ``pp.file``, ``frameseries``, ``accum.*``, ``stat1d``/``stat2d``, regions
  and the old ``frameutils.coinc`` function names still work.  New code should prefer
  :mod:`photonpacket.coinc` and :func:`photonpacket.io.read`.
* **Renamed:** ``ellpise`` → ``ellipse``; ``stat1d.subbinomal`` → ``subbinomial`` (now implemented).
* **Storage:** ``frameseries.store`` writes ``.npz``; legacy pickles load only with
  ``loadfs(path, allow_pickle=True)``.
* **Behaviour changes:** reading ``Nframes=n`` returns exactly ``n`` frames (it returned
  ``n+1``); coincidence histograms skip out-of-range entries; the TTG frame counter is
  unwrapped modulo 2¹⁶.
* **Shape detection:** a frame shape detected from the data is now ``max + 1`` (the largest
  photon used to be cut off) and is no longer rescaled by ``10/div``.
* **Python:** 3.10 or newer, numpy 2 compatible.
