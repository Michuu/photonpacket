"""
Backward-compatibility layer for the former Cython ``frameutils`` package.

The compute code now lives in :mod:`photonpacket.kernels` (numba).  As before,
every function is also available directly as ``frameutils.<name>`` (e.g.
``pp.frameutils.autocoinc``); new code should use :mod:`photonpacket.coinc`.
"""
from . import coinc, accum, arraysplit  # noqa: F401
from .coinc import (coinc, coinc3, coinc4, coinc4_2, autocoinc, bincoinc, binautocoinc,  # noqa: F401,F811
                    bincoincsd, bincoinc_4d_sd, binautocoincsd, bincoinc4sd, bincoinc4sd2, bincount2d)
from .accum import (concat_coinc, concat_autocoinc, concat_coinc3, concat_coinc4,  # noqa: F401
                    accum_bincoinc, accum_bincoinc_4d_sd, accum_bincoincsd, accum_bincoinc4sd,
                    accum_bincoinc4sd2, accum_binautocoincsd)
from .arraysplit import arraysplit  # noqa: F401
