"""Photonpacket: analysis of photon data (camera frames and time tags)."""
from .file import file
from .helpers import nom, std
from .region import circle, rect, rect2, ring, ellipse, halfcircle, square, line, paramregion
from .frameseries import frameseries, fsconcat, emptyframe, singleframe, fsplot, loadfs, fsmerge
from .timetags import timetags
from . import stat1d, stat2d, accum, settings, frameutils, kernels, coinc, io
from .hist1d import hist1d
from .hist2d import hist2d
from .bincountnd import bincountnd
from .timecorr import g2_delay, g3_delay, coinc_window, intensity_psd, trace
from .io import read
from .correlate import correlate, Correlation
from .coinc import coincn, bincoincn, sumdiff_hist, count_coincn, g2map, g2_region_map

__version__ = '0.3.0.dev0'
