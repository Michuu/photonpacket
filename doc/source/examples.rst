Examples
========

Scripts in ``examples/`` reproduce analyses of lab projects, from the first photocorr
repository (2017) to the latest, on the original
data (set ``PP_DATA`` to the ``Exp`` folder of the data share), plus one simulation that
checks the correlation functions against theory.  The figures below are their output.

A multimode quantum memory: Stokes-anti-Stokes correlations
-----------------------------------------------------------

The analysis behind the 2017 wavevector-multiplexed memory paper (repository ``motg2``,
figures from the first photocorr repository, ``g2-ebar.py``): write (Stokes) and read
(anti-Stokes) photons of a cold-atom ensemble imaged in the far field, ~10\ :sup:`7` frames.
Raw coincidences - no background subtracted - show the momentum (anti-)correlation of the
pairs; the cross-correlation between 5 x 5 px cells is large (g2 ~ 70) only for coupled
cells across the whole field, the multimode capacity of the memory.  The original computed
every cell pair as a separate region selection; here per-pixel coincidences from
:func:`photonpacket.g2map` are box-summed, which gives identical numbers.

.. image:: _static/examples/motg2_image.png
   :width: 100%

.. image:: _static/examples/motg2_coincidences.png
   :width: 100%

.. image:: _static/examples/motg2_g2.png
   :width: 100%

Data ``QM-old/1703 testy MOTa/15 05`` (``pom1..5-sr0.dat`` + ``.xml``).

.. literalinclude:: ../../examples/motg2.py
   :language: python
   :start-at: import glob

EPR photon pairs on a camera
----------------------------

The final analysis of the 2017 EPR experiment (``photocorr/epr-final.py``): two arms of a
camera image, one photon per arm, coincidences in sum and difference coordinates minus the
accidental background.  Near-field pairs are correlated in position, far-field pairs
anti-correlated in momentum.

.. image:: _static/examples/epr_images.png
   :width: 100%

.. image:: _static/examples/epr_correlations.png
   :width: 100%

Data ``QM-old/1707 EPR MOT/19 09`` (``nf1-sr0.dat``, ``ff1-sr0.dat`` with ``.xml`` metadata).

.. literalinclude:: ../../examples/epr_camera.py
   :language: python
   :start-at: import os

Super-resolution of two sources with two-photon interference
------------------------------------------------------------

The final analysis of photocorr-astrosciema (``post-analysis-sequence1.py``): photon pairs
from two sources closer than their image width, imaged at four positions.  Cross and auto
coincidence maps between the outputs depend on the separation; a Poissonian
maximum-likelihood fit of the two-photon model estimates it for each of the five settings
of the scan.  The estimates approach the set separation at the largest setting and lie
above it at small separations, where the cross coincidences carry little information about
ε.  The 150 runs (12 GB) are preprocessed once and cached.

.. image:: _static/examples/astro_maps.png
   :width: 100%

.. image:: _static/examples/astro_estimates.png
   :width: 60%

Data ``QOptics/1017 astrosciema/1111 astro1`` (``sekw3-sr*.dat`` + ``.xml``).

.. literalinclude:: ../../examples/astrosciema.py
   :language: python
   :start-at: import glob

Write-read correlations of a quantum memory
-------------------------------------------

Time-tagged write and read photons from a gradient-echo memory
(``gem-g2/exp/analiza/analiza_wr_scan.py``): a 250-run scan read with
:class:`photonpacket.io.scan`, one frame per experimental repetition, and the
frame-resolved cross-correlation :func:`photonpacket.coinc.g2map`.  Each write pulse is
correlated with a read window - in reverse order, the signature of the echo.

.. image:: _static/examples/gemg2_arrivals.png
   :width: 100%

.. image:: _static/examples/gemg2_g2map.png
   :width: 100%

.. image:: _static/examples/gemg2_g2_cuts.png
   :width: 100%

Data ``QM/gemg2/2508 gemg2_dens`` (``scan_wr-sr*.ttg`` + ``.json``).

.. literalinclude:: ../../examples/gemg2_write_read.py
   :language: python
   :start-at: import os

Two synchronised time taggers: an optomechanical memory
-------------------------------------------------------

The Cauchy-Schwarz experiments with an optomechanical memory (``photocorr-fock/cs-paper``,
published values in ``fock-cs-plots``).  One time tagger records the single-photon
detector, a second one the shutter, write triggers and a PPS signal; each runs on its own
drifting 1 GHz clock and :func:`photonpacket.io.sync_pps` puts both on one time axis.
Every write trigger during an open shutter starts a frame
(:meth:`timetags.from_windows <photonpacket.timetags.timetags.from_windows>`).

Two experiments are compared: at a **high** photon rate the write and read photons are
strongly correlated (g2 = 1.78) but R = 0.78 < 1; at a **low** rate, with write and read
windows optimised for the Cauchy-Schwarz ratio, R = 1.37 > 1.  All photon and coincidence
counts and the correlation values equal the published ones; the uncertainties are
propagated from the joint covariance of the moments (``uncert=True``).  The window search of
the original analysis is re-run over its 20000 window choices: the chosen windows give the
largest R of the search, the median choice gives 1.12.

.. image:: _static/examples/fock_rate.png
   :width: 100%

.. image:: _static/examples/fock_statistics.png
   :width: 100%

.. image:: _static/examples/fock_window_search.png
   :width: 100%

Data ``CPH/spcm/04`` (``high-probability-write_*.h5``) and ``CPH/spcm/05``
(``cauchy5b/c/d_*.h5``).

.. literalinclude:: ../../examples/fock_cs_paper.py
   :language: python
   :start-at: import os

Continuous time tags: g2, dead time, noise spectrum
---------------------------------------------------

Two detectors behind a beam splitter recorded with an ID900 (``hot-rydvac``): 10 s, 2 MHz per
channel.  The cross-correlation shows bunching with a 1.4 MHz beat note, which also appears
in the intensity cross-spectrum; the autocorrelations show each detector's dead time.

.. image:: _static/examples/rydvac_g2_cross.png
   :width: 100%

.. image:: _static/examples/rydvac_deadtime.png
   :width: 100%

.. image:: _static/examples/rydvac_psd.png
   :width: 100%

Data ``Rydberg/rydvac/g2/raw_26_10_09_17_00.zarr``.

.. literalinclude:: ../../examples/rydvac_g2.py
   :language: python
   :start-at: import os

Simulation: thermal light, g2 and g3
------------------------------------

Thermal light (complex Gaussian field, 20 ns coherence time) and coherent light, detected
by three detectors.  Theory gives :math:`g^{(2)}(0) = 2` and :math:`g^{(3)}(0,0) = 6` for
thermal light and 1 for coherent light; the simulation gives 2.01 and 5.5 (the 4 ns bins
average over the peak).  The three ridges of :math:`g^{(3)}` are the pairwise bunching
of detectors 1-2, 1-3 and 2-3.

.. image:: _static/examples/sim_g2.png
   :width: 100%

.. image:: _static/examples/sim_g3.png
   :width: 60%

.. literalinclude:: ../../examples/simulated_thermal.py
   :language: python
   :start-at: import matplotlib.pyplot as plt
