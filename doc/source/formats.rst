Data formats
============

All readers end in the same place: a :class:`~photonpacket.frameseries.frameseries`
(camera data) or a :class:`~photonpacket.timetags.timetags` (one-dimensional
time stamps).  :func:`photonpacket.io.read` picks the reader from the file
extension; pass ``fmt=`` to override.

LabVIEW camera files (``pnn``)
------------------------------

Body: repeated blocks ``>i4 nph, >i4 nc`` followed by ``nph*nc`` big-endian
``u2`` - one block per camera frame, ``nc`` numbers per photon.  The columns
are selected with ``mode=``:

==================== ======================================
mode                 columns kept
==================== ======================================
``fit``              x, y of the fitted position (default)
``max``              x, y of the raw maximum
``fit_step_max``     fit x, y, step, max x, y
``fit_step_val_max`` fit x, y, step, value, max x, y
``all``              all 8 columns
``ttg``              first 4 columns
==================== ======================================

Positions are in units of ``1/div`` pixel (``div=10`` default).  Parameters
(frame shape ``ROI``, number of frames) come from a ``.json`` or ``.xml``
next to the file, or from ``-fs<X>x<Y>`` / ``-Nf<N>`` tags in the file name.

Split files (json 3.05, 20.01)
------------------------------

The json names two raw files: ``indexes`` (``>i4`` pairs *photons in frame*,
*cumulative photons*) and ``positions`` (``>u2`` pairs x, y).

TTG files (``ttg``)
-------------------

Big-endian records ``edge u1, njump u2, njumpT u2, tim u2`` (7 bytes) or with
``njump u4`` (9 bytes, no wrap-around).  ``edge`` is a channel bit mask,
``njump`` the free-running frame counter (unwrapped by the reader),
``tim`` the time within the frame in units of 12.5 ns.  The reader returns
one ``timetags`` per channel bit, all with the same frame numbering.

Scans
-----

A measurement scan is a series ``<name>-sr<N>.<ext>`` (one run per setting), each with its
metadata sidecar::

    s = pp.io.scan(folder, 'scan_wr')                    # runs in numeric sr order
    delay = s.values('mot_fpga2cl3.vi::::Tab Control[0]::DDS2 CH3::dds2 CH3\npulses',
                     key=lambda v: v[0][3]['delay'])     # control value of every run
    for value, runs in s.groups(delay).items():          # repeated scan points together
        tags = [s.read(i, edges=(1, 2)) for i in runs]

Values come from the controls recorded in each run's json; ``<name>_sequence.npy`` (a pickle)
is an optional fallback, loaded only with ``s.sequence(allow_pickle=True)``.

Metadata
--------

:func:`photonpacket.io.read_metadata` reads every generation of metadata and merges it into
one :class:`~photonpacket.io.metadata.Metadata` (``.metadata`` on everything ``pp.io.read`` returns):

* json sidecars - version 3.x (``save_params``), 20.x (``other``) and the 1.x control
  acknowledgements of TTG runs; the acknowledged LabVIEW controls become
  ``metadata.controls`` (``{ctrl_path: value}``);
* xml sidecars (LabVIEW cluster dumps: ``ROI``, ``Nf``, ...);
* ``.ts`` files - LabVIEW wall-clock times per saved chunk -> ``metadata.timestamps``;
* the file name: ``-fs512x512``, ``-Nf10k``, ``-T5m`` ... -> ``metadata.attrs``.

A damaged sidecar falls back to the file name and is reported in ``metadata.error``.

Transition records (``h5``)
---------------------------

HDF5 files with ``prev_states``, ``next_states`` and ``stamps`` (the timestamp-card format used
for the Fock-state experiments).  A channel rises where its bit goes 0 → 1; the reader returns
one ``timetags`` per channel (``edge='rise'``, ``'fall'`` or ``'both'``)::

    ch = pp.io.read('trace.h5')          # clock detected from the PPS input (channel 3)
    ch[1]                                # rising edges on input 1

The clock (1 GHz for recent cards, 125 MHz for older ones) is found from the spacing of the
PPS pulses; pass ``f_clock=`` for files without PPS.  ``edge=('rise', 'fall')`` returns both
edges keyed ``(channel, edge)``.  Several time taggers are put on one drift-free time axis
with :func:`photonpacket.io.sync_pps` (see :doc:`timetags`).

Some acquisition versions wrote ``prev_states`` and ``next_states`` the wrong way round (the
analysis scripts for those files load them swapped).  If rising edges look like falling ones,
pass ``swap_states=True``.

Requires ``h5py``.  :func:`photonpacket.io.stamps.transitions_to_timetags` does the same for
arrays already in memory.

Per-channel stamp arrays (``zarr``)
-----------------------------------

A zarr group with ``arr_0``, ``arr_1`` ... of ``uint64`` picoseconds::

    a, b = pp.io.read('raw.zarr')        # list of timetags, tick = 1 ps

This is the way in for ID900 measurements: the stream is decoded by ``pyid900`` and the
decoded stamps are saved; photonpacket does not parse the raw device stream.

Requires ``zarr``.

Old ``.dat`` files
------------------

The extension ``.dat`` was used for three different things in the QOSW experiments;
:func:`photonpacket.io.read` tells them apart by content (:func:`photonpacket.io.sniff_dat`):

* **camera photons** - the usual interleaved format (with ``.xml`` metadata next to it);
* **float arrays** (``array``) - ``>i4`` rows, cols followed by big-endian ``f8`` data,
  returned as a 2-D ``ndarray``;
* **digital bit streams** (``bits``) - one byte per clock cycle, bit *k* set when channel *k*
  fired.  These cannot be recognised from content, so ask for them explicitly::

      ch = pp.io.read('pom-sr2.dat', fmt='bits', tick=10e-9)     # {channel: timetags}
      ch = pp.io.read('pom-sr2.dat', fmt='bits', msb_first=True) # old '01100000' mask convention

  Tag times are sample indices, so photons on two channels in the same cycle have equal times
  (a coincidence in delay bin 0).

Stored series (``npz``)
-----------------------

:meth:`~photonpacket.frameseries.frameseries.store` /
:func:`~photonpacket.frameseries.loadfs`.
