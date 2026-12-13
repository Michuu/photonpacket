# Photonpacket

Analysis of photon data from the lab: **camera frames** (single-photon
sensitive cameras, `d = 2`) and **time tags** (TTG, ID Quantique ID900,
`d = 1`), photon-number statistics, and **n-fold coincidences** between them.

Documentation: **<https://docs.qodl.eu/photonpacket/>**

Everything is built on one data model, the `frameseries`:

```
photons : (Nphotons, d) integer array    one row per photon
idxs    : (Nframes+1,)  integer array    frame i = photons[idxs[i]:idxs[i+1]]
shape   : extent of each coordinate
```

* `frameseries`  - the master class (camera frames: x, y, optional extra columns)
* `timetags`     - a `frameseries` with `d = 1` (time within the frame, in ticks) plus
  time-specific helpers: tick length, absolute times, delay histograms, g2(τ)

so statistics (`mean`, `g2`, `thmodes`, …), frame selection, regions and
coincidences work identically on images and on time tags.

## Install

Pure Python (the former Cython extensions are now [numba](https://numba.pydata.org) kernels -
no compiler needed; the first call of each kernel compiles and caches it).

    uv pip install -e .[dev]      # or: pip install -e .[dev]   (extras: h5, zarr, docs, dev)
    pytest

Requires Python ≥ 3.10.

## Quick tour

```python
import photonpacket as pp

# --- camera photons (LabVIEW files) -----------------------------------
fs = pp.io.read('run12-fs512x512.pnn', div=10)       # or pp.file.read(...).getframeseries()
fs.mean(), fs.g2(), fs.thmodes()                     # photon-number statistics
img = fs.accumframes()                               # summed image

# --- time tags ---------------------------------------------------------
ch = pp.io.read('run07.ttg')                         # {1: timetags, 2: timetags} (per edge bit)
a, b = pp.io.read('raw.zarr')                        # per-channel ps stamps (e.g. ID900) -> timetags
t = pp.timetags.from_stamps(stamps_ps, tick=1e-12)   # your own sorted integer stamps

r = pp.correlate(a, b, window=2000, binsize=10)                       # any g2: r.g2, r.lags, r.err
tau, g2, counts = pp.g2_delay(t1, t2, tau_max=2e-6, binwidth=1e-9)   # cross g2(τ) in seconds
tau, g3, _      = pp.g3_delay(t1, t2, t3, tau_max=50e-9, binwidth=1e-9) # third order
coinc, acc, g2m = pp.g2map(write_tags, read_tags, binsize=8)          # frame-resolved g2 map
s = pp.io.scan(folder, 'scan_wr'); s.values(ctrl_path)                 # measurement scans
tau, g2, _      = pp.g2_delay(t1, tau_max=200e-9, binwidth=100e-12, onesided=True)  # autocorr
f, P11, P22, P12 = pp.intensity_psd(t1, t2, bin_sec=20e-9)           # intensity noise

# --- n-fold coincidences (any order; images or tags) -------------------
pp.bincoincn(fs_a, fs_b)                  # hist[x_a, x_b, y_a, y_b]
pp.sumdiff_hist(fs_a, fs_b, signs=[(1, 1), (1, -1)])   # sum in x, difference in y
pp.count_coincn(fs, fs, fs)               # ordered triples of distinct photons in a frame
pp.coincn(fs, fs, fs, mode='less')        # each unordered triple once
```

## Data formats

See [`doc/source/formats.rst`](doc/source/formats.rst). In short:

| format | what | reader |
|---|---|---|
| `pnn` | LabVIEW v2.1 interleaved camera photons (+ `.json`/`.xml` params) | `pp.file.read`, `pp.io.read_v21` |
| `split` | LabVIEW json 3.05 / 20.01: separate `indexes` + `positions` files | `pp.file.read` (via the json) |
| `ttg` | 7-byte (16-bit `njump`) and 9-byte (32-bit `njump`) TTG records | `pp.io.read_ttg`, `ttg_to_timetags` |
| `h5` | HDF5 transition records `prev_states`/`next_states`/`stamps`, clock from PPS (needs `h5py`) | `pp.io.read_transitions_h5`, `pp.io.sync_pps` |
| `zarr` | zarr group of per-channel `uint64` ps stamp arrays (needs `zarr`) | `pp.io.read_zarr_stamps` |
| `array`, `bits` | old QOSW `.dat` flavours: `>i4` shape + `>f8` array; `u1` digital channel stream | `pp.io.read_array`, `pp.io.read_bits` |
| `npz` | `frameseries.store()` / `pp.loadfs()` (replaces the broken pickle) | `pp.loadfs` |

## Metadata

`pp.io.read_metadata(path)` (also attached as `.metadata` to everything `pp.io.read` returns)
normalises the three generations of acquisition metadata - json 3.x/20.x sidecars, xml
sidecars and the oldest file-name-only convention (`-fs512x512-Nf10k`) - into shape,
frame count, file-name attributes (SI-scaled) and the raw sidecar. A damaged sidecar falls
back to the file name and is reported in `metadata.error`.

## Examples

`examples/` reproduces lab analyses on the original data (multimode quantum memory of the
2017 wavevector-multiplexing paper, EPR camera correlations, two-source super-resolution (astrosciema),
quantum-memory write-read g2, optomechanical memory with two PPS-synchronised taggers,
ID900 g2 / dead time / noise spectrum) plus a thermal-light
simulation; set `PP_DATA` to the `Exp` folder of the data share. Figures are in the docs.

## Layout

| module | contents |
|---|---|
| `frameseries`, `timetags` | data model |
| `kernels` | numba compute core: generic n-fold coincidence enumerator, delay histograms, file scanners |
| `coinc`, `accum` | high-level coincidence API (`accum` keeps the historic names) |
| `correlate` | one engine for all correlation functions: g2(τ) of streams, g2(Δx, Δy) of frames, n-fold, three normalisations |
| `timecorr` | g2(τ)/g3 front-ends in seconds, intensity PSD, gating helpers |
| `io/` | `lv`, `ttg`, `stamps`, `raw` readers, `metadata`, LabVIEW json/xml sidecar parsers, `read()` with format detection |
| `file` | legacy loader front-end (`pp.file.read`) |
| `region`, `stat1d`, `stat2d`, `hist1d`, `hist2d` | regions of interest, statistics, histograms |
| `tools/`, `examples/` | `lvjson_codegen.py` (developer tool for new json versions), `quickstart.py` |
| `frameutils/` | compatibility wrappers with the old Cython function names |

## Documentation

Online: **<https://docs.qodl.eu/photonpacket/>** (rebuilt automatically on every push to `master`).

To build locally:

    uv run --extra docs make -C doc html      # output in doc/build/html
    # without uv: pip install -e .[docs] && make -C doc html

Build with the project environment: the API pages import `photonpacket`, so its dependencies
(numpy, scipy, numba, uncertainties, ...) must be importable by Sphinx.

## Migrating from 0.2 (Cython)

* No build step; `setup.py`/`build.py` are gone, `pyproject.toml` uses setuptools.
* Old names keep working (`pp.file`, `frameseries`, `accum.*`, `frameutils.coinc.*`);
  `frameseries.store` now writes `.npz` and `loadfs` reads it (legacy pickles need `allow_pickle=True`).
* Behaviour changes: reading `Nframes=n` returns exactly `n` frames (was `n+1`);
  coincidence histograms ignore out-of-range entries instead of writing out of bounds;
  the TTG frame counter is unwrapped modulo 2¹⁶ (the prototype used 2¹⁶−1).

## License

MIT License, © 2017–2026 Quantum Optical Technologies, University of Warsaw. See [LICENSE](LICENSE).
