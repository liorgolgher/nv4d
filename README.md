# nv4d

Analysis of 4D (volumetric, time-resolved) neurovascular two-photon recordings made with a TAG
lens and photon counting (PySight / rPySight). It replaces the scripts in
[`Signal_processing_phd`](https://github.com/liorgolgher/Signal_processing_phd) with an importable,
tested package, and replaces manual labelling of vessel segments with automated segmentation.

**Status (December 2026).** Every estimator is validated against synthetic phantoms with known
ground truth. Nothing has yet been run on the real recordings. The numbers below say the methods
are correct and by how much they beat the legacy estimators under controlled conditions; they do
not yet say how well they work on the data.

## Install

```
pip install -e ".[dev]"
pytest
```

## What is in it

| Module | Purpose |
|---|---|
| `nv4d.io` | PySight stores (lazy sub-block reads, axis conversion), TIFF volumes, FIJI overlay CSVs and RoiSet archives |
| `nv4d.preprocess` | time-collapsed volumes, capped axial gain, Anscombe transform |
| `nv4d.vessels` | multi-scale tubeness in physical units for anisotropic voxels; noise-adaptive hysteresis; half-maximum trimming |
| `nv4d.graph` | skeleton to vessel-segment graph with lengths, radii, depth and orientation; per-segment label volume |
| `nv4d.diameter` | cross-section kymographs along curved centrelines; blurred-cylinder fit giving diameter, position, brightness and a standard error per time point |
| `nv4d.traces` | photon traces from boxes; dF/F with a long-window lower-envelope baseline |
| `nv4d.coupling` | lagged correlation with phase-randomised surrogates; smooth response kernel by cross-validated regression |
| `nv4d.metrics` | Dice, centreline Dice, recall against manual boxes |
| `nv4d.phantom` | vascular volumes and single-vessel movies with known truth |
| `nv4d.qc`, `nv4d.cli` | overlay images; `nv4d inspect`, `nv4d collapse`, `nv4d segment-vessels` |

Conventions: volumes are `(z, y, x)`, movies `(t, z, y, x)`, and `spacing` is `(dz, dy, dx)` in
micrometres. PySight's `(t, lines, columns, z)` order is converted once, in `nv4d.io`.

## Quick start

```
nv4d inspect recordings/*.zarr
nv4d collapse recordings/*.zarr -o summed.tif --spacing 1.1 1.07 0.27
nv4d segment-vessels summed.tif -o seg --spacing 1.1 1.07 0.27 --manual-boxes RoiSet.zip
```

`docs/ANALYSIS_GUIDE.md` walks through the whole analysis and says what to check at each step.

## Results on phantoms

Segmentation of random vessel networks (five seeds; 2 x 1 x 1 um voxels, 3 um axial PSF, uneven
axial illumination, Poisson noise). "Median + Otsu" is the legacy route to a binary mask.
Reproduce with `python benchmarks/segmentation_phantom.py`.

| Peak photons per voxel | Method | Dice | Centreline Dice |
|---|---|---|---|
| 25 | nv4d | 0.85 | 0.99 |
| 25 | median + Otsu | 0.77 | 0.99 |
| 8 | nv4d | 0.85 | 0.96 |
| 8 | median + Otsu | 0.47 | 0.56 |
| 3 | nv4d | 0.72 | 0.85 |
| 3 | median + Otsu | 0.06 | 0.03 |

Diameter of a 5 um vessel imaged at 30 volumes per second with 0.27 x 1.06 um pixels, both
estimators compared at 2 Hz on the same photons. "Legacy" is the fixed-threshold Radon width of
`radon_dynamics_milker.py`. Reproduce with `python benchmarks/diameter_legacy_vs_model.py`.

| Condition | Estimator | r with true diameter | RMS error of relative change | r with brightness |
|---|---|---|---|---|
| 8% vasomotion, steady brightness | model fit | 0.99 | 0.6% | - |
| | legacy | 0.96 | 5.6% | - |
| steady diameter, brightness +-30% | model fit | - | 0.7% | -0.08 |
| | legacy | - | 11.5% | 0.94 |
| vasomotion and brightness +-30% | model fit | 0.99 | 0.7% | 0.01 |
| | legacy | 0.58 | 12.3% | 0.77 |

The standard errors reported by the fit are calibrated: the ratio of actual error to reported
error has a standard deviation of 1.0 in the tests.

## Documents

- `docs/DATASETS.md` - recordings named in the legacy code, by session, for requesting the data.
- `docs/LEGACY_AUDIT.md` - what the legacy code did, its defects, and where each piece went.
- `docs/ANALYSIS_GUIDE.md` - step-by-step plan for the real data, and what is still missing.
