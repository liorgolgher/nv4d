# Working through the old datasets

The order follows the dependencies: nothing downstream can be trusted before the step above it
has been checked by eye on real data. Each step names what to run, what to look at, and what
would make us stop and change the method. Steps 1-3 are implemented and tested on phantoms;
steps 4-7 are implemented in part; what is missing is listed at the end.

## 0. Get the data and its calibration

Ask for the sessions in `DATASETS.md`, starting with `2020_03_04`. For each session we need three
numbers that the code cannot recover: the lateral field of view (um), the axial range of the TAG
lens (um), and the volume rate. Known so far, from comments in the legacy scripts:

| Session | Lateral | Axial | Volume rate |
|---|---|---|---|
| 2020_01_13 | 543 um across 2048 columns | unknown | 30.04 Hz |
| 2020_03_04 | 550 um across 512 pixels | probably 464 um across 417 resampled slices | unknown |
| 2021_02_01 | about 500 um across 512 pixels | unknown | 30.02 Hz |

Is the z axis of the PySight output linear in depth or in TAG phase? If it is linear in phase the
slices are not equidistant, and the volume must be resampled before any 3D geometry is measured.
This is the first thing to settle.

## 1. Look at what is on disk

```
nv4d inspect /path/to/session/*.zarr
```

Prints channels, shapes and photons per volume for every recording. Photons per volume decides
how far the data can be pushed: the diameter fit needs a few hundred photons per vessel segment
per time bin, so this number sets the usable time resolution.

## 2. Build the time-collapsed volume

```
nv4d collapse /path/to/session/*FOV2_new_40um_deep_*.zarr -o summed.tif --spacing DZ DY DX
```

Open `summed.tif` in FIJI next to the old `..._summed_bc_...` reference. They should show the
same vessels. If the new one is blurrier, the recordings moved relative to each other and
registration has to come before everything else (see "Missing").

## 3. Segment the vessels (first milestone)

```
nv4d segment-vessels summed.tif -o seg --spacing DZ DY DX \
     --scales 1.5 3 6 --z-elongation 1 \
     --manual-boxes RoiSet_2020_03_04_sorted.zip --boxes-shape 417 512 512
```

Expect about 3 s per million voxels on two cores and about 45 bytes of memory per voxel (roughly
5 GB for a 417 x 512 x 512 volume).

Outputs: `segments.tif` (one integer label per vessel segment), `segments.csv` (length, radius,
depth, angle to the optical axis), `centrelines.npz`, three `overlay_max_along_*.png`, and
`manual_box_recall.csv`.

What to check, in this order:

1. **Overlays.** Outlines should hug the vessels. Outlines in empty tissue mean the threshold is
   too low (raise `--noise-factor`); vessels without outlines mean it is too high or the scales
   do not cover their radius.
2. **Recall against your 443 manual boxes.** The command prints the fraction of boxes that
   contain a segmented vessel. I would treat less than about 90% as a failure of the method on
   this data, not as something to tune away. `manual_box_recall.csv` lists the missed boxes, and
   their depths will say whether the misses are deep (signal-limited) or everywhere.
3. **`connected_vascular_segments.txt`.** Boxes you marked as one vessel (e.g. 60, 22, 75) should
   map to one `segment_id` or to segments that share a node. This tests the graph, not the mask.
4. **Axial behaviour.** In `overlay_max_along_y.png` vessels will look stretched along z by the
   axial PSF. If neighbouring vessels fuse along z, raise `--z-elongation` towards the ratio of
   axial to lateral PSF width.
5. **Wall or lumen?** If the 2020_03_04 mouse had no plasma dye, the fluorescence sits in the
   endothelium and large vessels are hollow tubes. The detector still responds to them at scales
   comparable to their radius, but the half-maximum trimming may keep only the wall; the overlays
   will show this as double outlines.

Parameters and what they mean physically:

| Flag | Meaning | Starting value |
|---|---|---|
| `--scales` | Gaussian scales in um; a vessel of radius R responds best near R / sqrt(2) | `1.5 3 6` covers radii of about 2-9 um |
| `--z-elongation` | stretch of the filter along z | 1; try 2-4 with a long axial PSF |
| `--noise-factor` | detection threshold in robust standard deviations of the background response | 8; phantoms tolerate 6-12 |
| `--min-volume` | smallest connected component kept, um^3 | 500 |
| `--prune` | shortest branch, loop or link kept, um | 10 |

If the classical filter fails on real data, the fallback is a pretrained 3D vessel network run on
the same volume, with `segments.tif` replaced by its output and everything downstream unchanged:
[vesselFM](https://arxiv.org/abs/2411.17386) (zero-shot 3D vessel segmentation, CVPR 2025) is the
first candidate, and [Rozak et al., eLife 2025](https://elifesciences.org/reviewed-preprints/95525v3)
describe a full two-photon pipeline of this kind. Both need a GPU.

## 4. Diameter dynamics per segment

```python
from nv4d.io import PysightRecording
from nv4d.diameter import segment_kymograph, bin_frames, fit_diameter

kymograph, sampler = segment_kymograph(recording, graph, segment_id)
fit = fit_diameter(bin_frames(kymograph, frames_per_bin=15), sampler, psf_sigma_um=...)
```

Check `fit.reduced_chi2` first: values near 1 mean the blurred-cylinder model describes the
profile; values well above 1 mean it does not (a vessel wall labelled instead of the lumen, as
may be the case in the endothelial GCaMP mouse, would show exactly this and needs a ring model
instead). Then compare `fit.diameter_um` with the legacy Radon traces for the same vessels. They
should agree on slow dilations and disagree wherever brightness changed.

The lateral PSF width has to be supplied. The legacy `psf_estimator.py` estimated it from the
thinnest vessels; we can redo that with the same fit by letting the PSF width vary on the
time-averaged profiles of capillaries.

## 5. Neuronal traces and dF/F

`traces.box_traces` with the manual neuron boxes reproduces the old traces; `traces.dff` replaces
the 2 s running-minimum baseline. Compare old and new dF/F on the 2020_01_13 control boxes
(`..._CONTROL_SET.csv`): empty boxes should give flat traces in both.

## 6. Neurovascular coupling

`coupling.lagged_correlation` for each neuron-vessel pair gives a lag and a p-value that respects
the slowness of both signals; `coupling.response_kernel` estimates the kernel from calcium to
diameter without assuming its shape. With hundreds of pairs, correct the p-values for multiple
comparisons (Benjamini-Hochberg) before interpreting any single pair.

## 7. Behaviour (2021_02_01 only)

The DeepLabCut file gives paw and snout positions, apparently at half the volume rate (the
legacy plotting script pairs every behavioural sample with two volumes). Locomotion drives both
calcium and vasodilation, so coupling estimates should be repeated on rest periods only.

## Missing, in the order I would build it

1. Registration: rigid 3D alignment of time-binned volumes to the collapsed reference. The
   diameter fit already tolerates sideways motion of a vessel, but box traces of somata do not.
2. Diameter of penetrating vessels from their circular cross-section.
3. Automated neuron segmentation. Activity-based methods (local temporal correlation, then
   matrix factorisation) suit sparse photon counts better than shape-based ones; this should be
   tried on 2021_02_02, which is labelled "neurons only".
4. Lateral and axial PSF estimation from capillaries.
5. Coherence spectra with multitaper confidence limits.
