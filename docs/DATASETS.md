# Dataset inventory recovered from the legacy code

Every name below was read from path and file-name strings (most of them commented out) in
[`liorgolgher/Signal_processing_phd`](https://github.com/liorgolgher/Signal_processing_phd) and in
the root folder of `PBLab/lior`. Nothing here was checked against the lab storage, so treat it as a
list of what to look for, not of what exists. `???`, `*` and `[0-9]` are the wildcards used in the
scripts; three-digit numbers are the PySight file indices that the scripts mention explicitly.

Storage roots seen in the code: `/data/Lior/lst/` (also mounted as
`/state/partition1/home/pblab/data/Lior/` and `/export/home/pblab/data/Lior/`), `/pblab/pblab/Lior/`
and `/mnt/pblabfs/pblab/Lior/`.

Confidence that a file belongs to the session it is listed under: **high** when a script pairs the
folder and the file name directly, **medium** when they sit in adjacent commented lines, **low**
when only the naming style suggests it.

## What to ask for first

| Priority | Session | Why |
|---|---|---|
| 1 | `2020/2020_03_04/` (whole folder, including `seg4/` and the raw `.lst` files) | The vascular-only candidate for the first segmentation run; 443 manual vessel boxes already exist for it |
| 2 | `2020/2020_01_13/` | Neurons and vessels in one channel, TAG-on and TAG-off recordings of the same field, two manual VOI sets |
| 3 | `tt/2021_02_01/` | Longest neurovascular recording (1850 s files), manual VOIs, and DeepLabCut behaviour |
| 4 | `2020/2020_02_03/FOV1/` | Large neuronal field at 1x zoom with manual VOIs |
| 5 | Directory listings only of `2020/2020_01_01`, `2020_02_10`, `2020_03_30`, `tt/2020_11_30`, `tt/2021_02_02`, `tt/2021_02_03` | Their contents are only partly known from the code |

For every session ask for (a) the PySight `.zarr` outputs, (b) the raw multiscaler `.lst` files and
the PySight `.toml`/config used, if they survive, (c) everything whose name contains `summed_bc`,
`Overlay`, `RoiSet`, `ROI_set`, `_rap`, or `reciprocal`, and (d) any acquisition notes with zoom,
field of view and TAG-lens settings.

## 2020_03_04 - endothelial GCaMP6s mouse, vascular only (confidence it is the "pristine vascular" session: about 75%)

Folder `/data/Lior/lst/2020/2020_03_04/`, working subfolder `seg4/`.

| File or pattern | Role | Confidence |
|---|---|---|
| `TLP2_189k62p_Tie1GCaMP6s_mouse_3p5x_zoom_512l_1slow_FOV2_new_40um_deep_???.zarr` (151, 180, 185 named) | TAG-on volumetric recordings | high |
| `TLP2_189k62p_Tie1GCaMP6s_mouse_3p5x_zoom_512l_1slow_FOV2_new_TAG_OFF_some_depth_2??.zarr` | planar controls, same field | medium |
| `TLP2_189k62p_Tie1GCaMP6s_mouse_3p5x_zoom_2048l_1slow_-40um_026.zarr` | high-resolution structural volume | high |
| `*pollen*.lst`, `*mouse*512l*.lst`, `*mouse*1024l*.lst`, `*mouse*2048l*.lst` | raw list files, batch-parsed by `stromboli_ps_runner.py` | high |
| `180_reciprocal_intensity_profile.npy` | axial intensity correction for file 180 | high |
| `TLP2_189k62p_Tie1GCaMP6s_mouse_3p5x_zoom_512l_1slow_FOV2_new_40u_summed_bc_m_deep_185_summed_bc_long_rs_512x512x417_3d_median2x2x2_proper_voxel_size_definition.tiff` | time-collapsed reference volume on which the vessel boxes were drawn | high |
| same stem with `_rs_512x512x417_3d_median2x2x2.tif`, `_rs_512x512x417_3d_sqrt_of_exp.tif`, `_rs_256x256x208_4th_degree.tif`, `_rs_256x256x208_sqrt_of_4th_power.tif`, `_rs_179x179x146.tif` | contrast variants prepared for the earlier segmentation attempts | high |
| `Overlay_Elements_of_TLP2_189k62p_Tie1GCaMP6s_mouse_3p5x_zoom_512l_1slow_FOV2_new_40u_summed_bc_m_deep_185_summed_bc_long_rs_512x512x417_3d_median2x2x2_proper_voxel_size_definition.csv` | manual vessel boxes (CSV form) | high |
| `0140-0579-1905_2048x2048x512_long_185_single_penetrating_artery_200_slices_across.csv` | one penetrating artery, used by `qpa_dynamics_milker.py` | high |

Already in hand, in `PBLab/lior`: `RoiSet_2020_03_04_sorted.zip` (443 rectangular ROIs, slices
18-394, on a 512 x 512 grid) and `connected_vascular_segments.txt` (which ROIs belong to the same
vessel). Calibration noted in the code: 550 um across 512 pixels; the factor `464/417` in
`psf_estimator.py` suggests 464 um across the 417 resampled slices (medium confidence).

Why this session: Tie1 is an endothelial promoter and the 2019 file names in the same scripts
describe a "GCaMP6s endothelial mouse", so the channel should hold no neurons; it is dated March
2020; and it is the only 2020 session for which a dense manual vessel annotation exists. The second candidate is the Alexa 680 recording
listed under "Undated" below.

## 2020_01_13 - Thy-GCaMP7 + FITC, 930 nm, 3.5x zoom, FOV1

Folder `/data/Lior/lst/2020/2020_01_13/`; subfolders `ttz/` (dF/F outputs `T*_dff.zarr`), `vvp/`,
`outdated_tz/`, `0p3/`, `binary_mask/`. Control copies in `/pblab/pblab/Lior/control/`.
Calibration in the code: 543 um across 2048 columns, 30.04 volumes per second.

All names start with `TLP1_Thy2_GCaMP7_FITC_mouse_930nm_`:

| Remainder of the name | Role | Confidence |
|---|---|---|
| `512l_1slow_3p5x_zoom_+100um_height_FOV1_???.zarr` (034, 035, 036, 038, 039) | TAG-on recordings, 512 lines | high |
| `1024l_1slow_3p5x_zoom_+100um_height_FOV1_NNN.zarr` (061, 062, 159; no wildcard in the scripts) | 1024 lines; 062 is the reference for both VOI sets | high |
| `256l_1slow_3p5x_zoom_+100um_height_FOV1_169.zarr` | 256 lines | high |
| `256l_0p5slow_3p5x_zoom_+100um_height_max_power_FOV1_*.zarr` (25?, 257) | 256 lines, maximal power | high |
| `256l_1slow_3p5x_zoom_+100um_height_max_power_FOV1_VISIBLE_NEURONS_326.zarr` (and 327) | neuronal reference | high |
| `512l_1slow_3p5x_zoom_+200um_height_FOV1_???.zarr` | TAG-on, 200 um higher | high |
| `512l_1slow_3p5x_zoom_+200um_height_FOV1_TAG_OFF_SYNC_ON_+20um_deep_comparable_to_200um_???.zarr` (096, 099, 102, 108) | planar controls for the TAG-on/off validation | high |
| `1024l_1slow_3p5x_zoom_+300um_height_FOV1_069*.zarr`, `256l_1slow_1p5x_zoom_+100um_height_FOV1*.zarr`, `256l_1slow_3p5x_zoom_+50um_height_FOV1_*.zarr`, `256l_1slow_7x_zoom_+50um_height_minimal_power_FOV1*.zarr`, `2048l_1slow_2x_zoom_50um_height_minimal_power_FOV1_VISIBLE_NEURONS_*.zarr` | other zooms and depths | medium |
| `256l_0p5slow_3p5x_zoom_+100um_height_max_powe_summed_bc_r_FOV1_257_rap.zarr` | reciprocal axial profile used by most scripts | high |

Manual labels and derived volumes:

- `Overlay Elements of TLP1_Thy2_GCaMP7_FITC_mouse_930nm_1024l_1slow_3p5x_zoom_+100um_heigh_summed_bc_t_FOV1_062_summed_bc_top256_slices_rs2048x2048_bc_3d_gauss_3x3x4.csv` (vessels)
- `..._FOV1_062_summed_bc_top256_slices_rs2048x2048_bc_RoiSet_branching_vessels_only.csv`
- `TLP1_Thy2_GCaMP7_FITC_mouse_930nm_256l_1slow_3p5x_zoom_+100um_height_max_power_FOV1_VISIBLE_N_summed_bc_EURONS_327_summed_bc_rs_2048x2048_3d_gauss_3x3x1_squared_Overlay_Elements.csv` (neurons) and its `_CONTROL_SET.csv`
- `TLP1_Thy2_GCaMP7_FITC_mouse_930nm_256l_0p5slow_3p5x_zoom_+100um_height_max_powe_summed_bc_r_FOV1_257_summed_bc_rs_2048x2048x512_squared_Overlay Elements.csv`
- `ref_2020_01_13.tif`, `ref_2020_01_13_206_to_305_slices.tif`, `ref_2020_01_13_512x512x150_binary_otsu.tif`
- `2020_01_13_vascular_segments_cropped_2048x512x180.tif`, `mygraph_2020_01_13_512x512x180.pajek`, `2020_13_01_512x2048x120_graph.pajek`
- `txyz_30vps_4D_dataset.zarr` / `.HDF5` / `_mc.zarr` (the volume prepared for 3D motion correction in CaImAn)

## 2021_02_01 - neurons, vessels and behaviour (rPySight era)

Folder `/data/Lior/lst/tt/2021_02_01/`. Calibration in the code: about 500 um across 512 pixels
(3x zoom), 30.02 volumes per second, vascular signal in channel 2.

- `2021_02_01_18_45_51_mouse_flipped_channels__1_FOV3_6100um_deep_512l_3x_mag_1850_sec_acq_with_FLIM_4Mcps_laser_pulses_with_TAG_000NN.zarr` (patterns `000[0-6][0-9]`, `0000[4-8]`, `03[1-6]`; files 00002, 00004, 00005 and 00031 are named)
- `2021_02_01_19_19_39_..._with_TAG_00053_summed_bc.zarr` (reference volume and axial profiles)
- `Overlay_Elements_of_2021_02_01_19_19_39_..._00053_summed_bc_improved_vascular_contrast_equalized.csv` (vessels) and `2021_02_01_19_19_39_..._00053_summed_bc_ROI_set.csv` (neurons)
- `..._00053_summed_bc_improved_vascular_contrast_FOR_ANGULAR_EXTRACTION.tif`, `..._equalized.tif`
- `mouse1_fov3-02012021184548-0001DLC_resnet_50_volumetricFeb22shuffle1_171500.h5` (DeepLabCut paw and snout tracking)
- `2021_02_01_depth_labelled_psfs/2021_02_01_depth_labelled_psf.csv`
- `stromboli/2021_02_01_20_08_10_mouse_flipped_channels_z_stack_1_FOV3_5700um_deep_512l_3x_mag_18500_sec_acq_with_FLIM_4Mcps_laser_pulses_OFF_TAG_0*.zarr` (structural z-stack, TAG off)

## 2020_02_03 - GCaMP7, 1x zoom, neurons

Folder `/data/Lior/lst/2020/2020_02_03/FOV1/` and `FOV1/power8_cooked/`.

- `TLP1_189k62p_GCaMP7_mouse_FOV1_1x_zoom_512l_0p75slow_calibrated_0um_depth???.zarr` (055, 201, 235 named)
- `power8_cooked/TLP1_189k62p_GCaMP7_mouse_FOV1_1x_zoom_512l_0p75slow_calibrated_0u_summed_bc_m_depth291.zarr`
- `Overlay_Elements_297.csv`; reference grid of 1536 lines
- `TLP1_189k62p_GCaMP7_mouse_FOV1_1x_zoom_2048l_0p75slow_calibrated_0u_summed_bc_m_depth753_summed_bc.hdf5`

## Sessions known only in part

| Session | What the code shows | Confidence |
|---|---|---|
| `2020/2020_01_01/` | `TLP188k62p_925nm_GCaMP6s_WFA_1p5x_zoom_512l_0p5slow_FOV1_-100um_depth_*.zarr`, `TLP187k62p_925nm_pollen_1x_zoom_1024l_1slo*.zarr` | medium |
| `2020/2020_02_10/` | `TLP2_189k62p_pollen_1x_zoom_512l_1slow_200um_deeper_0*.zarr` | medium |
| `2020/2020_03_30/` | folder name only | - |
| `tt/2020_11_30/` | `hp/2020_11_30_11_50_50_alignment_1_FOV1_0um_deep_512l_1x_mag_40_sec_acq_with_FLIM_4Mcps_laser_pulses_with_TAG_?.zarr`, `1x_zoom/2020_11_30_16_48_17_GCaMP6_mouse_2_FOV1_0um_deep_512l_1x_mag_600_sec_acq_with_FLIM_4Mcps_laser_pulses_with_TAG_?.zarr`, `mouse1_thy1gcamp6f/FOV1_misaligned_mouse/` | high |
| `tt/2021_02_02/` | `*13_14_13*[0-9].zarr`, `2021_02_02_13_14_13_mouse__2_FOV1_-125um_deep_512l_3x_mag_3650_sec_acq_with_FLIM_4Mcps_laser_pulses_with_TAG_neurons_only_00007_summed_bc.zarr` | high |
| `tt/2021_02_03/` | `*13_41*[0-9].zarr` | high |
| `2020_11_23` (local copy) | pollen and FLIM test dumps (`512l_1x_mag_45_sec_acq_pollen_no_FLIM_16_04_02_*.zarr` and similar) | high |

## Undated recordings named in 2020 scripts

- `TLP2_189k62p_1250nm_Alexa680_mouse_2048l_1slow_1p75x_zoom_FOV1_150um_higher_013*.zarr` - a
  vascular dye excited at 1250 nm, so also vascular only. It shares the `TLP2_189k62p` prefix of
  the 2020_03_04 files and sits next to the `2020_03_30` folder line in `var_stacks.py` (low
  confidence on the date).
- `TLP2_189k62p_Texas_Red_GCaMP7_mouse_3p5zoom_1slow_512l_100_short_sweeps_setup01*.zarr`
- `TLP2_187k62p_pollen_1x_zoom_512l_1slow_???.zarr`
- Analogue TAG tests: `Analog_TAG_P1P2T_GCaMP7_mouse_2x_zoom_*_no_avg_00001.tif`,
  `P1_P2_analogTAG_fixed_sample_189k_62p_1x_zoom_43p9ns_dwell_time_-300um_deep_FOV3_WITH_3_SAVED_CHANNELS_0000[2-5].tif`
