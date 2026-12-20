# Audit of the legacy analysis code

Scope: the 47 Python files (about 14,400 lines) in `liorgolgher/Signal_processing_phd`, the root
folder of `PBLab/lior` (176 Python and 15 MATLAB files, searched for data references and earlier
attempts rather than read line by line; its subfolders were skipped), and the
commits by Lior Golgher in `PBLab/python-pysight`, `PBLab/dff-calc`, `PBLab/CVM` and
`PBLab/rpysight`. Line numbers refer to `Signal_processing_phd` as committed on 2024-07-24.

## What the code did

1. `sum_stacks.py`: sum the PySight `Summed Stack` of many files into a time-collapsed volume and
   derive a reciprocal axial intensity profile.
2. FIJI, by hand: draw one rectangle per vessel segment or soma on the collapsed volume and
   export the overlay list.
3. `dynamics_milker*.py`: sum the photons of each box over time, giving neuronal traces;
   `df_f_calculation.py` (from `PBLab/dff-calc`) turns them into dF/F.
4. `radon_dynamics_milker.py` and descendants: low-pass each box at 1 Hz, Radon-transform every
   frame at the vessel angle, and take the width above a fixed threshold as the diameter.
5. `plot_neurovascular_traces.py`, `neurovascular_coherences.py`, `varx_*.py`: correlations,
   coherence and a vector-autoregression model between the two sets of traces.
6. Automated segmentation attempts: Otsu or percentile masks passed to VascularGraph
   (`*graph_cylinder_mapping*.py`), an unsupervised network (`data_io.py`, `main_test.py`), and
   CaImAn for 3D motion correction.

## Defects that affect results

| Where | Defect | Consequence |
|---|---|---|
| `radon_dynamics_milker.py:219`, `cylinder_dynamics_milker.py:242` | `num_features = 2 # TEMPORARY!!!` left in | only the first two boxes are analysed |
| `radon_dynamics_milker.py:301-302` | the vessel angle is computed from the image, not from its Radon transform (flagged "PROBABLY WRONG" in the source) | wrong projection angle |
| `cylinder_dynamics_milker.py` versus the other copies | `find_vascular_angle` takes the angle of minimal variation in one copy and maximal in the others | the two pipelines disagree on orientation |
| every `milkman` | reads the global `coordinate_array`, ignoring its `coor_array` argument | works only by accident of module state; breaks under multiprocessing with a different array |
| every Radon width estimate | fixed threshold from the time-averaged profile | brightness changes read as diameter changes (r = 0.94 with brightness in `benchmarks/diameter_legacy_vs_model.py`); widths quantised to whole pixels; no error bars |
| `psf_estimator.py:306` | axial diameters multiplied by `464/417`, marked "TEMPORARY WORKAROUND ... REMOVE ME LATER" | a session-specific scale hard-coded into a general script |
| `df_f_calculation.py` defaults | baseline is a running minimum over 2 s | transients longer than about 2 s are attenuated (more than two-fold for a 3 s decay in `tests/test_traces_coupling.py`) |
| `plot_neurovascular_traces.py:163-168` | `scipy.signal.correlate` on diameters in um that are neither mean-subtracted nor normalised | the "correlation" is dominated by mean diameter, and has no significance test |
| `sum_stacks.py:46-51` | reciprocal axial profile without a cap | nearly empty slices get arbitrarily large weights |

## Dead or broken code

- `psf_estimator_stub2.py` does not parse (`r'D:\Downloads\'`, line 337).
- `fwhm_radon.py:85-103`: `gaussian_fit` calls `curve_fit`, which is never imported, and returns
  the undefined name `p_opt`.
- `sum_stacks.py:70-85`: `h5_get_stacks` fills an array and returns nothing.
- `numba_me` and `gimme_zarr_contents` survive as commented-out blocks in 11 files.
- Whole-file copies kept as backups: `backup_working_preliminary_version_of_cylinder_dynamics_milker.py`,
  `validate_volumetric_imaging_backup.py`, `angiome_graph_cylinder_mapping_old.py`,
  `dont_use_this_fwhm_radon.py`, `psf_estimator_stub.py`.

## Duplication

Number of files in `Signal_processing_phd` that define the same function: `save_dataset` 28,
`h5_save_dataset` 20, `sanitize_coordinate_array` 14, `milkman` 13, `fiji_voi_reader` 12,
`calc_vascular_diameter` 12, `thresholded_radon_profiler` 12, `milk_many_files` 12,
`find_vascular_angle` 11, `calc_global_radon_threshold` 10, `rescale_coordinates` 9,
`dynamic_fwhm_calc` 8. The copies have drifted apart (see the angle criterion above), so it is
no longer clear which variant produced which published figure.

## Naming and structure

- Paths, file names, frame rates and pixel sizes are edited in the source for every run; the
  commented-out alternatives are the only record of what was analysed (hence `DATASETS.md`).
- Scripts stop for `input()` to ask for the number of lines and the pixel size.
- Most scripts run at import time, without a `__main__` guard, so nothing can be imported or
  unit-tested; `test_radon_dynamics_milker_2.py` and `ttest_radon_dynamics_milker.py` are
  simulations, not tests.
- Names do not describe behaviour: `milkman`, `jaculator`, `holy_moly`, `side_dish`, `rap`,
  `parallel_its_ass`, and files distinguished only by `_2`, `_stub`, `_old` or a server name
  (`cortex_rdm.py`, `dynamics_milker_power8.py`).
- One detail worth a decision: the VOI readers subtract 1 from FIJI's X and Y. ImageJ rectangle
  bounds are zero-based as far as I know (confidence about 80%), only slice numbers start at 1,
  which would make the legacy boxes one pixel off. `nv4d.io` treats X and Y as zero-based.

## Where each piece went

| Legacy | Replacement in `nv4d` |
|---|---|
| `sum_stacks.py`, `norm_stack_intensity` | `preprocess.collapse_time`, `preprocess.axial_gain` |
| `fiji_voi_reader`, `rescale_coordinates`, `sanitize_coordinate_array` | `io.read_fiji_boxes`, `io.rescale_boxes`, `io.box_slices` |
| manual boxes, Otsu masks, VascularGraph scripts | `vessels.segment_vessels`, `graph.build_graph`, `graph.label_segments` |
| `dynamics_milker*.py` | `traces.box_traces` |
| `df_f_calculation.py` | `traces.dff` |
| `radon_dynamics_milker.py` and its eight descendants | `diameter.build_sampler`, `diameter.fit_diameter`, `diameter.segment_kymograph` |
| `plot_neurovascular_traces.py`, `varx_*.py` | `coupling.lagged_correlation`, `coupling.response_kernel` |

Not yet replaced: automated neuron segmentation, motion correction, diameters of penetrating
vessels, axial PSF estimation (`psf_estimator.py`), coherence spectra, and the figure scripts.
