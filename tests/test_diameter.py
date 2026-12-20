import numpy as np
import pytest

from conftest import write_pysight_store
from nv4d.diameter import bin_frames, build_sampler, fit_diameter, segment_kymograph, vessel_profile
from nv4d.graph import build_graph
from nv4d.io import PysightRecording
from nv4d.phantom import draw_tube, make_vessel_movie

PIXEL_UM = (1.06, 0.265)  # 512 lines x 2048 columns over ~543 um, as in the 2020 recordings
RATE_HZ = 30.0


def _binned(values, n_bins, frames_per_bin):
    return values[: n_bins * frames_per_bin].reshape(n_bins, frames_per_bin).mean(axis=1)


def _fit_movie(diameter, brightness, drift=None, counts_per_um=0.4, seed=0, frames_per_bin=6):
    movie, centreline = make_vessel_movie(
        diameter,
        brightness,
        pixel_um=PIXEL_UM,
        centre_drift_um=drift,
        counts_per_um=counts_per_um,
        seed=seed,
    )
    sampler = build_sampler(movie.shape[1:], PIXEL_UM, centreline, half_width_um=9.0, bin_um=0.3)
    kymograph = bin_frames(sampler.kymograph(movie), frames_per_bin)
    return fit_diameter(kymograph, sampler, psf_sigma_um=0.5), len(kymograph)


def test_profile_conserves_the_cross_sectional_area():
    offsets = np.linspace(-20, 20, 4001)
    for radius, sigma in ((1.0, 0.6), (2.5, 0.5), (6.0, 0.3)):
        area = vessel_profile(offsets, radius, sigma).sum() * (offsets[1] - offsets[0])
        assert area == pytest.approx(np.pi * radius**2, rel=2e-3)


def test_profile_tends_to_the_chord_for_a_sharp_psf():
    offsets = np.linspace(-2.0, 2.0, 9)  # away from the wall, where any blur matters
    np.testing.assert_allclose(
        vessel_profile(offsets, 3.0, 0.15), 2 * np.sqrt(9.0 - offsets**2), rtol=1e-2
    )


def test_sampler_counts_every_pixel_near_the_vessel_once(rng):
    centreline = np.array([[12.0, 0.0], [12.0, 25.0]])
    sampler = build_sampler((24, 96), PIXEL_UM, centreline, half_width_um=6.0)
    frame = rng.poisson(2.0, size=(1, 24, 96))
    assert sampler.matrix.sum(axis=0).max() == 1
    assert (
        sampler.kymograph(frame).sum() == frame.reshape(-1)[sampler.matrix.sum(axis=0).A1 > 0].sum()
    )
    assert sampler.offsets_um[np.argmax(sampler.exposure)] == pytest.approx(0.0, abs=6.0)


def test_bin_frames_sums_counts():
    kymograph = np.arange(14.0).reshape(7, 2)
    np.testing.assert_array_equal(bin_frames(kymograph, 3), [[6.0, 9.0], [24.0, 27.0]])


def test_diameter_dynamics_are_recovered_with_calibrated_errors():
    t = np.arange(3000) / RATE_HZ
    truth = 5.0 * (1 + 0.08 * np.sin(2 * np.pi * 0.1 * t))  # 0.1 Hz vasomotion, +-0.4 um
    fit, n = _fit_movie(truth, np.ones_like(t))
    error = fit.diameter_um - _binned(truth, n, 6)
    assert abs(error.mean()) < 0.03
    assert np.sqrt(np.mean(error**2)) < 0.08  # far below the 0.27 x 1.06 um pixel size
    assert np.corrcoef(fit.diameter_um, _binned(truth, n, 6))[0, 1] > 0.97
    assert np.std(error / fit.diameter_se_um) == pytest.approx(1.0, abs=0.2)
    assert fit.reduced_chi2.mean() == pytest.approx(1.0, abs=0.15)


def test_brightness_changes_are_not_mistaken_for_dilation():
    t = np.arange(3000) / RATE_HZ
    brightness = 1 + 0.4 * np.sin(2 * np.pi * 0.05 * t)
    fit, n = _fit_movie(np.full_like(t, 5.0), brightness)
    assert np.std(fit.diameter_um) < 0.08
    assert abs(np.corrcoef(fit.diameter_um, _binned(brightness, n, 6))[0, 1]) < 0.15
    assert np.corrcoef(fit.amplitude, _binned(brightness, n, 6))[0, 1] > 0.98


def test_sideways_motion_is_tracked_instead_of_biasing_the_diameter():
    t = np.arange(3000) / RATE_HZ
    drift = 1.0 * np.sin(2 * np.pi * 0.25 * t)
    fit, n = _fit_movie(np.full_like(t, 5.0), np.ones_like(t), drift=drift)
    assert np.corrcoef(fit.centre_um, _binned(drift, n, 6))[0, 1] > 0.99
    assert abs(fit.diameter_um.mean() - 5.0) < 0.05


def test_errors_grow_as_photons_become_scarce():
    t = np.arange(1500) / RATE_HZ
    truth = np.full_like(t, 5.0)
    bright, _ = _fit_movie(truth, np.ones_like(t), counts_per_um=0.4)
    dim, _ = _fit_movie(truth, np.ones_like(t), counts_per_um=0.05)
    assert np.nanmedian(dim.diameter_se_um) > 2 * np.nanmedian(bright.diameter_se_um)
    assert np.std((dim.diameter_um - 5.0) / dim.diameter_se_um) == pytest.approx(1.0, abs=0.3)


def test_empirical_noise_model_handles_rescaled_data():
    t = np.arange(3000) / RATE_HZ
    truth = 5.0 * (1 + 0.08 * np.sin(2 * np.pi * 0.1 * t))
    movie, centreline = make_vessel_movie(truth, np.ones_like(t), pixel_um=PIXEL_UM)
    sampler = build_sampler(movie.shape[1:], PIXEL_UM, centreline, half_width_um=9.0, bin_um=0.3)
    kymograph = 37.5 * bin_frames(sampler.kymograph(movie), 6)  # arbitrary analogue gain
    fit = fit_diameter(kymograph, sampler, psf_sigma_um=0.5, noise="empirical")
    assert np.corrcoef(fit.diameter_um, _binned(truth, len(kymograph), 6))[0, 1] > 0.97
    with pytest.raises(ValueError, match="noise model"):
        fit_diameter(kymograph, sampler, psf_sigma_um=0.5, noise="gaussian")


def test_segment_kymograph_reads_only_the_segment_from_disk(tmp_path):
    n_frames, shape, spacing = 60, (6, 40, 160), (2.0, 1.06, 0.265)
    truth = np.full(n_frames, 6.0)
    plane, centreline = make_vessel_movie(
        truth,
        np.ones(n_frames),
        shape=shape[1:],
        pixel_um=spacing[1:],
        angle_deg=10.0,
        counts_per_um=1.0,
    )
    movie = np.zeros((n_frames, *shape), np.uint16)
    movie[:, 3] = plane  # all photons in one slice; the reader sums over the z margin
    recording = PysightRecording(write_pysight_store(tmp_path / "rec.zarr", movie))

    mask = np.zeros(shape, bool)
    yy, xx = np.meshgrid(
        np.arange(shape[1]) * spacing[1], np.arange(shape[2]) * spacing[2], indexing="ij"
    )
    tangent = centreline[-1] - centreline[0]
    tangent /= np.linalg.norm(tangent)
    offset = (yy - centreline[100, 0]) * tangent[1] - (xx - centreline[100, 1]) * tangent[0]
    mask[2:5] = np.abs(offset) < 3.0
    graph = build_graph(mask, spacing)
    assert len(graph.segments) == 1

    kymograph, sampler = segment_kymograph(
        recording, graph, 1, half_width_um=8.0, frames_per_chunk=25
    )
    assert kymograph.shape == (n_frames, len(sampler.offsets_um))
    fit = fit_diameter(bin_frames(kymograph, 10), sampler, psf_sigma_um=0.5)
    assert fit.diameter_um.mean() == pytest.approx(6.0, abs=0.15)


def test_penetrating_segments_are_rejected(tmp_path):
    spacing = (1.0, 1.0, 1.0)
    mask = np.zeros((60, 20, 20), bool)
    draw_tube(mask, (5, 10, 10), (55, 10, 10), 3.0, spacing)
    graph = build_graph(mask, spacing)
    recording = PysightRecording(
        write_pysight_store(tmp_path / "r.zarr", np.zeros((2, 60, 20, 20), np.uint8))
    )
    with pytest.raises(ValueError, match="in the image plane"):
        segment_kymograph(recording, graph, 1)
