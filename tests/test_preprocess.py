import numpy as np
import pytest

from conftest import write_pysight_store
from nv4d.io import PysightRecording
from nv4d.preprocess import anscombe, axial_gain, collapse_time


def test_collapse_time_sums_recordings(tmp_path, rng):
    movies = [rng.poisson(2.0, size=(3, 4, 5, 6)).astype(np.uint8) for _ in range(3)]
    recordings = [
        PysightRecording(write_pysight_store(tmp_path / f"r{i}.zarr", m))
        for i, m in enumerate(movies)
    ]
    np.testing.assert_array_equal(collapse_time(recordings), sum(m.sum(axis=0) for m in movies))


def test_collapse_time_rejects_mismatched_shapes(tmp_path, rng):
    a = PysightRecording(write_pysight_store(tmp_path / "a.zarr", np.ones((2, 4, 5, 6), np.uint8)))
    b = PysightRecording(write_pysight_store(tmp_path / "b.zarr", np.ones((2, 4, 5, 7), np.uint8)))
    with pytest.raises(ValueError, match="expected"):
        collapse_time([a, b])


def test_axial_gain_flattens_a_smooth_profile(rng):
    profile = 10.0 + 80.0 * np.sin(np.linspace(0.2, 2.9, 40))
    volume = rng.poisson(profile[:, None, None] * np.ones((40, 64, 64)))
    corrected = (volume * axial_gain(volume)[:, None, None]).mean(axis=(1, 2))
    assert corrected.std() / corrected.mean() < 0.01
    assert profile.std() / profile.mean() > 0.2


def test_axial_gain_is_capped_for_empty_slices(rng):
    volume = rng.poisson(20.0, size=(10, 32, 32))
    volume[0] = 0  # a slice outside the axial range of the lens
    gain = axial_gain(volume, smooth_slices=1, max_gain=10.0)
    assert np.isfinite(gain).all()
    assert gain[0] == 10.0
    assert np.allclose(gain[1:], 1.0, atol=0.05)


def test_anscombe_stabilises_poisson_variance(rng):
    for rate in (2.0, 10.0, 100.0):
        assert abs(anscombe(rng.poisson(rate, size=200_000)).std() - 1.0) < 0.05
