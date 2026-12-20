import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import gaussian_filter1d

from conftest import write_pysight_store
from nv4d.coupling import lagged_correlation, response_kernel
from nv4d.io import PysightRecording
from nv4d.traces import baseline, box_traces, dff

RATE_HZ = 5.0


def _response(rng, n=6000, noise=0.5):
    """A smooth driver, a gamma-like kernel peaking at 2 s, and the noisy response."""
    driver = gaussian_filter1d(rng.normal(size=n), 2.0)
    lags = np.arange(0.0, 15.0, 1.0 / RATE_HZ)
    kernel = (lags / 2.0) ** 2 * np.exp(-lags)
    kernel /= kernel.sum()
    response = np.convolve(driver, kernel)[:n]
    return driver, lags, kernel, response + noise * response.std() * rng.normal(size=n)


def test_box_traces_match_direct_sums(tmp_path, rng):
    movie = rng.poisson(1.0, size=(40, 8, 12, 16)).astype(np.uint8)
    recording = PysightRecording(write_pysight_store(tmp_path / "r.zarr", movie))
    boxes = pd.DataFrame(
        {"name": ["a", "b"], "z": [3, 7], "y0": [2, 0], "y1": [6, 12], "x0": [1, 8], "x1": [5, 16]}
    )
    traces = box_traces(recording, boxes, z_half_width=2, frames_per_chunk=7)
    np.testing.assert_array_equal(traces[:, 0], movie[:, 1:6, 2:6, 1:5].sum(axis=(1, 2, 3)))
    np.testing.assert_array_equal(traces[:, 1], movie[:, 5:8, 0:12, 8:16].sum(axis=(1, 2, 3)))
    gain = np.linspace(1.0, 2.0, 8)
    weighted = box_traces(recording, boxes, z_half_width=2, gain=gain)
    expected = np.einsum("tzyx,z->t", movie[:, 1:6, 2:6, 1:5], gain[1:6])
    np.testing.assert_allclose(weighted[:, 0], expected)


def test_dff_recovers_transients_on_a_drifting_baseline(rng):
    rate, n = 30.0, 9000
    t = np.arange(n) / rate
    f0 = 40.0 * np.exp(-t / 400.0)  # bleaching
    transients = np.zeros(n)
    for onset in (40, 95, 150, 205, 260):
        later = t >= onset
        transients[later] += 0.8 * np.exp(-(t[later] - onset) / 3.0)  # multi-second decay
    counts = rng.poisson(f0 * (1 + transients)).astype(float)
    truth = gaussian_filter1d(transients, rate * 0.5)
    estimate = gaussian_filter1d(dff(counts[:, None], rate)[:, 0], rate * 0.5)
    assert np.corrcoef(estimate, truth)[0, 1] > 0.95
    window = slice(int(rate * 40.5), int(rate * 44))
    assert estimate[window].mean() == pytest.approx(truth[window].mean(), rel=0.15)
    # a 2 s running minimum, as in the legacy dF/F defaults, rides up multi-second transients
    short = gaussian_filter1d(dff(counts[:, None], rate, window_s=2.0)[:, 0], rate * 0.5)
    assert short[window].mean() < 0.5 * truth[window].mean()


def test_baseline_follows_slow_drift_to_both_ends(rng):
    rate, n = 30.0, 18000
    t = np.arange(n) / rate
    drift = 40.0 * np.exp(-t / 300.0) + 5.0 * np.sin(2 * np.pi * t / 1200.0)
    trace = drift + rng.normal(scale=0.5, size=n)
    error = baseline(trace[:, None], rate)[:, 0] - drift
    assert np.abs(error).max() < 1.0
    assert np.abs(error[: int(30 * rate)]).max() < 1.0  # no lag behind the initial bleaching


def test_baseline_offset_keeps_dff_finite():
    trace = np.zeros((300, 1))
    trace[100:110] = 3.0
    assert np.isfinite(dff(trace, 30.0, window_s=5.0, baseline_offset=0.05)).all()


def test_lag_is_recovered_and_significant(rng):
    driver, lags, kernel, response = _response(rng)
    result = lagged_correlation(driver, response, RATE_HZ, n_surrogates=200)
    assert result.peak_lag_s == pytest.approx(lags[kernel.argmax()], abs=0.6)
    assert result.peak_correlation > 0.5
    assert result.p_value < 0.01
    assert lagged_correlation(response, driver, RATE_HZ, n_surrogates=20).peak_lag_s < 0


def test_unrelated_smooth_signals_are_not_significant(rng):
    """Slow signals show sizeable correlations by chance; the surrogate test must not be fooled."""
    p_values = []
    for _ in range(20):
        a = gaussian_filter1d(rng.normal(size=3000), 25.0)
        b = gaussian_filter1d(rng.normal(size=3000), 25.0)
        p_values.append(lagged_correlation(a, b, RATE_HZ, n_surrogates=100, seed=1).p_value)
    assert np.mean(np.array(p_values) < 0.05) <= 0.2
    assert np.median(p_values) > 0.2


def test_response_kernel_is_recovered(rng):
    driver, lags, kernel, response = _response(rng)
    result = response_kernel(driver, response, RATE_HZ)
    truth = np.interp(result.lags_s, lags, kernel, left=0.0, right=0.0)
    assert np.corrcoef(result.kernel, truth)[0, 1] > 0.97
    assert result.lags_s[result.kernel.argmax()] == pytest.approx(2.0, abs=0.4)
    assert result.cv_r2 == pytest.approx(1 / (1 + 0.5**2), abs=0.05)
    assert np.abs(result.kernel[result.lags_s < -0.5]).max() < 0.15 * result.kernel.max()


def test_response_kernel_of_unrelated_signals_explains_nothing(rng):
    driver, _, _, response = _response(rng)
    other = gaussian_filter1d(rng.normal(size=len(driver)), 2.0)
    assert response_kernel(other, response, RATE_HZ).cv_r2 < 0.02
