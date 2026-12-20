"""Relating neuronal activity to vascular dynamics: lagged correlation and response kernels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _standardise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    return x / x.std()


def _circular_correlation(x: np.ndarray, y: np.ndarray, max_lag: int) -> np.ndarray:
    """Correlation of ``x(t)`` with ``y(t + lag)`` for lags ``-max_lag..max_lag`` (circular)."""
    spectrum = np.conj(np.fft.rfft(x)) * np.fft.rfft(y)
    full = np.fft.irfft(spectrum, n=len(x)) / len(x)
    return np.concatenate([full[-max_lag:], full[: max_lag + 1]])


@dataclass(frozen=True)
class LaggedCorrelation:
    lags_s: np.ndarray
    correlation: np.ndarray
    peak_lag_s: float  # positive: y follows x
    peak_correlation: float
    p_value: float  # probability of a peak this large anywhere in the lag window by chance


def lagged_correlation(
    x: np.ndarray,
    y: np.ndarray,
    rate_hz: float,
    max_lag_s: float = 10.0,
    n_surrogates: int = 500,
    seed: int = 0,
) -> LaggedCorrelation:
    """Normalised cross-correlation with a surrogate-based significance test.

    Slow, smooth signals (vasomotion, calcium) correlate strongly by chance, so a raw
    correlation coefficient means little. The null distribution is built from phase-randomised
    copies of ``x``, which keep its power spectrum (hence its autocorrelation) but destroy any
    relation to ``y``. The test statistic is the largest absolute correlation over the whole
    lag window, which accounts for having searched over lags.
    """
    x, y = _standardise(x), _standardise(y)
    max_lag = int(round(max_lag_s * rate_hz))
    observed = _circular_correlation(x, y, max_lag)
    peak = int(np.argmax(np.abs(observed)))

    rng = np.random.default_rng(seed)
    spectrum = np.fft.rfft(x)
    exceed = 0
    for _ in range(n_surrogates):
        phases = np.exp(2j * np.pi * rng.random(len(spectrum)))
        phases[0] = 1.0
        surrogate = _standardise(np.fft.irfft(spectrum * phases, n=len(x)))
        exceed += np.abs(_circular_correlation(surrogate, y, max_lag)).max() >= abs(observed[peak])
    lags = np.arange(-max_lag, max_lag + 1) / rate_hz
    return LaggedCorrelation(
        lags, observed, float(lags[peak]), float(observed[peak]), (1 + exceed) / (1 + n_surrogates)
    )


@dataclass(frozen=True)
class ResponseKernel:
    lags_s: np.ndarray
    kernel: np.ndarray  # response of y per unit of x, per sample
    ridge: float  # selected smoothness penalty, relative to the number of samples
    cv_r2: float  # variance of held-out y explained (blocked cross-validation)


def response_kernel(
    x: np.ndarray,
    y: np.ndarray,
    rate_hz: float,
    lag_window_s: tuple[float, float] = (-2.0, 15.0),
    ridges: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0),
    n_folds: int = 5,
) -> ResponseKernel:
    """Estimate the kernel ``h`` in ``y(t) = sum_k h(k) x(t - k) + noise`` (e.g. a haemodynamic
    response function from a calcium trace to a vessel diameter).

    A finite-impulse-response model with a second-difference (smoothness) penalty: no shape is
    assumed, unlike a canonical gamma function. Negative lags are included so that an
    acausal-looking kernel can flag a common drive or a wrong alignment. The penalty is chosen
    by cross-validation over contiguous blocks, because shuffled folds leak through the
    autocorrelation of both signals and make any kernel look predictive. ``ridges`` are
    relative to the number of samples, so the same grid suits recordings of any length.
    """
    x, y = _standardise(x), _standardise(y)
    lags = np.arange(
        int(round(lag_window_s[0] * rate_hz)), int(round(lag_window_s[1] * rate_hz)) + 1
    )
    design = np.stack([np.roll(x, lag) for lag in lags], axis=1)
    edge = int(np.abs(lags).max())
    design, target = design[edge:-edge], y[edge:-edge]
    second_difference = np.diff(np.eye(len(lags)), n=2, axis=0)
    penalty = second_difference.T @ second_difference

    def solve(rows: np.ndarray, ridge: float) -> np.ndarray:
        a = design[rows]
        regulariser = ridge * len(rows) * penalty + 1e-9 * np.eye(len(lags))
        return np.linalg.solve(a.T @ a + regulariser, a.T @ target[rows])

    folds = np.array_split(np.arange(len(target)), n_folds)
    scores = []
    for ridge in ridges:
        residual = 0.0
        for fold in folds:
            train = np.setdiff1d(np.arange(len(target)), fold)
            residual += np.sum((target[fold] - design[fold] @ solve(train, ridge)) ** 2)
        scores.append(1.0 - residual / np.sum((target - target.mean()) ** 2))
    best = int(np.argmax(scores))
    kernel = solve(np.arange(len(target)), ridges[best])
    return ResponseKernel(lags / rate_hz, kernel, ridges[best], float(scores[best]))
