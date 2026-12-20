"""Diameter dynamics of one vessel: model fit (nv4d) versus the legacy thresholded width.

The legacy estimator is ported from ``radon_dynamics_milker.py``: low-pass every pixel at 1 Hz
(4th-order Butterworth, zero phase), project along the vessel, subtract the minimum of each
projected profile and report the distance between the first and last sample above a fixed
threshold, set once at half the maximum of the time-averaged profile.

Both estimators see the same photons and are compared at the same 2 Hz sampling. Relative
changes are compared, so the legacy estimate is not penalised for its unknown scale factor.

Run with ``python benchmarks/diameter_legacy_vs_model.py``.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt

from nv4d.diameter import bin_frames, build_sampler, fit_diameter
from nv4d.phantom import make_vessel_movie

RATE_HZ = 30.0
PIXEL_UM = (1.06, 0.265)
FRAMES_PER_BIN = 15
N_FRAMES = 6000


def legacy_width(movie: np.ndarray, sampler) -> np.ndarray:
    sos = butter(4, 1.0, "lp", fs=RATE_HZ, output="sos")
    filtered = sosfiltfilt(sos, movie.astype(float), axis=0)
    profiles = sampler.kymograph(filtered) / sampler.exposure
    mean_profile = profiles.mean(axis=0)
    threshold = 0.5 * (mean_profile - mean_profile.min()).max()
    width = np.full(len(profiles), np.nan)
    for t, profile in enumerate(profiles):
        above = np.flatnonzero(profile - profile.min() > threshold)
        if above.size > 1:
            width[t] = (above[-1] - above[0]) * (sampler.offsets_um[1] - sampler.offsets_um[0])
    return width


def binned(values: np.ndarray) -> np.ndarray:
    n = len(values) // FRAMES_PER_BIN
    return values[: n * FRAMES_PER_BIN].reshape(n, FRAMES_PER_BIN).mean(axis=1)


def relative(values: np.ndarray) -> np.ndarray:
    return values / np.nanmean(values) - 1.0


def main() -> None:
    t = np.arange(N_FRAMES) / RATE_HZ
    vasomotion = 5.0 * (1 + 0.08 * np.sin(2 * np.pi * 0.1 * t))
    steady = np.full(N_FRAMES, 5.0)
    flat = np.ones(N_FRAMES)
    brightness = 1 + 0.3 * np.sin(2 * np.pi * 0.05 * t)
    cases = {
        "vasomotion, steady brightness": (vasomotion, flat),
        "steady diameter, brightness +-30%": (steady, brightness),
        "vasomotion and brightness +-30%": (vasomotion, brightness),
    }
    print(
        "case | estimator | r with true diameter | rms error of relative change | r with brightness"
    )
    for name, (diameter, bright) in cases.items():
        movie, centreline = make_vessel_movie(diameter, bright, pixel_um=PIXEL_UM, seed=1)
        sampler = build_sampler(movie.shape[1:], PIXEL_UM, centreline, 9.0, bin_um=0.3)
        fit = fit_diameter(bin_frames(sampler.kymograph(movie), FRAMES_PER_BIN), sampler, 0.5)
        truth = relative(binned(diameter))
        for label, estimate in (
            ("model fit", fit.diameter_um),
            ("legacy", binned(legacy_width(movie, sampler))),
        ):
            change = relative(estimate)
            r_truth = np.corrcoef(change, truth)[0, 1] if truth.std() > 0 else np.nan
            r_bright = np.corrcoef(change, binned(bright))[0, 1] if bright.std() > 0 else np.nan
            rms = 100 * np.sqrt(np.nanmean((change - truth) ** 2))
            print(f"{name} | {label:9s} | {r_truth:5.2f} | {rms:4.1f}% | {r_bright:5.2f}")


if __name__ == "__main__":
    main()
