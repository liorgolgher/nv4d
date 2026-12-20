"""Time-collapsing recordings and correcting the axial intensity profile."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy.ndimage import median_filter

from nv4d.io import PysightRecording


def collapse_time(recordings: Iterable[PysightRecording], channel: int = 1) -> np.ndarray:
    """Sum the ``Summed Stack`` of several recordings of one field of view into one volume."""
    total = None
    for recording in recordings:
        summed = recording.summed(channel).astype(np.int64)
        if total is None:
            total = summed
        elif summed.shape != total.shape:
            raise ValueError(
                f"{recording.path.name} has shape {summed.shape}, expected {total.shape}"
            )
        else:
            total += summed
    if total is None:
        raise ValueError("no recordings given")
    return total


def axial_gain(volume: np.ndarray, smooth_slices: int = 5, max_gain: float = 10.0) -> np.ndarray:
    """Per-slice multiplicative gain that flattens the axial intensity profile.

    A resonant (TAG) lens dwells unevenly along z and excitation falls with depth, so the photon
    count per slice varies strongly. The gain is ``median(profile) / profile`` computed on a
    median-smoothed profile and capped at ``max_gain``.

    Two deliberate differences from the reciprocal profile of the legacy scripts: the profile is
    smoothed, so single noisy slices do not get their own gain, and the gain is capped, so nearly
    empty slices at the ends of the axial range are not amplified into pure noise (the legacy
    reciprocal is unbounded there).
    """
    profile = volume.reshape(volume.shape[0], -1).sum(axis=1).astype(float)
    if smooth_slices > 1:
        profile = median_filter(profile, size=smooth_slices, mode="nearest")
    reference = np.median(profile)
    if reference <= 0:
        raise ValueError("volume holds no signal")
    gain = np.full(profile.shape, max_gain)
    np.divide(reference, profile, out=gain, where=profile > reference / max_gain)
    return gain


def anscombe(counts: np.ndarray) -> np.ndarray:
    """Variance-stabilising transform for Poisson counts (noise becomes ~unit variance)."""
    return 2.0 * np.sqrt(np.asarray(counts, dtype=np.float32) + 0.375)
