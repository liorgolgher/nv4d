"""Fluorescence traces from volumes of interest, and dF/F for sparse photon-count data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from nv4d.io import PysightRecording, box_slices


def box_traces(
    recording: PysightRecording,
    boxes: pd.DataFrame,
    channel: int = 1,
    z_half_width: int = 5,
    gain: np.ndarray | None = None,
    frames_per_chunk: int = 512,
) -> np.ndarray:
    """Photon counts per frame in each box, as ``(t, n_boxes)``.

    ``gain`` is an optional per-slice weight (:func:`nv4d.preprocess.axial_gain`) applied before
    summing over z, so that boxes at dim and bright depths are comparable.
    """
    n_frames, n_slices = recording.shape(channel)[:2]
    traces = np.empty((n_frames, len(boxes)))
    for column, (_, box) in enumerate(boxes.iterrows()):
        z, y, x = box_slices(box, z_half_width, n_slices)
        weights = np.ones(z.stop - z.start) if gain is None else np.asarray(gain)[z]
        for start in range(0, n_frames, frames_per_chunk):
            stop = min(start + frames_per_chunk, n_frames)
            block = recording.read(channel, t=slice(start, stop), z=z, y=y, x=x)
            traces[start:stop, column] = np.einsum("tzyx,z->t", block, weights)
    return traces


def baseline(
    traces: np.ndarray, rate_hz: float, window_s: float = 60.0, smooth_s: float = 1.0
) -> np.ndarray:
    """Slowly varying baseline F0 of ``(t, n)`` traces: Gaussian smooth, running min, running max.

    The lower envelope over a window much longer than a calcium transient follows bleaching and
    slow drift but not the transients themselves. The legacy rolling minimum used a 2 s window,
    shorter than a GCaMP6s/7 transient, so it rode up the transients and shrank them.
    Within half a window of either end the baseline is extrapolated and a few per cent less
    accurate.
    """
    smooth = ndi.gaussian_filter1d(np.asarray(traces, dtype=float), smooth_s * rate_hz, axis=0)
    window = max(int(round(window_s * rate_hz)), 3)
    lower = ndi.minimum_filter1d(smooth, window, axis=0, mode="nearest")
    # Extend the envelope linearly past both ends before the running maximum; otherwise the
    # baseline lags half a window behind bleaching at the start of a recording. The slope is
    # taken over a full window so that a transient near the edge barely affects it.
    span = min(window, len(lower) - 1)
    pad = window // 2
    ramp = np.arange(1, pad + 1)[:, np.newaxis] / span
    before = lower[0] - ramp[::-1] * (lower[span] - lower[0])
    after = lower[-1] + ramp * (lower[-1] - lower[-1 - span])
    padded = np.concatenate([before, lower, after])
    return ndi.maximum_filter1d(padded, window, axis=0, mode="nearest")[pad : pad + len(lower)]


def dff(
    traces: np.ndarray,
    rate_hz: float,
    window_s: float = 60.0,
    smooth_s: float = 1.0,
    baseline_offset: float = 0.0,
) -> np.ndarray:
    """``(F - F0) / (F0 + baseline_offset)`` for ``(t, n)`` traces.

    ``baseline_offset`` (in the units of the traces) keeps dF/F finite for near-zero baselines,
    as in photon counting, three-photon or sparse-labelling data.
    """
    f0 = baseline(traces, rate_hz, window_s, smooth_s)
    return (np.asarray(traces, dtype=float) - f0) / (f0 + baseline_offset)
