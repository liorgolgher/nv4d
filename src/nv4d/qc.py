"""Quality-control images for checking a segmentation by eye."""

from __future__ import annotations

from pathlib import Path

import imageio.v3 as iio
import numpy as np
from scipy import ndimage as ndi

_SEGMENT_COLOURS = np.array(
    [[230, 159, 0], [86, 180, 233], [0, 158, 115], [240, 228, 66], [213, 94, 0], [204, 121, 167]],
    dtype=np.uint8,
)


def _stretch(image: np.ndarray) -> np.ndarray:
    low, high = np.percentile(image, (1.0, 99.8))
    scaled = np.clip((image - low) / max(high - low, 1e-9), 0.0, 1.0)
    return (255 * np.sqrt(scaled)).astype(np.uint8)


def save_overlay(
    path: str | Path,
    volume: np.ndarray,
    labels: np.ndarray,
    spacing: tuple[float, float, float],
    axis: int = 0,
) -> None:
    """Save a side-by-side PNG: maximum projection, and the same with the segments outlined.

    Segments are outlined in cycling colours, so a vessel that changes colour along its length
    was split there and two vessels sharing a colour patch may have been merged. The image is
    resampled to square pixels using ``spacing``.
    """
    projection = _stretch(volume.max(axis=axis).astype(float))
    segment = labels.max(axis=axis)
    edge = segment != ndi.grey_erosion(segment, size=3)
    overlay = np.repeat(projection[..., np.newaxis], 3, axis=-1)
    overlay[edge] = _SEGMENT_COLOURS[segment[edge] % len(_SEGMENT_COLOURS)]
    plain = np.repeat(projection[..., np.newaxis], 3, axis=-1)
    panel = np.concatenate([plain, np.full((plain.shape[0], 4, 3), 255, np.uint8), overlay], axis=1)
    in_plane = [s for i, s in enumerate(spacing) if i != axis]
    zoom = (in_plane[0] / min(in_plane), in_plane[1] / min(in_plane), 1)
    iio.imwrite(str(path), ndi.zoom(panel, zoom, order=0))
