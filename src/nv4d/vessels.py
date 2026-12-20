"""Automated 3D vessel segmentation for anisotropic, photon-counting volumes.

The detector is a multi-scale Hessian "tubeness" filter evaluated in physical units, so the
strongly anisotropic sampling of resonant-galvo/TAG-lens data (e.g. 0.27 x 1.06 um pixels,
elongated axial PSF) is handled without resampling the volume first.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import apply_hysteresis_threshold

from nv4d.preprocess import anscombe

_AXIS_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


@dataclass(frozen=True)
class VesselSegmentation:
    """Result of :func:`segment_vessels`."""

    mask: np.ndarray  # bool (z, y, x)
    vesselness: np.ndarray  # float32 (z, y, x)
    scale_um: np.ndarray  # float32 (z, y, x): Gaussian scale with the strongest response
    threshold: float  # high (seed) threshold applied to the vesselness
    spacing: tuple[float, float, float]


def _symmetric_eigenvalues(hessian: Sequence[np.ndarray]) -> tuple[np.ndarray, ...]:
    """Eigenvalues (ascending) of stacked symmetric 3x3 matrices, in closed form.

    ``hessian`` holds the six unique components ordered as ``_AXIS_PAIRS``.
    """
    a00, a11, a22, a01, a02, a12 = hessian
    mean = (a00 + a11 + a22) / 3.0
    off = a01 * a01 + a02 * a02 + a12 * a12
    b00, b11, b22 = a00 - mean, a11 - mean, a22 - mean
    p = np.sqrt((b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * off) / 6.0)
    # Normalise before taking the determinant: p**3 underflows in single precision.
    tiny = np.finfo(p.dtype).tiny ** 0.5
    scale = 1.0 / np.maximum(p, tiny)
    c00, c11, c22, c01, c02, c12 = (m * scale for m in (b00, b11, b22, a01, a02, a12))
    determinant = (
        c00 * (c11 * c22 - c12 * c12)
        - c01 * (c01 * c22 - c12 * c02)
        + c02 * (c01 * c12 - c11 * c02)
    )
    phi = np.arccos(np.clip(0.5 * determinant, -1.0, 1.0)) / 3.0
    high = mean + 2.0 * p * np.cos(phi)
    low = mean + 2.0 * p * np.cos(phi + 2.0 * math.pi / 3.0)
    return low, 3.0 * mean - high - low, high


def _tubeness(
    block: np.ndarray,
    scale_um: float,
    spacing: tuple[float, float, float],
    z_elongation: float,
    blob_beta: float | None,
) -> np.ndarray:
    """Scale-normalised response to bright tubes of Gaussian scale ``scale_um``."""
    sigma = np.array([scale_um * z_elongation, scale_um, scale_um]) / np.asarray(spacing)
    hessian = []
    for i, j in _AXIS_PAIRS:
        order = [0, 0, 0]
        order[i] += 1
        order[j] += 1
        derivative = ndi.gaussian_filter(block, sigma, order=order, mode="nearest")
        hessian.append(derivative * np.float32(scale_um**2 / (spacing[i] * spacing[j])))
    low, mid, high = _symmetric_eigenvalues(hessian)
    # A bright tube has two strongly negative eigenvalues and one near zero along its axis.
    product = np.where(mid < 0, low * mid, 0.0)
    response = np.sqrt(product)
    if blob_beta is not None:
        # Bright blobs (somata) are negative in all three directions: damp them.
        blobness = np.maximum(-high, 0.0) / np.where(response > 0, response, 1.0)
        response *= np.exp(-(blobness**2) / (2.0 * blob_beta**2))
    return response.astype(np.float32)


def vesselness(
    volume: np.ndarray,
    spacing: tuple[float, float, float],
    scales_um: Sequence[float],
    z_elongation: float = 1.0,
    blob_beta: float | None = 0.5,
    chunk_depth: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-scale tubeness of ``volume`` and the scale (um) that produced it.

    Parameters
    ----------
    scales_um
        Gaussian scales in micrometres. A filled vessel of radius ``R`` responds most strongly
        near ``scale = R / sqrt(2)``; cover the expected radii with three to five scales.
    z_elongation
        Factor by which the filter is stretched along z, for an axial PSF that is much longer
        than the lateral one (a vessel then looks like a ribbon, not a tube).
    blob_beta
        Strength of blob (soma) suppression; ``None`` disables it. Smaller is stricter.
    chunk_depth
        Number of slices filtered at a time (plus a halo), which bounds memory use.
    """
    volume = np.asarray(volume, dtype=np.float32)
    scales = sorted(float(s) for s in scales_um)
    best = np.zeros(volume.shape, dtype=np.float32)
    best_scale = np.zeros(volume.shape, dtype=np.float32)
    halo = math.ceil(4.0 * scales[-1] * z_elongation / spacing[0]) + 1
    for start in range(0, volume.shape[0], chunk_depth):
        stop = min(start + chunk_depth, volume.shape[0])
        lo, hi = max(start - halo, 0), min(stop + halo, volume.shape[0])
        block = volume[lo:hi]
        inner = slice(start - lo, stop - lo)
        for scale in scales:
            response = _tubeness(block, scale, spacing, z_elongation, blob_beta)[inner]
            stronger = response > best[start:stop]
            best[start:stop][stronger] = response[stronger]
            best_scale[start:stop][stronger] = scale
    return best, best_scale


def noise_threshold(response: np.ndarray, noise_factor: float) -> float:
    """Threshold ``noise_factor`` robust standard deviations above the background response.

    Vessels fill a few per cent of a cortical volume, so the median and the median absolute
    deviation of the positive responses describe the noise-only background.
    """
    positive = response[response > 0]
    if positive.size == 0:
        raise ValueError("vesselness is zero everywhere; check the scales and voxel spacing")
    median = float(np.median(positive))
    spread = 1.4826 * float(np.median(np.abs(positive - median)))
    return median + noise_factor * spread


def _trim_to_half_maximum(
    data: np.ndarray,
    candidates: np.ndarray,
    scale_um: np.ndarray,
    scales_um: Sequence[float],
    spacing: tuple[float, float, float],
    z_elongation: float,
) -> np.ndarray:
    """Shrink a detection mask to the half-maximum contour of the local vessel intensity.

    A multi-scale ridge filter responds in a halo around every vessel, so thresholding it gives
    masks that are too wide. For a blurred, dye-filled lumen the true wall lies close to the
    half-maximum of the intensity, so each candidate voxel is kept only if its (lightly
    smoothed) intensity exceeds half of the brightest candidate voxel nearby, above the
    per-slice background. "Nearby" scales with the voxel's own best filter scale, so a
    capillary is compared with itself and not with a large vessel a few micrometres away.
    """
    stretch = np.array([z_elongation, 1.0, 1.0])
    smooth = ndi.gaussian_filter(data, 0.5 * min(scales_um) * stretch / np.asarray(spacing))
    background = np.empty((len(smooth), 1, 1), dtype=np.float32)
    for index, (plane, detected) in enumerate(zip(smooth, candidates, strict=True)):
        # a slice that is all vessel (never seen in practice) falls back to its own median
        background[index] = np.median(plane[~detected]) if not detected.all() else np.median(plane)
    floor = np.float32(smooth.min())
    inside = np.where(candidates, smooth, floor)
    keep = np.zeros(candidates.shape, dtype=bool)
    for scale in scales_um:
        reach = math.sqrt(2.0) * scale * stretch / np.asarray(spacing)
        window = tuple(2 * math.ceil(r) + 1 for r in reach)
        peak = ndi.maximum_filter(inside, size=window, mode="nearest")
        chosen = candidates & (scale_um == np.float32(scale))
        keep |= chosen & (smooth - background >= 0.5 * (peak - background))
    return keep


def segment_vessels(
    volume: np.ndarray,
    spacing: tuple[float, float, float],
    scales_um: Sequence[float] = (1.5, 3.0, 6.0),
    z_elongation: float = 1.0,
    photon_counts: bool = True,
    noise_factor: float = 8.0,
    low_ratio: float = 0.5,
    min_volume_um3: float = 500.0,
    blob_beta: float | None = 0.5,
    chunk_depth: int = 32,
) -> VesselSegmentation:
    """Segment vessels in a time-collapsed ``(z, y, x)`` volume.

    Steps: optional Anscombe transform (photon counts) -> multi-scale tubeness -> noise-adaptive
    hysteresis threshold (seeds above ``noise_factor`` robust sigmas, grown down to
    ``low_ratio`` of that) -> trimming to the local half-maximum intensity contour -> removal
    of connected components smaller than ``min_volume_um3``.

    The mask is meant for topology (skeleton, graph, per-segment regions). Diameter dynamics
    should be measured from intensity profiles (:mod:`nv4d.diameter`), not from this mask.
    """
    data = anscombe(volume) if photon_counts else np.asarray(volume, dtype=np.float32)
    scales = sorted(float(s) for s in scales_um)
    response, scale = vesselness(data, spacing, scales, z_elongation, blob_beta, chunk_depth)
    high = noise_threshold(response, noise_factor)
    candidates = apply_hysteresis_threshold(response, low_ratio * high, high)
    mask = _trim_to_half_maximum(data, candidates, scale, scales, spacing, z_elongation)
    mask = ndi.binary_fill_holes(mask)
    labels, n_labels = ndi.label(mask, structure=np.ones((3, 3, 3)))
    if n_labels:
        voxel_volume = float(np.prod(spacing))
        sizes = np.bincount(labels.ravel(), minlength=n_labels + 1) * voxel_volume
        keep = sizes >= min_volume_um3
        keep[0] = False
        mask = keep[labels]
    return VesselSegmentation(mask, response, scale, high, tuple(spacing))
