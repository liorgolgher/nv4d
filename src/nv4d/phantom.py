"""Synthetic ground truth: vascular volumes and single-vessel movies with known diameters.

Real ground truth does not exist for in-vivo data, so every estimator in the package is
validated against these phantoms, which reproduce the features that matter: anisotropic voxels,
an elongated axial PSF, an uneven axial intensity profile and Poisson photon noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from nv4d.diameter import vessel_profile


@dataclass(frozen=True)
class VascularPhantom:
    counts: np.ndarray  # (z, y, x) photon counts
    mask: np.ndarray  # (z, y, x) true lumen
    centrelines: list[np.ndarray]  # one (n, 3) array of (z, y, x) um coordinates per vessel
    radii_um: list[float]
    spacing: tuple[float, float, float]


def _random_path(
    rng: np.random.Generator, start: np.ndarray, direction: np.ndarray, extent: np.ndarray
) -> np.ndarray:
    """Persistent random walk (1 um steps) from ``start`` until it leaves the volume."""
    points = [start]
    direction = direction / np.linalg.norm(direction)
    while True:
        direction = direction + 0.12 * rng.normal(size=3) * (0.5, 1.0, 1.0)
        direction /= np.linalg.norm(direction)
        nxt = points[-1] + direction
        if np.any(nxt < 0) or np.any(nxt > extent) or len(points) > 2000:
            return np.array(points)
        points.append(nxt)


def draw_tube(
    mask: np.ndarray,
    start_um: tuple[float, float, float],
    stop_um: tuple[float, float, float],
    radius_um: float,
    spacing: tuple[float, float, float],
) -> None:
    """Add a straight tube between two ``(z, y, x)`` points (um) to a boolean ``mask``, in place."""
    start, stop = np.asarray(start_um, float), np.asarray(stop_um, float)
    axes = [np.arange(n) * s for n, s in zip(mask.shape, spacing, strict=True)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    along = stop - start
    fraction = np.clip(((grid - start) @ along) / (along @ along), 0.0, 1.0)
    distance = np.linalg.norm(grid - (start + fraction[..., np.newaxis] * along), axis=-1)
    mask |= distance < radius_um


def make_vascular_phantom(
    shape: tuple[int, int, int] = (48, 128, 128),
    spacing: tuple[float, float, float] = (2.0, 1.0, 1.0),
    n_vessels: int = 6,
    radius_range_um: tuple[float, float] = (2.0, 5.0),
    psf_sigma_um: tuple[float, float, float] = (3.0, 0.4, 0.4),
    peak_counts: float = 25.0,
    background_counts: float = 0.5,
    seed: int = 0,
) -> VascularPhantom:
    """Random vessel network rendered as a photon-count volume."""
    rng = np.random.default_rng(seed)
    extent = (np.array(shape) - 1) * np.array(spacing)
    centrelines: list[np.ndarray] = []
    radii: list[float] = []
    for index in range(n_vessels):
        if index % 2 == 1:  # every other vessel branches off the previous one
            parent = centrelines[-1]
            start = parent[rng.integers(len(parent) // 4, 3 * len(parent) // 4)]
            direction = rng.normal(size=3)
        else:  # enter through a lateral face, heading inwards
            start = rng.uniform(0.2, 0.8, size=3) * extent
            axis = rng.integers(1, 3)
            start[axis] = 0.0
            direction = rng.normal(size=3) * 0.3
            direction[axis] = 1.0
        path = _random_path(rng, start, direction, extent)
        if len(path) < 30:
            continue
        centrelines.append(path)
        radii.append(float(rng.uniform(*radius_range_um)))

    points = np.concatenate(centrelines)
    point_radius = np.concatenate(
        [np.full(len(c), r) for c, r in zip(centrelines, radii, strict=True)]
    )
    grid = np.stack(
        np.meshgrid(
            *[np.arange(n) * s for n, s in zip(shape, spacing, strict=True)], indexing="ij"
        ),
        axis=-1,
    ).reshape(-1, 3)
    distance, nearest = cKDTree(points).query(grid, distance_upper_bound=max(radii) + 2.0)
    radius = np.where(np.isfinite(distance), point_radius[np.minimum(nearest, len(points) - 1)], 0)
    margin = (radius - distance).reshape(shape)
    mask = margin > 0
    lumen = np.clip(margin / min(spacing) + 0.5, 0.0, 1.0)  # anti-aliased edge

    blurred = ndi.gaussian_filter(lumen, np.array(psf_sigma_um) / np.array(spacing))
    z = np.linspace(0.0, 1.0, shape[0])[:, None, None]
    axial_profile = 0.45 + 0.55 * np.sin(np.pi * (0.15 + 0.7 * z))  # dimmer towards both ends
    rate = background_counts + peak_counts * blurred * axial_profile
    return VascularPhantom(rng.poisson(rate).astype(np.uint16), mask, centrelines, radii, spacing)


def make_vessel_movie(
    diameter_um: np.ndarray,
    brightness: np.ndarray,
    shape: tuple[int, int] = (24, 96),
    pixel_um: tuple[float, float] = (1.06, 0.265),
    angle_deg: float = 30.0,
    psf_sigma_um: float = 0.5,
    counts_per_um: float = 0.4,
    background_counts: float = 0.05,
    centre_drift_um: np.ndarray | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Photon-count movie ``(t, y, x)`` of one straight vessel with prescribed dynamics.

    ``diameter_um`` and ``brightness`` (dye concentration, arbitrary units around 1) are given
    per frame; ``centre_drift_um`` optionally moves the vessel sideways (brain motion).
    Returns the movie and the centreline as an ``(n, 2)`` array of ``(y, x)`` um coordinates.
    """
    rng = np.random.default_rng(seed)
    ny, nx = shape
    yy, xx = np.meshgrid(np.arange(ny) * pixel_um[0], np.arange(nx) * pixel_um[1], indexing="ij")
    centre = np.array([yy.mean(), xx.mean()])
    theta = np.deg2rad(angle_deg)
    tangent = np.array([np.sin(theta), np.cos(theta)])
    normal = np.array([np.cos(theta), -np.sin(theta)])
    offset = (yy - centre[0]) * normal[0] + (xx - centre[1]) * normal[1]
    drift = np.zeros(len(diameter_um)) if centre_drift_um is None else np.asarray(centre_drift_um)
    radius = np.asarray(diameter_um, dtype=float) / 2.0
    gain = counts_per_um * np.asarray(brightness, dtype=float)
    movie = np.empty((len(radius), ny, nx), dtype=np.uint16)
    for t in range(len(radius)):
        profile = vessel_profile(offset - drift[t], radius[t], psf_sigma_um)
        movie[t] = rng.poisson(background_counts + gain[t] * profile)
    half_length = 0.75 * max(ny * pixel_um[0], nx * pixel_um[1])
    centreline = centre + np.linspace(-half_length, half_length, 200)[:, None] * tangent
    return movie, centreline
