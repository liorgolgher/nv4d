"""Time-resolved vessel diameter from photon-count movies, with uncertainties.

The legacy pipeline low-pass filtered each pixel, Radon-transformed every frame and measured the
width above a fixed threshold taken from the time-averaged profile. That estimate is quantised
to whole pixels, has no error bar, and - because the threshold is fixed - reads any change in
brightness (dye concentration, haematocrit, excitation power, focus) as a change in diameter.

Here the cross-section of each frame is fitted with a physical model: the chord profile of a
dye-filled cylinder blurred by the lateral PSF, with free amplitude, background, radius and
lateral position. Amplitude and position being free makes the diameter insensitive to
brightness changes and to sideways brain motion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from nv4d.graph import VesselGraph
from nv4d.io import PysightRecording

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(64)
_THETA = 0.5 * np.pi * _GL_NODES
_THETA_WEIGHTS = 0.5 * np.pi * _GL_WEIGHTS * 2.0 * np.cos(_THETA) ** 2


def vessel_profile(
    offset_um: np.ndarray, radius_um: float | np.ndarray, psf_sigma_um: float
) -> np.ndarray:
    """z-projected fluorescence of a dye-filled cylinder versus distance from its axis.

    The chord length ``2 sqrt(R^2 - s^2)`` convolved with a Gaussian lateral PSF, in um of
    optical path. Broadcasts over ``offset_um`` and ``radius_um``. The convolution integral is
    evaluated with the substitution ``u = R sin(theta)``, which removes the square-root
    singularity at the vessel wall, so 64-point Gauss-Legendre quadrature is accurate.
    """
    offset = np.asarray(offset_um, dtype=float)[..., np.newaxis]
    radius = np.asarray(radius_um, dtype=float)[..., np.newaxis]
    distance = (offset - radius * np.sin(_THETA)) / psf_sigma_um
    gaussian = np.exp(-0.5 * distance**2) / (np.sqrt(2.0 * np.pi) * psf_sigma_um)
    return radius[..., 0] ** 2 * (gaussian * _THETA_WEIGHTS).sum(axis=-1)


@dataclass(frozen=True)
class CrossSectionSampler:
    """Projects image frames onto the axis perpendicular to a vessel centreline."""

    offsets_um: np.ndarray  # bin centres, signed distance from the centreline
    exposure: np.ndarray  # number of pixels contributing to each bin
    matrix: sparse.csr_matrix  # (n_bins, n_pixels)

    def kymograph(self, movie: np.ndarray) -> np.ndarray:
        """Photon counts per offset bin for every frame of a ``(t, y, x)`` movie."""
        frames = movie.reshape(movie.shape[0], -1).astype(np.float64)
        return np.asarray((self.matrix @ frames.T).T)


def build_sampler(
    shape: tuple[int, int],
    pixel_um: tuple[float, float],
    centreline_um: np.ndarray,
    half_width_um: float,
    bin_um: float | None = None,
) -> CrossSectionSampler:
    """Bin the pixels of a ``(y, x)`` region by signed distance from a curved centreline.

    This replaces the single-angle Radon transform: it follows curved vessels, needs no
    resampling of anisotropic pixels (with 0.27 x 1.06 um pixels an oblique vessel is sampled
    far more finely across its width than the line spacing suggests) and turns the per-frame
    projection into one sparse matrix product.
    """
    centreline = np.asarray(centreline_um, dtype=float)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(centreline, axis=0), axis=1))])
    step = 0.25 * min(pixel_um)
    fine_arc = np.arange(0.0, arc[-1], step)
    fine = np.stack([np.interp(fine_arc, arc, centreline[:, i]) for i in range(2)], axis=1)
    tangent = np.gradient(fine, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)

    yy, xx = np.meshgrid(
        np.arange(shape[0]) * pixel_um[0], np.arange(shape[1]) * pixel_um[1], indexing="ij"
    )
    pixels = np.stack([yy.ravel(), xx.ravel()], axis=1)
    distance, nearest = cKDTree(fine).query(pixels)
    delta = pixels - fine[nearest]
    signed = tangent[nearest, 1] * delta[:, 0] - tangent[nearest, 0] * delta[:, 1]
    beyond_ends = (nearest == 0) | (nearest == len(fine) - 1)
    use = (distance <= half_width_um) & ~beyond_ends

    bin_um = bin_um or min(pixel_um)
    n_bins = 2 * int(np.ceil(half_width_um / bin_um))
    edges = np.linspace(-half_width_um, half_width_um, n_bins + 1)
    bins = np.clip(np.digitize(signed[use], edges) - 1, 0, n_bins - 1)
    matrix = sparse.csr_matrix(
        (np.ones(use.sum()), (bins, np.flatnonzero(use))), shape=(n_bins, pixels.shape[0])
    )
    exposure = np.asarray(matrix.sum(axis=1)).ravel()
    return CrossSectionSampler(0.5 * (edges[:-1] + edges[1:]), exposure, matrix)


def bin_frames(kymograph: np.ndarray, frames_per_bin: int) -> np.ndarray:
    """Sum consecutive frames. Unlike low-pass filtering, summed photon counts stay Poisson."""
    n = (kymograph.shape[0] // frames_per_bin) * frames_per_bin
    return kymograph[:n].reshape(-1, frames_per_bin, kymograph.shape[1]).sum(axis=1)


@dataclass(frozen=True)
class DiameterFit:
    """Per-time-point fit results (arrays of length ``t``)."""

    diameter_um: np.ndarray
    diameter_se_um: np.ndarray  # one standard error, from the fit covariance
    centre_um: np.ndarray  # lateral position of the vessel axis (tracks sideways motion)
    amplitude: np.ndarray  # counts per pixel per um of optical path (tracks brightness)
    background: np.ndarray  # counts per pixel
    reduced_chi2: np.ndarray  # ~1 when the model and the noise estimate are adequate


def _polish(
    counts: np.ndarray,
    offsets: np.ndarray,
    exposure: np.ndarray,
    weight: np.ndarray,
    psf_sigma_um: float,
    params: np.ndarray,
    max_step_um: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two Gauss-Newton steps from the best grid point, and the parameter covariance.

    ``params`` is ``(t, 4)``: amplitude, background, radius, centre. Returns the refined
    parameters, the standard error of the radius from the full 4x4 covariance (so correlations
    with amplitude, background and position are included) and chi-squared.
    """
    h = 0.01

    def model_and_jacobian(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        amplitude, background, radius, centre = (p[:, i, np.newaxis] for i in range(4))
        shifted = offsets[np.newaxis, :] - centre
        profile = vessel_profile(shifted, radius, psf_sigma_um)
        d_radius = (
            vessel_profile(shifted, radius + h, psf_sigma_um)
            - vessel_profile(shifted, radius - h, psf_sigma_um)
        ) / (2 * h)
        d_centre = (
            vessel_profile(shifted - h, radius, psf_sigma_um)
            - vessel_profile(shifted + h, radius, psf_sigma_um)
        ) / (2 * h)
        jacobian = np.stack(
            [profile, np.ones_like(profile), amplitude * d_radius, amplitude * d_centre], axis=-1
        )
        return exposure * (amplitude * profile + background), jacobian * exposure[:, np.newaxis]

    for _ in range(2):
        model, jacobian = model_and_jacobian(params)
        normal = np.einsum("tbi,b,tbj->tij", jacobian, weight, jacobian)
        gradient = np.einsum("tbi,b,tb->ti", jacobian, weight, counts - model)
        step = np.einsum("tij,tj->ti", np.linalg.pinv(normal), gradient)
        step[:, 2:] = np.clip(step[:, 2:], -max_step_um, max_step_um)
        params = params + step
        params[:, 1] = np.maximum(params[:, 1], 0.0)
        params[:, 2] = np.maximum(params[:, 2], h)
    model, jacobian = model_and_jacobian(params)
    covariance = np.linalg.pinv(np.einsum("tbi,b,tbj->tij", jacobian, weight, jacobian))
    chi2 = np.einsum("tb,b,tb->t", counts - model, weight, counts - model)
    return params, np.sqrt(np.maximum(covariance[:, 2, 2], 0.0)), chi2


def fit_diameter(
    kymograph: np.ndarray,
    sampler: CrossSectionSampler,
    psf_sigma_um: float,
    radius_grid_um: np.ndarray | None = None,
    centre_grid_um: np.ndarray | None = None,
    noise: str = "poisson",
) -> DiameterFit:
    """Fit the blurred-cylinder profile to every row of a kymograph.

    For each (radius, centre) pair on a grid, amplitude and background follow in closed form
    from weighted least squares, so the whole movie is fitted with a few matrix products and
    cannot get trapped in a local minimum. The best grid point is then polished by two
    Gauss-Newton steps on all four parameters, which also yields their covariance.

    Parameters
    ----------
    kymograph
        ``(t, n_bins)`` counts from :meth:`CrossSectionSampler.kymograph`, ideally after
        :func:`bin_frames` so that every row holds at least a few hundred photons.
    psf_sigma_um
        Standard deviation of the lateral PSF (FWHM / 2.355).
    noise
        ``"poisson"``: variance equals the time-averaged counts of each bin (photon counting).
        ``"empirical"``: variance estimated from frame-to-frame differences (analogue data, or
        counts that were filtered or rescaled).
    """
    y = np.asarray(kymograph, dtype=float)
    used = sampler.exposure > 0
    y, offsets, exposure = y[:, used], sampler.offsets_um[used], sampler.exposure[used]
    extent = np.abs(offsets).max()
    bin_um = float(np.median(np.diff(offsets)))
    if radius_grid_um is None:
        radius_grid_um = np.arange(max(0.5, bin_um), 0.8 * extent, 0.1)
    if centre_grid_um is None:
        centre_grid_um = np.arange(-0.3 * extent, 0.3 * extent + 1e-9, max(0.1, 0.5 * bin_um))
    n_r, n_c = len(radius_grid_um), len(centre_grid_um)

    if noise == "poisson":
        variance = np.maximum(y.mean(axis=0), 0.5)
    elif noise == "empirical":
        variance = np.maximum(0.5 * np.mean(np.diff(y, axis=0) ** 2, axis=0), 1e-12)
    else:
        raise ValueError(f"unknown noise model: {noise!r}")
    weight = 1.0 / variance

    shifted = offsets[np.newaxis, :] - centre_grid_um[:, np.newaxis]
    templates = np.stack([vessel_profile(shifted, r, psf_sigma_um) for r in radius_grid_um])
    u = (templates * exposure).reshape(n_r * n_c, -1)  # amplitude column of the design
    v = exposure.astype(float)  # background column
    s_uu, s_uv, s_vv = (u * u) @ weight, u @ (weight * v), float(v @ (weight * v))
    determinant = s_uu * s_vv - s_uv**2

    n_t = y.shape[0]
    params, radius_se, chi2 = np.empty((n_t, 4)), np.empty(n_t), np.empty(n_t)
    max_step = max(radius_grid_um[1] - radius_grid_um[0], centre_grid_um[1] - centre_grid_um[0])
    for start in range(0, n_t, 256):
        block = y[start : start + 256]
        weighted = block * weight
        r_u, r_v = weighted @ u.T, (weighted @ v)[:, np.newaxis]
        total = np.einsum("tb,tb->t", weighted, block)[:, np.newaxis]
        amplitude = (s_vv * r_u - s_uv * r_v) / determinant
        background = (s_uu * r_v - s_uv * r_u) / determinant
        clipped = background < 0  # refit with the background pinned at zero
        amplitude = np.where(clipped, r_u / s_uu, amplitude)
        background = np.where(clipped, 0.0, background)
        grid_chi2 = np.where(amplitude > 0, total - amplitude * r_u - background * r_v, np.inf)

        best = grid_chi2.argmin(axis=1)
        i_r, i_c = np.unravel_index(best, (n_r, n_c))
        rows = np.arange(len(block))
        start_point = np.stack(
            [
                amplitude[rows, best],
                background[rows, best],
                radius_grid_um[i_r],
                centre_grid_um[i_c],
            ],
            axis=1,
        )
        sl = slice(start, start + len(block))
        params[sl], radius_se[sl], chi2[sl] = _polish(
            block, offsets, exposure, weight, psf_sigma_um, start_point, max_step
        )

    return DiameterFit(
        diameter_um=2.0 * params[:, 2],
        diameter_se_um=2.0 * radius_se,
        centre_um=params[:, 3],
        amplitude=params[:, 0],
        background=params[:, 1],
        reduced_chi2=chi2 / max(y.shape[1] - 4, 1),
    )


def segment_kymograph(
    recording: PysightRecording,
    graph: VesselGraph,
    segment_id: int,
    channel: int = 1,
    half_width_um: float = 12.0,
    z_margin_um: float = 10.0,
    frames_per_chunk: int = 512,
) -> tuple[np.ndarray, CrossSectionSampler]:
    """Kymograph of one in-plane vessel segment straight from a recording on disk.

    Photons are summed over the segment's axial extent plus ``z_margin_um`` (an extended axial
    PSF spreads each vessel over many slices), then projected perpendicular to the centreline.
    Only the bounding box of the segment is read. Segments running along the optical axis
    (penetrating vessels) have no in-plane centreline and are rejected.
    """
    dz, dy, dx = graph.spacing
    path = graph.paths[segment_id]
    in_plane_um = np.linalg.norm((path[-1, 1:] - path[0, 1:]) * (dy, dx))
    if in_plane_um < 2.0 * half_width_um:
        raise ValueError(
            f"segment {segment_id} spans only {in_plane_um:.1f} um in the image plane; "
            "cross-sections perpendicular to an in-plane centreline are not defined for it"
        )
    margin = np.ceil(np.array([z_margin_um / dz, half_width_um / dy, half_width_um / dx])).astype(
        int
    )
    low = np.maximum(path.min(axis=0) - margin, 0)
    high = np.minimum(path.max(axis=0) + margin + 1, graph.shape)
    centreline = graph.path_um(segment_id)[:, 1:] - low[1:] * (dy, dx)
    sampler = build_sampler(
        (high[1] - low[1], high[2] - low[2]), (dy, dx), centreline, half_width_um
    )
    n_frames = recording.shape(channel)[0]
    rows = []
    for start in range(0, n_frames, frames_per_chunk):
        block = recording.read(
            channel,
            t=slice(start, min(start + frames_per_chunk, n_frames)),
            z=slice(low[0], high[0]),
            y=slice(low[1], high[1]),
            x=slice(low[2], high[2]),
        )
        rows.append(sampler.kymograph(block.sum(axis=1)))
    return np.concatenate(rows), sampler
