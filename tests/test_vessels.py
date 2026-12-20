import numpy as np
import pytest
from scipy import ndimage as ndi

from nv4d.metrics import centreline_dice, dice
from nv4d.phantom import draw_tube, make_vascular_phantom
from nv4d.vessels import _symmetric_eigenvalues, segment_vessels, vesselness


def _tube(shape, spacing, radius_um, axis=2):
    """Straight bright tube through the centre of the volume along ``axis``."""
    centre = np.array(shape) / 2 * np.array(spacing)
    reach = np.zeros(3)
    reach[axis] = 10 * shape[axis] * spacing[axis]
    mask = np.zeros(shape, bool)
    draw_tube(mask, centre - reach, centre + reach, radius_um, spacing)
    return mask.astype(np.float32)


def test_closed_form_eigenvalues_match_numpy(rng):
    components = rng.normal(size=(6, 500)).astype(np.float64)
    low, mid, high = _symmetric_eigenvalues(components)
    a00, a11, a22, a01, a02, a12 = components
    matrices = np.array([[a00, a01, a02], [a01, a11, a12], [a02, a12, a22]]).transpose(2, 0, 1)
    np.testing.assert_allclose(
        np.stack([low, mid, high], axis=1), np.linalg.eigvalsh(matrices), atol=1e-9
    )


def test_eigenvalues_of_a_zero_matrix_are_zero():
    assert all(np.all(e == 0) for e in _symmetric_eigenvalues(np.zeros((6, 4))))


def test_tubes_respond_and_blobs_are_suppressed():
    spacing = (1.0, 1.0, 1.0)
    tube = ndi.gaussian_filter(_tube((40, 40, 40), spacing, 3.0), 1.0)
    zz, yy, xx = np.meshgrid(*[np.arange(40) - 20] * 3, indexing="ij")
    blob = ndi.gaussian_filter((zz**2 + yy**2 + xx**2 < 6.0**2).astype(np.float32), 1.0)
    tube_response = vesselness(tube, spacing, (2.0, 4.0))[0][20, 20, 20]
    blob_response = vesselness(blob, spacing, (2.0, 4.0))[0][20, 20, 20]
    assert tube_response > 0.1
    assert blob_response < 0.2 * tube_response
    unsuppressed = vesselness(blob, spacing, (2.0, 4.0), blob_beta=None)[0][20, 20, 20]
    assert unsuppressed > 3 * blob_response


def test_dark_tubes_do_not_respond():
    spacing = (1.0, 1.0, 1.0)
    dark = 1.0 - ndi.gaussian_filter(_tube((32, 32, 32), spacing, 3.0), 1.0)
    assert vesselness(dark, spacing, (2.0,))[0][16, 16, 16] == 0


@pytest.mark.parametrize("radius_um", [2.0, 4.0, 8.0])
def test_strongest_scale_follows_the_radius(radius_um):
    spacing = (1.0, 1.0, 1.0)
    tube = ndi.gaussian_filter(_tube((48, 48, 24), spacing, radius_um), 0.5)
    scales = (1.0, 1.4, 2.0, 2.8, 4.0, 5.7, 8.0)
    best_scale = vesselness(tube, spacing, scales)[1][24, 24, 12]
    assert best_scale == pytest.approx(radius_um / np.sqrt(2), rel=0.45)


def test_response_is_independent_of_the_sampling_grid():
    """The same physical tube sampled isotropically or like line-scan data responds alike."""
    radius = 3.0
    fine = (1.0, 0.5, 0.5)
    coarse = (1.0, 2.0, 0.5)  # four times fewer lines, as in a fast resonant-galvo scan
    a = ndi.gaussian_filter(_tube((32, 96, 96), fine, radius), np.array(1.0) / np.array(fine))
    b = ndi.gaussian_filter(_tube((32, 24, 96), coarse, radius), np.array(1.0) / np.array(coarse))
    response_a = vesselness(a, fine, (2.0, 3.0))[0][16, 48, 48]
    response_b = vesselness(b, coarse, (2.0, 3.0))[0][16, 12, 48]
    assert response_b == pytest.approx(response_a, rel=0.1)


def test_chunked_filtering_matches_single_pass(rng):
    volume = rng.poisson(3.0, size=(40, 24, 24)).astype(np.float32)
    spacing = (2.0, 1.0, 1.0)
    whole = vesselness(volume, spacing, (1.5, 3.0), chunk_depth=1000)
    chunked = vesselness(volume, spacing, (1.5, 3.0), chunk_depth=7)
    np.testing.assert_allclose(chunked[0], whole[0], atol=1e-5)
    np.testing.assert_array_equal(chunked[1], whole[1])


@pytest.mark.parametrize(
    "peak_counts, min_dice, min_cldice", [(25.0, 0.75, 0.95), (8.0, 0.75, 0.9), (3.0, 0.6, 0.75)]
)
def test_segmentation_of_photon_count_phantoms(peak_counts, min_dice, min_cldice):
    phantom = make_vascular_phantom(peak_counts=peak_counts, seed=1)
    mask = segment_vessels(phantom.counts, phantom.spacing).mask
    assert dice(mask, phantom.mask) > min_dice
    assert centreline_dice(mask, phantom.mask) > min_cldice


def test_pure_noise_yields_an_empty_mask(rng):
    noise = rng.poisson(1.0, size=(32, 64, 64))
    assert segment_vessels(noise, (2.0, 1.0, 1.0)).mask.sum() == 0


def test_all_zero_volume_is_reported():
    with pytest.raises(ValueError, match="zero everywhere"):
        segment_vessels(np.zeros((8, 16, 16)), (1.0, 1.0, 1.0), photon_counts=False)
