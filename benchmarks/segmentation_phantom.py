"""Vessel segmentation on photon-count phantoms: nv4d versus the legacy recipe.

The legacy route to a binary vessel mask was a 2x2x2 median filter followed by one global Otsu
threshold on the time-collapsed volume (file names ``..._3d_median2x2x2...``, ``..._binary_otsu``).

Run with ``python benchmarks/segmentation_phantom.py``.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

from nv4d.metrics import centreline_dice, dice
from nv4d.phantom import make_vascular_phantom
from nv4d.vessels import segment_vessels

SEEDS = range(5)


def legacy_mask(counts: np.ndarray) -> np.ndarray:
    smooth = ndi.median_filter(counts, size=2)
    return smooth > threshold_otsu(smooth)


def main() -> None:
    print("peak photons | method | Dice (mean +- sd) | clDice (mean +- sd)")
    for peak in (25.0, 8.0, 3.0):
        scores = {"nv4d": [], "median + Otsu": []}
        for seed in SEEDS:
            phantom = make_vascular_phantom(peak_counts=peak, seed=seed)
            masks = {
                "nv4d": segment_vessels(phantom.counts, phantom.spacing).mask,
                "median + Otsu": legacy_mask(phantom.counts),
            }
            for name, mask in masks.items():
                scores[name].append((dice(mask, phantom.mask), centreline_dice(mask, phantom.mask)))
        for name, values in scores.items():
            mean, sd = np.mean(values, axis=0), np.std(values, axis=0)
            dice_text = f"{mean[0]:.2f} +- {sd[0]:.2f}"
            print(f"{peak:5.0f} | {name:13s} | {dice_text} | {mean[1]:.2f} +- {sd[1]:.2f}")


if __name__ == "__main__":
    main()
