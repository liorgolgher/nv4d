"""Agreement between a segmentation and ground truth or manual labels."""

from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.morphology import skeletonize

from nv4d.io import box_slices


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Volume overlap, 2|A n B| / (|A| + |B|)."""
    total = a.sum() + b.sum()
    return float(2.0 * np.logical_and(a, b).sum() / total) if total else 1.0


def centreline_dice(prediction: np.ndarray, truth: np.ndarray) -> float:
    """clDice: harmonic mean of the fraction of each skeleton lying inside the other mask.

    Unlike Dice it is insensitive to vessel width and penalises broken or spurious branches,
    which is what matters for a vascular graph.
    """
    skeleton_prediction = skeletonize(prediction.astype(bool)).astype(bool)
    skeleton_truth = skeletonize(truth.astype(bool)).astype(bool)
    if not skeleton_prediction.any() or not skeleton_truth.any():
        return 0.0
    precision = (skeleton_prediction & truth).sum() / skeleton_prediction.sum()
    sensitivity = (skeleton_truth & prediction).sum() / skeleton_truth.sum()
    if precision + sensitivity == 0:
        return 0.0
    return float(2.0 * precision * sensitivity / (precision + sensitivity))


def box_recall(labels: np.ndarray, boxes: pd.DataFrame, z_half_width: int = 3) -> pd.DataFrame:
    """Which manually drawn vessel boxes contain an automatically segmented vessel?

    For every box, reports the fraction of its voxels covered by the segmentation and the id of
    the dominant segment. Manual labels cover only a subset of the vessels, so they measure
    recall (and how boxes map onto segments), not precision.
    """
    rows = []
    for _, box in boxes.iterrows():
        block = labels[box_slices(box, z_half_width, labels.shape[0])]
        inside = block[block > 0]
        if inside.size:
            ids, counts = np.unique(inside, return_counts=True)
            segment, share = int(ids[np.argmax(counts)]), counts.max() / inside.size
        else:
            segment, share = 0, 0.0
        rows.append(
            {
                "name": box["name"],
                "covered_fraction": inside.size / max(block.size, 1),
                "segment_id": segment,
                "dominant_share": float(share),
            }
        )
    return pd.DataFrame(rows)
