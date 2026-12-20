"""From a vessel mask to a graph of vessel segments with geometry in micrometres."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

_FULL = np.ones((3, 3, 3), dtype=bool)


@dataclass(frozen=True)
class VesselGraph:
    """Vessel segments between branch points and end points.

    ``segments`` has one row per segment (index = segment id, starting at 1) and ``paths[id]``
    is its ordered centreline as an ``(n, 3)`` array of ``(z, y, x)`` voxel indices.
    """

    segments: pd.DataFrame
    paths: dict[int, np.ndarray]
    spacing: tuple[float, float, float]
    shape: tuple[int, int, int]

    def path_um(self, segment_id: int) -> np.ndarray:
        """Smoothed centreline of one segment in micrometres, ``(n, 3)`` as ``(z, y, x)``."""
        return smooth_path(self.paths[segment_id] * np.asarray(self.spacing))


def _neighbour_offsets() -> np.ndarray:
    offsets = np.array(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij")).reshape(3, -1).T
    return offsets[np.any(offsets != 0, axis=1)]


def _order_chain(voxels: np.ndarray) -> np.ndarray:
    """Order the voxels of one unbranched, 26-connected chain from one end to the other."""
    if len(voxels) < 3:
        return voxels
    index = {tuple(v): i for i, v in enumerate(voxels)}
    offsets = _neighbour_offsets()
    neighbours = [[index[key] for key in map(tuple, v + offsets) if key in index] for v in voxels]
    ends = [i for i, n in enumerate(neighbours) if len(n) <= 1]
    current = ends[0] if ends else 0  # a closed loop has no end: start anywhere
    order, visited = [current], {current}
    while True:
        # Prefer face neighbours so a diagonal shortcut cannot skip a voxel of the chain.
        candidates = [n for n in neighbours[current] if n not in visited]
        if not candidates:
            break
        current = min(candidates, key=lambda n: np.abs(voxels[n] - voxels[order[-1]]).sum())
        order.append(current)
        visited.add(current)
    return voxels[order]


def smooth_path(path_um: np.ndarray, sigma_um: float = 2.0) -> np.ndarray:
    """Gaussian-smooth an ordered centreline (um), keeping its end points fixed.

    Skeleton voxels form a staircase, which lengthens the path and - on a coarse line grid -
    jitters cross-sections sideways by up to half a pixel.
    """
    if len(path_um) < 3:
        return np.asarray(path_um, dtype=float)
    step = np.median(np.linalg.norm(np.diff(path_um, axis=0), axis=1))
    smooth = ndi.gaussian_filter1d(
        np.asarray(path_um, dtype=float), sigma_um / step, axis=0, mode="nearest"
    )
    smooth[0], smooth[-1] = path_um[0], path_um[-1]
    return smooth


def _length_um(path_um: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(smooth_path(path_um), axis=0), axis=1).sum())


def _trace_segments(skeleton: np.ndarray) -> list[tuple[np.ndarray, int, int]]:
    """Split a skeleton into chains; returns ``(ordered voxels, node_a, node_b)`` per chain.

    Node ids > 0 are junction clusters; end points get unique negative ids.
    """
    degree = ndi.convolve(skeleton.astype(np.uint8), _FULL.astype(np.uint8), mode="constant")
    degree = (degree - 1) * skeleton
    junctions, _ = ndi.label(skeleton & (degree >= 3), structure=_FULL)
    chains, n_chains = ndi.label(skeleton & (junctions == 0), structure=_FULL)
    padded = np.pad(junctions, 1)
    segments, next_end = [], -1
    coords = np.argwhere(chains > 0)
    chain_ids = chains[chains > 0]
    order = np.argsort(chain_ids, kind="stable")
    boundaries = np.searchsorted(chain_ids[order], np.arange(1, n_chains + 2))
    for k in range(n_chains):
        path = _order_chain(coords[order[boundaries[k] : boundaries[k + 1]]])
        nodes = []
        for end in (path[0], path[-1]):
            z, y, x = end
            touching = np.unique(padded[z : z + 3, y : y + 3, x : x + 3])
            nodes.append([int(t) for t in touching if t > 0])
        a = nodes[0][0] if nodes[0] else None
        # A one-voxel chain between two junctions sees both from the same voxel.
        b_options = [n for n in nodes[1] if n != a] or nodes[1]
        b = b_options[0] if b_options else None
        if a is None:
            a, next_end = next_end, next_end - 1
        if b is None:
            b, next_end = next_end, next_end - 1
        segments.append((path, a, b))
    return segments


def _merge_through(
    segments: list[tuple[np.ndarray, int, int]],
) -> list[tuple[np.ndarray, int, int]]:
    """Join the two segments meeting at any junction that has exactly two branches left."""
    while True:
        incidence: dict[int, list[int]] = {}
        for i, (_, a, b) in enumerate(segments):
            for node in {a, b}:
                incidence.setdefault(node, []).append(i)
        target = next(
            (
                (node, ids)
                for node, ids in incidence.items()
                if node > 0 and len(ids) == 2 and all(segments[i][1] != segments[i][2] for i in ids)
            ),
            None,
        )
        if target is None:
            return segments
        node, (i, j) = target
        path_i, ai, bi = segments[i]
        path_j, aj, bj = segments[j]
        if bi != node:  # orient i to end at the node
            path_i, ai = path_i[::-1], bi
        if aj != node:  # orient j to start at the node
            path_j, bj = path_j[::-1], aj
        merged = (np.concatenate([path_i, path_j]), ai, bj)
        segments = [s for k, s in enumerate(segments) if k not in (i, j)] + [merged]


def _contract_short_links(
    segments: list[tuple[np.ndarray, int, int]], lengths: list[float], limit_um: float
) -> list[tuple[np.ndarray, int, int]]:
    """Fuse junctions joined by a link shorter than ``limit_um`` and drop that link.

    A skeleton passes through a thick branch point as a cluster of junctions joined by links
    one or two voxels long; anatomically that cluster is a single branch point.
    """
    parent: dict[int, int] = {}

    def find(node: int) -> int:
        while parent.get(node, node) != node:
            node = parent[node]
        return node

    kept = []
    for segment, length in zip(segments, lengths, strict=True):
        _, a, b = segment
        if a > 0 and b > 0 and a != b and length < limit_um:
            parent[find(a)] = find(b)
        else:
            kept.append(segment)
    return [(path, find(a), find(b)) for path, a, b in kept]


def _clean(
    segments: list[tuple[np.ndarray, int, int]], spacing: np.ndarray, prune_um: float
) -> list[tuple[np.ndarray, int, int]]:
    """Remove skeleton artefacts until nothing changes: spurs, specks, tiny loops, split nodes."""
    while True:
        n_before = len(segments)
        lengths = [_length_um(path * spacing) for path, _, _ in segments]
        segments = _contract_short_links(segments, lengths, prune_um)
        lengths = [_length_um(path * spacing) for path, _, _ in segments]
        segments = [
            segment
            for segment, length in zip(segments, lengths, strict=True)
            # short and attached at one end only (spur), at neither (speck) or to itself (loop)
            if length >= prune_um
            or (segment[1] > 0 and segment[2] > 0 and segment[1] != segment[2])
        ]
        segments = _merge_through(segments)
        if len(segments) == n_before:
            return segments


def build_graph(
    mask: np.ndarray, spacing: tuple[float, float, float], prune_um: float = 10.0
) -> VesselGraph:
    """Skeletonise ``mask`` and describe every vessel segment.

    Skeleton artefacts shorter than ``prune_um`` are removed: terminal spurs caused by surface
    roughness, isolated specks, tiny loops, and the very short links that split one anatomical
    branch point into several. Segments that then no longer meet at a branch point are merged.
    Radii come from the Euclidean distance transform of the mask and are only as good as the
    mask; use them for classification, not for diameter dynamics.
    """
    spacing_arr = np.asarray(spacing, dtype=float)
    skeleton = skeletonize(mask.astype(bool)).astype(bool)
    segments = _clean(_trace_segments(skeleton), spacing_arr, prune_um)

    distance = ndi.distance_transform_edt(mask, sampling=spacing)
    rows, paths = [], {}
    for segment_id, (path, a, b) in enumerate(segments, start=1):
        path_um = path * spacing_arr
        radius = distance[tuple(path.T)]
        chord = path_um[-1] - path_um[0]
        arc = _length_um(path_um)
        centred = path_um - path_um.mean(axis=0)
        direction = np.linalg.svd(centred, full_matrices=False)[2][0] if len(path) > 2 else chord
        norm = np.linalg.norm(direction)
        z_angle = np.degrees(np.arccos(abs(direction[0]) / norm)) if norm > 0 else np.nan
        rows.append(
            {
                "segment_id": segment_id,
                "node_a": a,
                "node_b": b,
                "n_voxels": len(path),
                "length_um": arc,
                "tortuosity": arc / np.linalg.norm(chord) if np.linalg.norm(chord) > 0 else np.nan,
                "radius_um": float(np.median(radius)),
                "depth_um": float(path_um[:, 0].mean()),
                "y_um": float(path_um[:, 1].mean()),
                "x_um": float(path_um[:, 2].mean()),
                # 0 deg = parallel to the optical axis (penetrating), 90 deg = in the image plane
                "angle_to_z_deg": float(z_angle),
            }
        )
        paths[segment_id] = path
    table = pd.DataFrame(rows).set_index("segment_id") if rows else pd.DataFrame()
    return VesselGraph(table, paths, tuple(spacing), mask.shape)


def label_segments(mask: np.ndarray, graph: VesselGraph) -> np.ndarray:
    """Assign every mask voxel to the nearest segment centreline (0 outside the mask).

    This is the automated replacement for drawing one bounding box per vessel segment.
    """
    seeds = np.zeros(mask.shape, dtype=np.int32)
    for segment_id, path in graph.paths.items():
        seeds[tuple(path.T)] = segment_id
    nearest = ndi.distance_transform_edt(
        seeds == 0, sampling=graph.spacing, return_distances=False, return_indices=True
    )
    return np.where(mask, seeds[tuple(nearest)], 0).astype(np.int32)
