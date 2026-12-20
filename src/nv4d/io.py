"""Reading PySight recordings, image volumes and FIJI/ImageJ volume-of-interest lists."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import zarr

BOX_COLUMNS = ["name", "z", "y0", "y1", "x0", "x1"]


class PysightRecording:
    """Read-only view of one PySight output store.

    PySight stores ``Full Stack/Channel N`` as ``(t, lines, columns, z)`` and
    ``Summed Stack/Channel N`` as ``(lines, columns, z)``. Planar (TAG lens off) acquisitions
    lack the ``z`` axis. Everything returned from this class is ``(z, y, x)`` or ``(t, z, y, x)``.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._root = zarr.open_group(str(self.path), mode="r")

    def _group(self, name: str):
        if name not in self._root:
            raise KeyError(f"{self.path.name} has no '{name}' group")
        return self._root[name]

    @property
    def has_full_stack(self) -> bool:
        return "Full Stack" in self._root

    @property
    def channels(self) -> list[int]:
        group = self._group("Full Stack" if self.has_full_stack else "Summed Stack")
        return sorted(int(key.split()[-1]) for key in group.array_keys())

    def _full(self, channel: int):
        return self._group("Full Stack")[f"Channel {channel}"]

    def shape(self, channel: int = 1) -> tuple[int, int, int, int]:
        """Shape of the full stack as ``(t, z, y, x)``."""
        shape = self._full(channel).shape
        if len(shape) == 3:  # planar acquisition
            return (shape[0], 1, shape[1], shape[2])
        return (shape[0], shape[3], shape[1], shape[2])

    def summed(self, channel: int = 1) -> np.ndarray:
        """Time-collapsed volume as ``(z, y, x)``."""
        data = np.asarray(self._group("Summed Stack")[f"Channel {channel}"][...])
        if data.ndim == 2:
            return data[np.newaxis]
        return np.moveaxis(data, -1, 0)

    def read(
        self,
        channel: int = 1,
        t: slice = slice(None),
        z: slice = slice(None),
        y: slice = slice(None),
        x: slice = slice(None),
    ) -> np.ndarray:
        """Read a sub-block of the full stack as ``(t, z, y, x)`` without loading the rest."""
        array = self._full(channel)
        if array.ndim == 3:
            return np.asarray(array[t, y, x])[:, np.newaxis]
        return np.moveaxis(np.asarray(array[t, y, x, z]), -1, 1)


def read_volume(path: str | Path) -> np.ndarray:
    """Read a TIFF stack as ``(z, y, x)`` (a single plane becomes ``(1, y, x)``)."""
    data = tifffile.imread(str(path))
    if data.ndim == 2:
        data = data[np.newaxis]
    if data.ndim != 3:
        raise ValueError(f"expected a 2D or 3D image, got shape {data.shape}")
    return data


def write_volume(path: str | Path, volume: np.ndarray, spacing: tuple[float, float, float]) -> None:
    """Write ``(z, y, x)`` data as an ImageJ-compatible TIFF carrying the voxel size."""
    dz, dy, dx = spacing
    tifffile.imwrite(
        str(path),
        volume,
        imagej=True,
        resolution=(1.0 / dx, 1.0 / dy),
        metadata={"spacing": dz, "unit": "um", "axes": "ZYX"},
        compression="zlib",
    )


def _boxes_from_csv(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path)
    missing = {"X", "Y", "Width", "Height", "Z"} - set(table.columns)
    if missing:
        raise ValueError(f"{path.name} lacks FIJI overlay columns: {sorted(missing)}")
    names = table["Name"] if "Name" in table else [f"voi_{i}" for i in range(len(table))]
    return pd.DataFrame(
        {
            "name": list(names),
            "z": table["Z"].to_numpy(int) - 1,  # FIJI counts from 1
            "y0": table["Y"].to_numpy(int),
            "y1": table["Y"].to_numpy(int) + table["Height"].to_numpy(int),
            "x0": table["X"].to_numpy(int),
            "x1": table["X"].to_numpy(int) + table["Width"].to_numpy(int),
        }
    )


def _boxes_from_roi_zip(path: Path) -> pd.DataFrame:
    try:
        from roifile import ImagejRoi
    except ImportError as error:  # pragma: no cover - exercised only without the extra
        raise ImportError("reading RoiSet .zip files needs `pip install nv4d[roi]`") from error
    rows = []
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            roi = ImagejRoi.frombytes(archive.read(member))
            slice_index = roi.z_position or roi.position
            rows.append(
                (Path(member).stem, slice_index - 1, roi.top, roi.bottom, roi.left, roi.right)
            )
    return pd.DataFrame(rows, columns=BOX_COLUMNS)


def read_fiji_boxes(path: str | Path) -> pd.DataFrame:
    """Read manually drawn volumes of interest.

    Accepts the ``Overlay Elements`` CSV exported by FIJI (columns X, Y, Width, Height, Z) or a
    ``RoiSet.zip``. Returns zero-based, half-open bounding boxes with columns
    ``name, z, y0, y1, x0, x1`` where ``z`` is the slice on which the box was drawn.
    """
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return _boxes_from_csv(path)
    if path.suffix.lower() == ".zip":
        return _boxes_from_roi_zip(path)
    raise ValueError(f"unsupported VOI file type: {path.suffix}")


def rescale_boxes(
    boxes: pd.DataFrame, from_shape: tuple[int, int, int], to_shape: tuple[int, int, int]
) -> pd.DataFrame:
    """Map boxes drawn on a ``from_shape`` (z, y, x) grid onto a ``to_shape`` grid.

    VOIs were typically drawn on a resampled reference volume (e.g. 2048 x 2048) while the
    recordings have fewer lines; this replaces the per-script binning factors of the old code.
    Lower edges are floored and upper edges are ceiled, so a box never shrinks to nothing.
    """
    fz, fy, fx = (t / f for t, f in zip(to_shape, from_shape, strict=True))
    out = boxes.copy()
    out["z"] = np.clip(np.floor((boxes["z"] + 0.5) * fz), 0, to_shape[0] - 1).astype(int)
    for low, high, factor, size in (("y0", "y1", fy, to_shape[1]), ("x0", "x1", fx, to_shape[2])):
        out[low] = np.clip(np.floor(boxes[low] * factor), 0, size - 1).astype(int)
        out[high] = np.clip(np.ceil(boxes[high] * factor), out[low] + 1, size).astype(int)
    return out


def box_slices(box: pd.Series, z_half_width: int, n_slices: int) -> tuple[slice, slice, slice]:
    """``(z, y, x)`` slices of one box, extended by ``z_half_width`` slices above and below."""
    z0 = max(int(box["z"]) - z_half_width, 0)
    z1 = min(int(box["z"]) + z_half_width + 1, n_slices)
    return (
        slice(z0, z1),
        slice(int(box["y0"]), int(box["y1"])),
        slice(int(box["x0"]), int(box["x1"])),
    )
