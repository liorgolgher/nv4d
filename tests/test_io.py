import zipfile

import numpy as np
import pandas as pd
import pytest
import zarr

from conftest import write_pysight_store
from nv4d.io import (
    PysightRecording,
    box_slices,
    read_fiji_boxes,
    read_volume,
    rescale_boxes,
    write_volume,
)


def test_recording_axes_are_converted(tmp_path, rng):
    movie = rng.poisson(1.0, size=(5, 4, 6, 8)).astype(np.uint8)  # (t, z, y, x)
    recording = PysightRecording(write_pysight_store(tmp_path / "rec.zarr", movie))
    assert recording.channels == [1]
    assert recording.shape() == (5, 4, 6, 8)
    np.testing.assert_array_equal(recording.summed(), movie.sum(axis=0))
    block = recording.read(t=slice(1, 4), z=slice(1, 3), y=slice(2, 5), x=slice(0, 7))
    np.testing.assert_array_equal(block, movie[1:4, 1:3, 2:5, 0:7])


def test_planar_recording_gets_a_singleton_z(tmp_path, rng):
    movie = rng.poisson(1.0, size=(5, 6, 8)).astype(np.uint8)
    root = write_pysight_store(tmp_path / "planar.zarr", movie[:, np.newaxis])
    # PySight omits the z axis entirely for planar data: rewrite the arrays without it.
    group = zarr.open_group(str(root), mode="a")
    for name, data in (("Full Stack", movie), ("Summed Stack", movie.sum(axis=0))):
        del group[name]["Channel 1"]
        if hasattr(group[name], "create_array"):
            group[name].create_array("Channel 1", data=data, chunks=data.shape)
        else:
            group[name].create_dataset("Channel 1", data=data, chunks=data.shape)
    recording = PysightRecording(root)
    assert recording.shape() == (5, 1, 6, 8)
    assert recording.summed().shape == (1, 6, 8)
    np.testing.assert_array_equal(recording.read(t=slice(0, 2))[:, 0], movie[:2])


def test_missing_group_is_reported(tmp_path):
    zarr.open_group(str(tmp_path / "empty.zarr"), mode="w")
    with pytest.raises(KeyError, match="Summed Stack"):
        PysightRecording(tmp_path / "empty.zarr").summed()


def test_volume_round_trip_keeps_axes(tmp_path, rng):
    volume = rng.integers(0, 100, size=(3, 5, 7)).astype(np.uint16)
    write_volume(tmp_path / "v.tif", volume, (2.0, 1.0, 0.25))
    np.testing.assert_array_equal(read_volume(tmp_path / "v.tif"), volume)


def test_fiji_csv_boxes(tmp_path):
    pd.DataFrame(
        {
            "Name": ["a", "b"],
            "X": [10, 0],
            "Y": [20, 5],
            "Width": [4, 3],
            "Height": [6, 2],
            "Z": [1, 9],
        }
    ).to_csv(tmp_path / "overlay.csv", index=False)
    boxes = read_fiji_boxes(tmp_path / "overlay.csv")
    assert boxes.loc[0].to_dict() == {"name": "a", "z": 0, "y0": 20, "y1": 26, "x0": 10, "x1": 14}
    assert boxes.loc[1, "z"] == 8


def test_fiji_csv_without_overlay_columns_is_rejected(tmp_path):
    pd.DataFrame({"X": [1], "Y": [2]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="Height"):
        read_fiji_boxes(tmp_path / "bad.csv")


def test_roi_zip_boxes(tmp_path):
    roifile = pytest.importorskip("roifile")
    roi = roifile.ImagejRoi.frompoints([[439, 340], [451, 340], [451, 351], [439, 351]])
    roi.roitype = roifile.ROI_TYPE.RECT
    roi.position = 18
    path = tmp_path / "RoiSet.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("0018-0346-0445.roi", roi.tobytes())
    box = read_fiji_boxes(path).loc[0]
    assert (box["name"], box["z"]) == ("0018-0346-0445", 17)
    assert (box["y0"], box["y1"], box["x0"], box["x1"]) == (340, 352, 439, 452)


def test_rescale_boxes_maps_between_grids():
    boxes = pd.DataFrame(
        {"name": ["a"], "z": [100], "y0": [1000], "y1": [1010], "x0": [8], "x1": [9]}
    )
    out = rescale_boxes(boxes, (512, 2048, 2048), (256, 512, 2048)).loc[0]
    assert out["z"] == 50
    assert (out["y0"], out["y1"]) == (250, 253)  # floor(250.0), ceil(252.5)
    assert (out["x0"], out["x1"]) == (8, 9)


def test_rescaled_box_never_collapses():
    boxes = pd.DataFrame(
        {"name": ["a"], "z": [0], "y0": [2047], "y1": [2048], "x0": [0], "x1": [1]}
    )
    out = rescale_boxes(boxes, (10, 2048, 2048), (10, 256, 256)).loc[0]
    assert out["y1"] > out["y0"] and out["x1"] > out["x0"]


def test_box_slices_clip_to_the_volume():
    box = pd.Series({"name": "a", "z": 1, "y0": 2, "y1": 5, "x0": 3, "x1": 4})
    assert box_slices(box, 3, 10) == (slice(0, 5), slice(2, 5), slice(3, 4))
    deep = pd.Series({"name": "b", "z": 9, "y0": 2, "y1": 5, "x0": 3, "x1": 4})
    assert box_slices(deep, 3, 10)[0] == slice(6, 10)


def test_unknown_voi_file_type(tmp_path):
    with pytest.raises(ValueError, match="unsupported"):
        read_fiji_boxes(tmp_path / "boxes.txt")
