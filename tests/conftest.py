from pathlib import Path

import numpy as np
import pytest
import zarr


def write_pysight_store(path: Path, movie_tzyx: np.ndarray, channel: int = 1) -> Path:
    """Write a movie in PySight's on-disk layout: ``(t, lines, columns, z)`` plus its sum."""
    try:
        root = zarr.open_group(str(path), mode="a", zarr_format=2)
    except TypeError:  # zarr-python 2
        root = zarr.open_group(str(path), mode="a")
    full = np.moveaxis(movie_tzyx, 1, -1)
    for group_name, data in (("Full Stack", full), ("Summed Stack", full.sum(axis=0))):
        group = root.require_group(group_name)
        name = f"Channel {channel}"
        if hasattr(group, "create_array"):
            group.create_array(name, data=data, chunks=data.shape)
        else:
            group.create_dataset(name, data=data, chunks=data.shape)
    return path


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)
