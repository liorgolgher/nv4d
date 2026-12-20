import numpy as np
import pandas as pd

from conftest import write_pysight_store
from nv4d.cli import main
from nv4d.io import read_volume
from nv4d.phantom import make_vascular_phantom


def test_collapse_then_segment_end_to_end(tmp_path, capsys, rng):
    phantom = make_vascular_phantom(shape=(32, 96, 96), n_vessels=4, peak_counts=10.0, seed=4)
    spacing = [str(s) for s in phantom.spacing]
    # split the photons of the phantom over two "recordings" of three volumes each
    remaining, paths = phantom.counts.copy(), []
    for index in range(2):
        part = rng.binomial(remaining, 0.5) if index == 0 else remaining
        remaining = remaining - part
        frames = rng.multinomial(part, [1 / 3] * 3).transpose(3, 0, 1, 2).astype(np.uint16)
        paths.append(str(write_pysight_store(tmp_path / f"rec_{index}.zarr", frames)))

    main(["inspect", *paths])
    assert "full stack t = 3" in capsys.readouterr().out

    summed = tmp_path / "summed.tif"
    main(["collapse", *paths, "-o", str(summed), "--spacing", *spacing])
    np.testing.assert_array_equal(read_volume(summed), phantom.counts)

    # one manual box on a true vessel and one in empty tissue
    z, y, x = (int(v) for v in np.argwhere(phantom.mask)[len(np.argwhere(phantom.mask)) // 2])
    empty = np.argwhere(~phantom.mask[z])[0]
    pd.DataFrame(
        {
            "X": [x - 3, int(empty[1])],
            "Y": [y - 3, int(empty[0])],
            "Width": [6, 2],
            "Height": [6, 2],
            "Z": [z + 1] * 2,
        }
    ).to_csv(tmp_path / "boxes.csv", index=False)

    out = tmp_path / "out"
    main(
        [
            "segment-vessels",
            str(summed),
            "-o",
            str(out),
            "--spacing",
            *spacing,
            "--manual-boxes",
            str(tmp_path / "boxes.csv"),
        ]
    )
    labels = read_volume(out / "segments.tif")
    segments = pd.read_csv(out / "segments.csv")
    assert set(np.unique(labels)) - {0} == set(segments["segment_id"])
    assert len(np.load(out / "centrelines.npz").files) == len(segments) > 0
    assert all((out / f"overlay_max_along_{axis}.png").stat().st_size > 0 for axis in "zyx")
    recall = pd.read_csv(out / "manual_box_recall.csv")
    assert recall.loc[0, "segment_id"] > 0 and recall.loc[1, "covered_fraction"] < 0.2
