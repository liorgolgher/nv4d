"""Command-line entry points: ``nv4d inspect | collapse | segment-vessels``."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nv4d.graph import build_graph, label_segments
from nv4d.io import PysightRecording, read_fiji_boxes, read_volume, rescale_boxes, write_volume
from nv4d.metrics import box_recall
from nv4d.preprocess import collapse_time
from nv4d.qc import save_overlay
from nv4d.vessels import segment_vessels


def _inspect(args: argparse.Namespace) -> None:
    for path in args.recordings:
        recording = PysightRecording(path)
        print(path)
        for channel in recording.channels:
            summed = recording.summed(channel)
            line = (
                f"  channel {channel}: summed (z, y, x) = {summed.shape}, {summed.sum():,} photons"
            )
            if recording.has_full_stack:
                t, z, y, x = recording.shape(channel)
                line += f"; full stack t = {t}, {summed.sum() / t:,.0f} photons per volume"
            print(line)


def _collapse(args: argparse.Namespace) -> None:
    recordings = [PysightRecording(path) for path in args.recordings]
    volume = collapse_time(recordings, args.channel)
    limit = np.iinfo(np.uint16).max
    if volume.max() > limit:
        raise SystemExit(f"summed counts reach {volume.max()}, beyond 16 bit; sum fewer recordings")
    write_volume(args.output, volume.astype(np.uint16), tuple(args.spacing))
    print(f"wrote {args.output}: shape {volume.shape}, {volume.sum():,} photons")


def _segment(args: argparse.Namespace) -> None:
    spacing = tuple(args.spacing)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    volume = read_volume(args.volume)
    segmentation = segment_vessels(
        volume,
        spacing,
        scales_um=args.scales,
        z_elongation=args.z_elongation,
        photon_counts=not args.not_counts,
        noise_factor=args.noise_factor,
        min_volume_um3=args.min_volume,
    )
    graph = build_graph(segmentation.mask, spacing, prune_um=args.prune)
    labels = label_segments(segmentation.mask, graph)
    write_volume(out / "segments.tif", labels.astype(np.uint16), spacing)
    graph.segments.to_csv(out / "segments.csv")
    np.savez_compressed(
        out / "centrelines.npz", **{f"segment_{i}": path for i, path in graph.paths.items()}
    )
    for axis, name in enumerate(("z", "y", "x")):
        save_overlay(out / f"overlay_max_along_{name}.png", volume, labels, spacing, axis)
    fraction = 100.0 * segmentation.mask.mean()
    print(f"{len(graph.segments)} segments, {fraction:.2f}% of the volume, results in {out}/")
    if args.manual_boxes:
        boxes = read_fiji_boxes(args.manual_boxes)
        if args.boxes_shape:
            boxes = rescale_boxes(boxes, tuple(args.boxes_shape), volume.shape)
        recall = box_recall(labels, boxes)
        recall.to_csv(out / "manual_box_recall.csv", index=False)
        found = (recall["segment_id"] > 0).mean()
        print(f"{100 * found:.1f}% of {len(recall)} manual boxes contain a segmented vessel")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="nv4d", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    inspect = commands.add_parser("inspect", help="print the contents of PySight recordings")
    inspect.add_argument("recordings", nargs="+")
    inspect.set_defaults(run=_inspect)

    collapse = commands.add_parser("collapse", help="sum recordings into one (z, y, x) TIFF")
    collapse.add_argument("recordings", nargs="+")
    collapse.add_argument("-o", "--output", required=True)
    collapse.add_argument("--channel", type=int, default=1)
    collapse.add_argument(
        "--spacing", type=float, nargs=3, required=True, metavar=("DZ", "DY", "DX")
    )
    collapse.set_defaults(run=_collapse)

    segment = commands.add_parser("segment-vessels", help="segment vessels in a (z, y, x) TIFF")
    segment.add_argument("volume")
    segment.add_argument("-o", "--output", required=True, help="output directory")
    segment.add_argument(
        "--spacing", type=float, nargs=3, required=True, metavar=("DZ", "DY", "DX")
    )
    segment.add_argument("--scales", type=float, nargs="+", default=[1.5, 3.0, 6.0], help="um")
    segment.add_argument("--z-elongation", type=float, default=1.0)
    segment.add_argument("--noise-factor", type=float, default=8.0)
    segment.add_argument("--min-volume", type=float, default=500.0, help="um^3")
    segment.add_argument("--prune", type=float, default=10.0, help="um")
    segment.add_argument("--not-counts", action="store_true", help="input is not photon counts")
    segment.add_argument("--manual-boxes", help="FIJI overlay CSV or RoiSet.zip to score against")
    segment.add_argument(
        "--boxes-shape",
        type=int,
        nargs=3,
        metavar=("Z", "Y", "X"),
        help="shape of the volume the boxes were drawn on, if it differs from the input",
    )
    segment.set_defaults(run=_segment)

    args = parser.parse_args(argv)
    args.run(args)
