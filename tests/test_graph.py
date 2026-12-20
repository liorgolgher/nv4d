import numpy as np
import pandas as pd
import pytest

from nv4d.graph import build_graph, label_segments
from nv4d.metrics import box_recall, centreline_dice, dice
from nv4d.phantom import draw_tube


def test_straight_tube_is_one_segment_with_the_right_geometry():
    spacing = (2.0, 1.0, 0.5)
    mask = np.zeros((20, 40, 200), bool)
    draw_tube(mask, (20, 20, 10), (20, 20, 90), 4.0, spacing)
    graph = build_graph(mask, spacing)
    assert len(graph.segments) == 1
    segment = graph.segments.iloc[0]
    assert segment["length_um"] == pytest.approx(
        80.0, abs=8.0
    )  # the skeleton stops short of the caps
    assert segment["radius_um"] == pytest.approx(4.0, abs=1.0)
    assert segment["angle_to_z_deg"] == pytest.approx(90.0, abs=5.0)
    assert segment["tortuosity"] == pytest.approx(1.0, abs=0.05)


def test_penetrating_vessel_is_parallel_to_z():
    spacing = (1.0, 1.0, 1.0)
    mask = np.zeros((80, 30, 30), bool)
    draw_tube(mask, (5, 15, 15), (75, 15, 15), 4.0, spacing)
    graph = build_graph(mask, spacing)
    assert len(graph.segments) == 1
    assert graph.segments.iloc[0]["angle_to_z_deg"] < 5.0


def test_bifurcation_gives_three_segments_meeting_at_one_node():
    spacing = (1.0, 1.0, 1.0)
    mask = np.zeros((24, 100, 100), bool)
    draw_tube(mask, (12, 50, 5), (12, 50, 50), 4.0, spacing)
    draw_tube(mask, (12, 50, 50), (12, 15, 90), 3.0, spacing)
    draw_tube(mask, (12, 50, 50), (12, 85, 90), 3.0, spacing)
    graph = build_graph(mask, spacing)
    assert len(graph.segments) == 3
    nodes = graph.segments[["node_a", "node_b"]].to_numpy().ravel()
    junctions = nodes[nodes > 0]
    assert len(set(junctions)) == 1 and len(junctions) == 3
    assert sorted(graph.segments["length_um"].round(-1)) == [40.0, 50.0, 50.0]


def test_surface_bumps_do_not_create_branches():
    spacing = (1.0, 1.0, 1.0)
    mask = np.zeros((24, 40, 120), bool)
    draw_tube(mask, (12, 20, 10), (12, 20, 110), 5.0, spacing)
    mask[12, 26:29, 60] = True  # a three-voxel wart on the vessel wall
    assert len(build_graph(mask, spacing).segments) == 1


def test_labels_cover_the_mask_and_follow_the_segments():
    spacing = (1.0, 1.0, 1.0)
    mask = np.zeros((24, 100, 100), bool)
    draw_tube(mask, (12, 50, 5), (12, 50, 50), 4.0, spacing)
    draw_tube(mask, (12, 50, 50), (12, 15, 90), 3.0, spacing)
    draw_tube(mask, (12, 50, 50), (12, 85, 90), 3.0, spacing)
    graph = build_graph(mask, spacing)
    labels = label_segments(mask, graph)
    assert np.array_equal(labels > 0, mask)
    assert set(np.unique(labels)) == {0, *graph.segments.index}
    parent = labels[12, 50, 20]
    assert labels[12, 50, 35] == parent
    assert len({parent, labels[12, 25, 79], labels[12, 75, 79]}) == 3


def test_empty_mask_gives_an_empty_graph():
    graph = build_graph(np.zeros((8, 8, 8), bool), (1.0, 1.0, 1.0))
    assert len(graph.segments) == 0 and graph.paths == {}


def test_dice_and_centreline_dice():
    spacing = (1.0, 1.0, 1.0)
    thin, thick, shifted = (np.zeros((24, 40, 80), bool) for _ in range(3))
    draw_tube(thin, (12, 20, 5), (12, 20, 75), 3.0, spacing)
    draw_tube(thick, (12, 20, 5), (12, 20, 75), 6.0, spacing)
    draw_tube(shifted, (12, 34, 5), (12, 34, 75), 3.0, spacing)
    assert dice(thin, thin) == 1.0
    assert dice(thin, thick) < 0.5  # Dice punishes the width error ...
    assert centreline_dice(thin, thick) > 0.95  # ... the centreline measure does not
    assert centreline_dice(thin, shifted) == 0.0


def test_box_recall_reports_hits_and_misses():
    spacing = (1.0, 1.0, 1.0)
    mask = np.zeros((24, 40, 80), bool)
    draw_tube(mask, (12, 20, 5), (12, 20, 75), 3.0, spacing)
    labels = label_segments(mask, build_graph(mask, spacing))
    boxes = pd.DataFrame(
        {
            "name": ["on", "off"],
            "z": [12, 12],
            "y0": [15, 0],
            "y1": [25, 6],
            "x0": [30, 30],
            "x1": [45, 45],
        }
    )
    recall = box_recall(labels, boxes)
    assert recall.loc[0, "segment_id"] == 1 and recall.loc[0, "covered_fraction"] > 0.2
    assert recall.loc[1, "segment_id"] == 0 and recall.loc[1, "covered_fraction"] == 0
