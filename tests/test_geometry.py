from common.geometry import (
    inflate_vertices,
    orient,
    point_in_polygon,
    point_polygon_distance,
    segment_hits_polygon,
    segments_intersect,
)

SQ = [(0, 0), (2, 0), (2, 2), (0, 2)]


def test_orient_sign():
    assert orient((0, 0), (1, 0), (0, 1)) > 0
    assert orient((0, 0), (0, 1), (1, 0)) < 0
    assert orient((0, 0), (1, 1), (2, 2)) == 0


def test_segments_cross():
    assert segments_intersect((0, 0), (2, 2), (0, 2), (2, 0))


def test_segments_parallel_disjoint():
    assert not segments_intersect((0, 0), (2, 0), (0, 1), (2, 1))


def test_segments_touch_endpoint():
    assert segments_intersect((0, 0), (1, 1), (1, 1), (2, 0))


def test_segments_collinear_overlap_and_gap():
    assert segments_intersect((0, 0), (2, 0), (1, 0), (3, 0))
    assert not segments_intersect((0, 0), (1, 0), (2, 0), (3, 0))


def test_point_in_polygon():
    assert point_in_polygon((1, 1), SQ)
    assert not point_in_polygon((3, 1), SQ)


def test_segment_hits_polygon():
    assert segment_hits_polygon((-1, 1), (3, 1), SQ)       # atraviesa
    assert segment_hits_polygon((0.5, 0.5), (1.5, 1.5), SQ)  # contenido
    assert not segment_hits_polygon((3, 3), (4, 4), SQ)


def test_distance_to_polygon():
    assert abs(point_polygon_distance((1, 3), SQ) - 1.0) < 1e-9


def test_inflated_vertices_are_outside():
    for v in inflate_vertices(SQ, 0.5):
        assert not point_in_polygon(v, SQ)
