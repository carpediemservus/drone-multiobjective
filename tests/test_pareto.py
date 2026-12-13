from common.pareto import (
    Archive,
    diversity,
    dominates,
    hypervolume_2d,
    hypervolume_3d,
    pareto_filter,
)


def test_dominates():
    assert dominates((1, 1, 0), (2, 1, 0))
    assert not dominates((1, 2, 0), (2, 1, 0))
    assert not dominates((1, 1, 0), (1, 1, 0))


def test_pareto_filter():
    sols = [{"obj": o} for o in [(1, 5, 0), (2, 4, 0), (3, 3, 0), (5, 5, 0), (2, 6, 0)]]
    assert len(pareto_filter(sols)) == 3


def test_archive_rejects_dominated_and_duplicates():
    a = Archive()
    assert a.add([1], (2, 2, 1))
    assert not a.add([2], (3, 3, 1))
    assert not a.add([3], (2, 2, 1))
    assert a.add([4], (1, 1, 1))
    assert len(a) == 1


def test_hv2d_known_value():
    assert abs(hypervolume_2d([(0, 1), (1, 0)], ref=(2, 2)) - 3.0) < 1e-12


def test_hv3d_reduces_to_2d_for_single_layer():
    pts = [(0, 1, 0), (1, 0, 0)]
    assert abs(hypervolume_3d(pts, ref=(2, 2, 1)) - 3.0) < 1e-12


def test_hv_monotone():
    assert hypervolume_2d([(0.2, 0.2), (0.5, 0.1)]) >= hypervolume_2d([(0.2, 0.2)])


def test_diversity():
    assert diversity([(0, 0)]) == 0.0
    assert abs(diversity([(0, 0), (3, 4)]) - 5.0) < 1e-12
