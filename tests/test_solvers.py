import itertools

import pytest

from common.model import instance_path, is_valid_tour, load_problem
from common.pareto import dominates, pareto_filter
from exact_bb.solver import solve as bb_solve
from geo_heuristic.solver import solve as geo_solve
from metaheuristic.nsga2 import solve as nsga2_solve
from metaheuristic.sa import solve as sa_solve
from scripts.gen_instances import generate


@pytest.fixture(scope="module")
def p10():
    path = instance_path(10)
    if not path.exists():
        pytest.skip("ejecuta antes `make gen`")
    return load_problem(path)


@pytest.fixture(scope="module")
def tiny():
    """Instancia de 6 destinos: se puede resolver por fuerza bruta."""
    from common.model import Problem
    return Problem(generate(6, 7, 3, 3, 2))


def _check(problem, front):
    assert front
    for s in front:
        assert is_valid_tour(problem, s["seq"])
        assert tuple(problem.evaluate(s["seq"])) == pytest.approx(tuple(s["obj"]))
    for a in front:
        for b in front:
            assert not dominates(a["obj"], b["obj"])


def test_every_order_feasible(p10):
    # La capacidad del generador garantiza factibilidad de cualquier orden
    import random
    rng = random.Random(1)
    seq = list(range(1, p10.N + 1))
    for _ in range(200):
        rng.shuffle(seq)
        assert p10.evaluate(seq) is not None


def test_bb_exact_matches_brute_force(tiny):
    front, stats = bb_solve(tiny, time_limit=30)
    assert stats["complete"]
    brute = [{"obj": tiny.evaluate(list(s))}
             for s in itertools.permutations(range(1, tiny.N + 1))]
    exact = sorted(tuple(round(x, 6) for x in s["obj"]) for s in pareto_filter(brute))
    got = sorted(tuple(round(x, 6) for x in s["obj"]) for s in front)
    assert got == exact


@pytest.mark.parametrize("solver", [geo_solve, sa_solve, nsga2_solve])
def test_heuristics_valid(p10, solver):
    kw = {} if solver is geo_solve else {"budget": 2000}
    front, _ = solver(p10, seed=0, **kw)
    _check(p10, front)


def test_bb_valid(p10):
    front, _ = bb_solve(p10, time_limit=20)
    _check(p10, front)


def test_seed_reproducible(p10):
    a, _ = sa_solve(p10, seed=3, budget=1500)
    b, _ = sa_solve(p10, seed=3, budget=1500)
    assert sorted(s["obj"] for s in a) == sorted(s["obj"] for s in b)
