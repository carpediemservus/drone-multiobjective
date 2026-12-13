"""NSGA-II (Deb et al., 2002) adaptado a permutaciones de destinos.

Ordenación no dominada rápida, distancia de hacinamiento, torneo binario,
cruce OX y mutación por inversión/intercambio. Se usa el mismo presupuesto
de evaluaciones que el SA para que la comparación sea justa. Todas las
soluciones evaluadas alimentan un archivo externo no dominado.
"""
from __future__ import annotations

import random

from common.pareto import Archive, dominates
from metaheuristic.sa import random_feasible

BIG = (float("inf"),) * 3


def fast_non_dominated_sort(objs):
    n = len(objs)
    S = [[] for _ in range(n)]
    cnt = [0] * n
    rank = [0] * n
    fronts = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(objs[p], objs[q]):
                S[p].append(q)
            elif dominates(objs[q], objs[p]):
                cnt[p] += 1
        if cnt[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                cnt[q] -= 1
                if cnt[q] == 0:
                    rank[q] = i + 1
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1], rank


def crowding(objs, front):
    dist = {i: 0.0 for i in front}
    if len(front) <= 2:
        return {i: float("inf") for i in front}
    for k in range(3):
        f = sorted(front, key=lambda i: objs[i][k])
        lo, hi = objs[f[0]][k], objs[f[-1]][k]
        dist[f[0]] = dist[f[-1]] = float("inf")
        if hi - lo < 1e-12:
            continue
        for a in range(1, len(f) - 1):
            dist[f[a]] += (objs[f[a + 1]][k] - objs[f[a - 1]][k]) / (hi - lo)
    return dist


def ox(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[a:b + 1] = p1[a:b + 1]
    used = set(p1[a:b + 1])
    fill = [x for x in p2[b + 1:] + p2[:b + 1] if x not in used]
    pos = list(range(b + 1, n)) + list(range(0, a))
    for i, x in zip(pos, fill):
        child[i] = x
    return child


def mutate(s, rng):
    s = s[:]
    i, j = sorted(rng.sample(range(len(s)), 2))
    if rng.random() < 0.6:
        s[i:j + 1] = s[i:j + 1][::-1]
    else:
        s[i], s[j] = s[j], s[i]
    return s


def solve(problem, seed=0, budget=20000, pop_size=60, pc=0.9, pm=0.4):
    rng = random.Random(seed)
    archive = Archive()

    def ev(s):
        o = problem.evaluate(s)
        if o is None:
            return BIG
        archive.add(s, o)
        return o

    pop = [random_feasible(problem, rng)[0] for _ in range(pop_size)]
    objs = [ev(s) for s in pop]
    evaluated = pop_size
    gens = 0
    while evaluated + pop_size <= budget:
        fronts, rank = fast_non_dominated_sort(objs)
        cd = {}
        for fr in fronts:
            cd.update(crowding(objs, fr))

        def tour(rank=rank, cd=cd, pop=pop):
            i, j = rng.sample(range(len(pop)), 2)
            if rank[i] != rank[j]:
                return pop[i] if rank[i] < rank[j] else pop[j]
            return pop[i] if cd[i] >= cd[j] else pop[j]

        kids = []
        while len(kids) < pop_size:
            a, b = tour(), tour()
            c = ox(a, b, rng) if rng.random() < pc else a[:]
            if rng.random() < pm:
                c = mutate(c, rng)
            kids.append(c)
        kobjs = [ev(s) for s in kids]
        evaluated += pop_size
        allp, allo = pop + kids, objs + kobjs
        fronts, _ = fast_non_dominated_sort(allo)
        new = []
        for fr in fronts:
            if len(new) + len(fr) <= pop_size:
                new.extend(fr)
            else:
                c = crowding(allo, fr)
                new.extend(sorted(fr, key=lambda i: -c[i])[:pop_size - len(new)])
                break
        pop = [allp[i] for i in new]
        objs = [allo[i] for i in new]
        gens += 1
    return list(archive.items), {"evaluated": evaluated, "generations": gens}
