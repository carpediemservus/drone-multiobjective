"""Simulated Annealing multiobjetivo (MOSA) con archivo externo de Pareto.

Se recorre un conjunto de vectores de pesos uniformemente repartidos en el
símplex (distancia, riesgo, recargas). Para cada vector se ejecuta un
recocido independiente sobre la suma ponderada de los objetivos
normalizados. Cada vecino factible evaluado se ofrece al archivo de
soluciones no dominadas, que es lo que se devuelve.

Vecindarios: inversión de subcamino (2-opt), intercambio de dos destinos y
reubicación de un destino (or-opt). Temperatura inicial calibrada para
aceptar ~50 % de los empeoramientos medios al principio y enfriamiento
geométrico hasta T0 * 1e-3.
"""
from __future__ import annotations

import math
import random

from common.pareto import Archive


def simplex_weights(h=3):
    """Vectores (w1, w2, w3) con componentes múltiplo de 1/h y suma 1."""
    out = []
    for i in range(h + 1):
        for j in range(h + 1 - i):
            out.append((i / h, j / h, (h - i - j) / h))
    return out


def neighbour(seq, rng):
    s = seq[:]
    n = len(s)
    u = rng.random()
    i, j = sorted(rng.sample(range(n), 2))
    if u < 0.4:
        s[i:j + 1] = s[i:j + 1][::-1]
    elif u < 0.7:
        s[i], s[j] = s[j], s[i]
    else:
        v = s.pop(i)
        s.insert(j, v)
    return s


def random_feasible(problem, rng, tries=200):
    base = list(range(1, problem.N + 1))
    for _ in range(tries):
        rng.shuffle(base)
        obj = problem.evaluate(base)
        if obj is not None:
            return base[:], obj
    raise RuntimeError("No se encontró ruta factible aleatoria")


def scales(problem):
    """Escalas de normalización a partir de la ruta identidad y una ruta
    voraz (suficiente para equilibrar magnitudes)."""
    D = problem.D
    cur, left, seq = 0, set(range(1, problem.N + 1)), []
    while left:
        nxt = min(left, key=lambda v: D[cur][v])
        seq.append(nxt)
        left.remove(nxt)
        cur = nxt
    d, r, k = problem.evaluate(seq)
    return d or 1.0, r or 1.0, max(1.0, float(k))


def solve(problem, seed=0, budget=20000, weights=None):
    """Devuelve (frontera, estadísticas). ``budget`` = evaluaciones."""
    rng = random.Random(seed)
    W = weights or simplex_weights(3)
    sd, sr, sk = scales(problem)
    archive = Archive()
    per_w = max(50, budget // len(W))
    evaluated = 0

    for w in W:
        def f(o, w=w):
            return w[0] * o[0] / sd + w[1] * o[1] / sr + w[2] * o[2] / sk

        cur, obj = random_feasible(problem, rng)
        evaluated += 1
        archive.add(cur, obj)
        fc = f(obj)
        # Calibración de la temperatura inicial
        deltas = []
        for _ in range(20):
            o2 = problem.evaluate(neighbour(cur, rng))
            evaluated += 1
            if o2 is not None:
                deltas.append(abs(f(o2) - fc))
        T0 = (sum(deltas) / len(deltas) if deltas else 0.1) / math.log(2) or 1e-3
        T, Tend = T0, T0 * 1e-3
        alpha = (Tend / T0) ** (1.0 / per_w)
        for _ in range(per_w):
            cand = neighbour(cur, rng)
            o2 = problem.evaluate(cand)
            evaluated += 1
            T *= alpha
            if o2 is None:
                continue
            archive.add(cand, o2)
            f2 = f(o2)
            if f2 <= fc or rng.random() < math.exp(-(f2 - fc) / T):
                cur, fc = cand, f2
    return list(archive.items), {"evaluated": evaluated}
