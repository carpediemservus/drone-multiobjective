"""Heurística geométrica rápida basada en visibilidad e intersección de
segmentos.

1. El grafo de visibilidad (``common.model``) da para cada par de puntos el
   camino factible más corto que bordea las zonas no-fly por sus vértices.
2. Construcción de rutas candidatas:
   * barrido angular alrededor del hub (sweep), con todos los puntos de
     arranque y en ambos sentidos;
   * vecino más próximo con distintas mezclas distancia/riesgo.
3. Mejora geométrica: si dos tramos rectos de la ruta se cortan (test de
   intersección de segmentos por orientación) se deshace el cruce
   invirtiendo el subcamino entre ellos. Después, 2-opt completo sobre el
   coste mezclado.
4. Perturbaciones aleatorias (double-bridge) con semilla, para diversificar.

Todas las rutas generadas pasan por el decodificador de batería y se
devuelve su frontera no dominada.
"""
from __future__ import annotations

import math
import random

from common.geometry import segments_intersect
from common.pareto import Archive

ALPHAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)


def _cost_matrix(problem, alpha):
    D, R = problem.D, problem.R
    n = problem.N + 1
    dn = max(D[i][j] for i in range(n) for j in range(n)) or 1.0
    rn = max(R[i][j] for i in range(n) for j in range(n)) or 1.0
    return [[D[i][j] / dn + alpha * R[i][j] / rn for j in range(n)] for i in range(n)]


def _uncross(tour, pts, C):
    """Elimina cruces entre tramos rectos (tour cerrado con el hub en 0)."""
    n = len(tour)
    changed = True
    while changed:
        changed = False
        for i in range(n - 2):
            a, b = pts[tour[i]], pts[tour[i + 1]]
            for j in range(i + 2, n - 1):
                c, d = pts[tour[j]], pts[tour[j + 1]]
                if tour[i] in (tour[j], tour[j + 1]) or tour[i + 1] in (tour[j], tour[j + 1]):
                    continue
                if segments_intersect(a, b, c, d):
                    delta = (C[tour[i]][tour[j]] + C[tour[i + 1]][tour[j + 1]]
                             - C[tour[i]][tour[i + 1]] - C[tour[j]][tour[j + 1]])
                    if delta < -1e-12:
                        tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
                        changed = True
                        a, b = pts[tour[i]], pts[tour[i + 1]]
    return tour


def _two_opt(tour, C):
    n = len(tour)
    improved = True
    while improved:
        improved = False
        for i in range(n - 2):
            ti, ti1 = tour[i], tour[i + 1]
            for j in range(i + 2, n - 1):
                tj, tj1 = tour[j], tour[j + 1]
                delta = C[ti][tj] + C[ti1][tj1] - C[ti][ti1] - C[tj][tj1]
                if delta < -1e-12:
                    tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
                    improved = True
                    ti1 = tour[i + 1]
    return tour


def _sweep_orders(problem):
    hx, hy = problem.points[0]
    ids = list(range(1, problem.N + 1))
    ids.sort(key=lambda v: math.atan2(problem.points[v][1] - hy, problem.points[v][0] - hx))
    out = []
    for s in range(len(ids)):
        rot = ids[s:] + ids[:s]
        out.append(rot)
        out.append(rot[::-1])
    return out


def _nearest(problem, C):
    cur, left, seq = 0, set(range(1, problem.N + 1)), []
    while left:
        nxt = min(left, key=lambda v: C[cur][v])
        seq.append(nxt)
        left.remove(nxt)
        cur = nxt
    return seq


def _double_bridge(seq, rng):
    n = len(seq)
    if n < 8:
        i, j = sorted(rng.sample(range(n), 2))
        s = seq[:]
        s[i:j + 1] = s[i:j + 1][::-1]
        return s
    a, b, c = sorted(rng.sample(range(1, n), 3))
    return seq[:a] + seq[b:c] + seq[a:b] + seq[c:]


def solve(problem, seed=0, n_kicks=None, alphas=ALPHAS):
    """Devuelve (frontera, estadísticas)."""
    rng = random.Random(seed)
    pts = problem.points
    archive = Archive()
    evaluated = 0
    n_kicks = problem.N if n_kicks is None else n_kicks
    sweeps = _sweep_orders(problem)
    for alpha in alphas:
        C = _cost_matrix(problem, alpha)
        starts = sweeps + [_nearest(problem, C)]
        best_seq, best_c = None, float("inf")
        for seq in starts:
            tour = [0] + seq + [0]
            tour = _uncross(tour, pts, C)
            tour = _two_opt(tour, C)
            s = tour[1:-1]
            obj = problem.evaluate(s)
            evaluated += 1
            if obj is not None:
                archive.add(s, obj)
            c = sum(C[a][b] for a, b in zip(tour, tour[1:]))
            if c < best_c:
                best_c, best_seq = c, s
        # Diversificación con semilla alrededor de la mejor ruta del alpha
        cur = best_seq
        for _ in range(n_kicks):
            cand = _double_bridge(cur, rng)
            tour = _two_opt([0] + cand + [0], C)
            s = tour[1:-1]
            obj = problem.evaluate(s)
            evaluated += 1
            if obj is not None:
                archive.add(s, obj)
            c = sum(C[a][b] for a, b in zip(tour, tour[1:]))
            if c < best_c:
                best_c, cur = c, s
    return list(archive.items), {"evaluated": evaluated}
