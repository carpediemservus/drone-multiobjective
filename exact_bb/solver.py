"""Branch-and-Bound multiobjetivo con poda por cotas heurísticas.

Explora en profundidad todas las permutaciones de destinos. En cada nodo
(prefijo de la ruta) se conoce el coste acumulado g = (d, r, k), que nunca
disminuye al extender el prefijo porque el decodificador de batería decide
cada tramo solo con la información del prefijo. Se calcula una cota
inferior vectorial h del resto del circuito y se poda el nodo si el vector
g + h está débilmente dominado por alguna solución del archivo de Pareto:
ninguna completación podría aportar un punto nuevo a la frontera.

Cotas (todas admisibles):

* distancia: MST con pesos D sobre {actual} U {pendientes} U {hub}. Todo
  camino hamiltoniano que une esos nodos es un árbol generador, y las
  desviaciones a estaciones solo alargan (D es una métrica geodésica).
* riesgo: MST con pesos R*, donde R*(u, v) es el mínimo entre ir directo o
  pasando por cualquier estación (el riesgo no cumple la desigualdad
  triangular, así que hay que relajarlo).
* recargas: ceil((E_mst - batería) / capacidad), porque cada recarga aporta
  como mucho una batería completa.

Las MST se memorizan por conjunto de nodos (máscara de bits): el valor no
depende del orden en que se llegó a ese conjunto.

Si se agota el límite de tiempo el algoritmo devuelve la mejor frontera
encontrada y marca ``complete=False``.
"""
from __future__ import annotations

import math
import time

from common.pareto import Archive

INF = float("inf")


def _prim(nodes, W):
    """Peso del árbol generador mínimo de ``nodes`` con la matriz W."""
    m = len(nodes)
    if m <= 1:
        return 0.0
    in_tree = [False] * m
    best = [INF] * m
    best[0] = 0.0
    total = 0.0
    for _ in range(m):
        u = -1
        bu = INF
        for i in range(m):
            if not in_tree[i] and best[i] < bu:
                bu, u = best[i], i
        in_tree[u] = True
        total += bu
        row = W[nodes[u]]
        for i in range(m):
            if not in_tree[i]:
                w = row[nodes[i]]
                if w < best[i]:
                    best[i] = w
    return total


def _seed_solutions(problem, archive):
    """Siembra el archivo (soluciones incumbentes) con la heurística
    geométrica y con rutas voraces. Solo acelera la poda: no afecta a la
    exactitud cuando la búsqueda termina."""
    from geo_heuristic.solver import solve as geo_solve
    for s in geo_solve(problem, seed=0)[0]:
        archive.add(s["seq"], s["obj"])
    D, R = problem.D, problem.R
    dmax = max(max(r) for r in D) or 1.0
    rmax = max(max(r) for r in R) or 1.0
    for alpha in (0.0, 0.5, 1.0, 2.0, 5.0):
        cur, left, seq = 0, set(range(1, problem.N + 1)), []
        while left:
            nxt = min(left, key=lambda v: D[cur][v] / dmax + alpha * R[cur][v] / rmax)
            seq.append(nxt)
            left.remove(nxt)
            cur = nxt
        obj = problem.evaluate(seq)
        if obj is not None:
            archive.add(seq, obj)


def solve(problem, time_limit=60.0, seed=None, use_seed_solutions=True):
    """Frontera de Pareto (exacta si ``complete``) por B&B.

    Args:
        problem: ``common.model.Problem``.
        time_limit: segundos máximos de búsqueda.
        seed: no se usa (algoritmo determinista); se acepta por uniformidad.
        use_seed_solutions: sembrar el archivo con soluciones voraces.

    Returns:
        (lista de soluciones {"seq", "obj"}, dict de estadísticas)
    """
    N = problem.N
    D = problem.D
    B = problem.capacity
    rate = problem.rate
    stations = problem.stations
    # Riesgo relajado para que la cota sea admisible
    R = problem.R
    n = problem.n_poi
    Rlb = [[min([R[u][v]] + [R[u][s] + R[s][v] for s in stations if s not in (u, v)])
            for v in range(n)] for u in range(n)]

    archive = Archive()
    if use_seed_solutions:
        _seed_solutions(problem, archive)

    mst_cache = {}

    def lower_bound(mask_nodes, mask):
        val = mst_cache.get(mask)
        if val is None:
            val = (_prim(mask_nodes, D), _prim(mask_nodes, Rlb))
            mst_cache[mask] = val
        return val

    t0 = time.perf_counter()
    stats = {"nodes": 0, "pruned": 0, "complete": True}
    order = {u: sorted(range(1, N + 1), key=lambda v: D[u][v]) for u in range(N + 1)}
    seq = []
    visited = [False] * (N + 1)

    def dfs(cur, bat, d, r, k, remaining):
        stats["nodes"] += 1
        if stats["nodes"] % 2000 == 0 and time.perf_counter() - t0 > time_limit:
            stats["complete"] = False
            raise TimeoutError
        if remaining == 0:
            st = problem.step(cur, bat, 0)
            if st is not None:
                archive.add(seq, (d + st[0], r + st[1], k + st[2]))
            return
        for v in order[cur]:
            if visited[v]:
                continue
            st = problem.step(cur, bat, v)
            if st is None:
                continue
            dd, dr, dk, nbat, _ = st
            nd, nr, nk = d + dd, r + dr, k + dk
            # Cota del resto: v, pendientes y hub
            nodes = [v, 0] + [u for u in range(1, N + 1) if not visited[u] and u != v]
            mask = 0
            for u in nodes:
                mask |= 1 << u
            lb_d, lb_r = lower_bound(nodes, mask)
            lb_k = max(0, math.ceil((rate * lb_d - nbat) / B - 1e-9))
            if archive.dominated_by_archive((nd + lb_d, nr + lb_r, nk + lb_k)):
                stats["pruned"] += 1
                continue
            visited[v] = True
            seq.append(v)
            dfs(v, nbat, nd, nr, nk, remaining - 1)
            seq.pop()
            visited[v] = False

    try:
        dfs(0, B, 0.0, 0.0, 0, N)
    except TimeoutError:
        pass
    stats["time"] = time.perf_counter() - t0
    stats["mst_cache"] = len(mst_cache)
    return list(archive.items), stats
