"""Modelo del problema: carga de instancias, grafo de visibilidad, pesos
vectoriales <distancia, riesgo, batería> y evaluación de rutas.

Índices de los puntos de interés (POI) en la clase ``Problem``:

* 0                     -> hub central
* 1 .. N                -> puntos de entrega (destinos)
* N+1 .. N+S            -> estaciones de recarga

Una solución es una permutación de los destinos 1..N. El circuito real es
hub -> destinos en ese orden -> hub, con paradas de recarga que el
*decodificador de batería* inserta solo cuando hacen falta.
"""
from __future__ import annotations

import heapq
import json
import math
from pathlib import Path

from common.geometry import inflate_vertices, point_in_polygon, segment_hits_polygon

INF = float("inf")


# ---------------------------------------------------------------------------
# Instancias
# ---------------------------------------------------------------------------

def load_instance(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _segment_risk(a, b, zones, step=0.5) -> float:
    """Riesgo de sobrevolar el segmento ab: integral a lo largo del tramo de
    la suma de núcleos gaussianos de las zonas sensibles (colegios,
    hospitales, zonas residenciales densas)."""
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    if L == 0.0 or not zones:
        return 0.0
    n = max(1, int(L / step))
    ds = L / n
    total = 0.0
    for i in range(n):
        t = (i + 0.5) / n
        x = a[0] + t * (b[0] - a[0])
        y = a[1] + t * (b[1] - a[1])
        for z in zones:
            d2 = (x - z["x"]) ** 2 + (y - z["y"]) ** 2
            total += z["weight"] * math.exp(-d2 / (2.0 * z["sigma"] ** 2))
    return total * ds


# ---------------------------------------------------------------------------
# Problema
# ---------------------------------------------------------------------------

class Problem:
    """Instancia preprocesada lista para los tres algoritmos.

    Atributos principales (listas de listas, más rápidas que numpy para
    accesos escalares en Python puro):

    * ``D[i][j]``  distancia geodésica (camino más corto que bordea zonas
      no-fly por el grafo de visibilidad).
    * ``R[i][j]``  riesgo acumulado a lo largo de ese camino.
    * ``E[i][j]``  energía consumida (= distancia * consumo por unidad).
    * ``path[i][j]`` polilínea del camino, para dibujar.
    """

    def __init__(self, inst: dict, margin: float = 0.6):
        self.inst = inst
        self.name = inst.get("name", "instance")
        self.capacity = float(inst["battery"]["capacity"])
        self.rate = float(inst["battery"].get("consumption_per_unit", 1.0))
        hub = inst["hub"]
        self.deliveries = inst["deliveries"]
        self.stations_raw = inst["stations"]
        self.N = len(self.deliveries)
        self.S = len(self.stations_raw)
        self.points = ([(hub["x"], hub["y"])]
                       + [(d["x"], d["y"]) for d in self.deliveries]
                       + [(s["x"], s["y"]) for s in self.stations_raw])
        self.n_poi = len(self.points)
        self.polygons = [[tuple(v) for v in p["vertices"]] for p in inst["nofly"]]
        self.zones = inst.get("sensitive", [])
        # El hub también dispone de cargador
        self.stations = [0] + list(range(self.N + 1, self.N + 1 + self.S))
        self._build(margin)

    # -- grafo de visibilidad ------------------------------------------------
    def _visible(self, a, b) -> bool:
        return not any(segment_hits_polygon(a, b, poly) for poly in self.polygons)

    def _build(self, margin):
        # Nodos auxiliares: vértices inflados de cada zona no-fly que no caen
        # dentro de otra zona.
        aux = []
        for poly in self.polygons:
            for v in inflate_vertices(poly, margin):
                if not any(point_in_polygon(v, q) for q in self.polygons):
                    aux.append(v)
        nodes = self.points + aux
        V = len(nodes)
        adj = [[] for _ in range(V)]
        self.vis_edges = 0
        for i in range(V):
            for j in range(i + 1, V):
                if self._visible(nodes[i], nodes[j]):
                    w = math.dist(nodes[i], nodes[j])
                    adj[i].append((j, w))
                    adj[j].append((i, w))
                    self.vis_edges += 1
        self.vis_nodes = V

        n = self.n_poi
        self.D = [[0.0] * n for _ in range(n)]
        self.R = [[0.0] * n for _ in range(n)]
        self.path = [[None] * n for _ in range(n)]
        seg_risk = {}
        for s in range(n):
            dist, prev = self._dijkstra(adj, s, V)
            for t in range(n):
                if t == s:
                    self.path[s][t] = [nodes[s]]
                    continue
                if dist[t] == INF:
                    raise ValueError(f"POI {t} inalcanzable desde {s}")
                seq = [t]
                while seq[-1] != s:
                    seq.append(prev[seq[-1]])
                seq.reverse()
                risk = 0.0
                for a, b in zip(seq, seq[1:]):
                    key = (a, b) if a < b else (b, a)
                    if key not in seg_risk:
                        seg_risk[key] = _segment_risk(nodes[a], nodes[b], self.zones)
                    risk += seg_risk[key]
                self.D[s][t] = dist[t]
                self.R[s][t] = risk
                self.path[s][t] = [nodes[k] for k in seq]
        self.E = [[self.rate * d for d in row] for row in self.D]
        # Energía mínima para llegar desde cada POI a algún cargador
        self.reserve = [min(self.E[p][s] for s in self.stations) for p in range(n)]
        # Estaciones candidatas para cada tramo (u, v) ordenadas por desvío
        self._detours = {}

    @staticmethod
    def _dijkstra(adj, src, V):
        dist = [INF] * V
        prev = [-1] * V
        dist[src] = 0.0
        pq = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        return dist, prev

    # -- batería ---------------------------------------------------------------
    def detours(self, u, v):
        key = (u, v)
        lst = self._detours.get(key)
        if lst is None:
            D = self.D
            lst = sorted((D[u][s] + D[s][v], s) for s in self.stations if s != u and s != v)
            self._detours[key] = lst
        return lst

    def step(self, cur, battery, nxt):
        """Avanza del POI ``cur`` al destino ``nxt`` con la carga ``battery``.

        Política de recarga (decodificador voraz con reserva): se vuela
        directo si al llegar queda energía suficiente para alcanzar el
        cargador más cercano a ``nxt``; si no, se intercala la estación que
        minimiza el desvío entre las que son alcanzables. Devuelve
        ``(dd, dr, stops, battery_after, via)`` o ``None`` si es infactible.
        """
        E = self.E
        need = self.reserve[nxt]
        if battery - E[cur][nxt] >= need - 1e-9:
            return self.D[cur][nxt], self.R[cur][nxt], 0, battery - E[cur][nxt], None
        B = self.capacity
        for detour, s in self.detours(cur, nxt):
            if E[cur][s] <= battery + 1e-9 and B - E[s][nxt] >= need - 1e-9:
                return (detour, self.R[cur][s] + self.R[s][nxt], 1,
                        B - E[s][nxt], s)
        return None

    def evaluate(self, seq, with_legs=False):
        """Objetivos (distancia, riesgo, recargas) del circuito
        hub -> seq -> hub. ``None`` si la batería no alcanza."""
        cur, bat = 0, self.capacity
        d = r = 0.0
        k = 0
        legs = []
        for nxt in list(seq) + [0]:
            st = self.step(cur, bat, nxt)
            if st is None:
                return None
            dd, dr, kk, bat, via = st
            d += dd
            r += dr
            k += kk
            if with_legs:
                legs.append((cur, via, nxt))
            cur = nxt
        if with_legs:
            return (d, r, k), legs
        return (d, r, k)

    # -- utilidades ----------------------------------------------------------
    def route_polyline(self, seq):
        """Polilínea completa del circuito (para gráficas)."""
        _, legs = self.evaluate(seq, with_legs=True)
        pts = []
        for u, via, v in legs:
            hops = [u, v] if via is None else [u, via, v]
            for a, b in zip(hops, hops[1:]):
                seg = self.path[a][b]
                pts.extend(seg if not pts else seg[1:])
        return pts, legs


def load_problem(path) -> Problem:
    return Problem(load_instance(path))


def is_valid_tour(problem: Problem, seq) -> bool:
    """Comprueba restricciones: permutación de todos los destinos y cada
    tramo real (incluidas las desviaciones a estaciones) libre de zonas
    no-fly."""
    if sorted(seq) != list(range(1, problem.N + 1)):
        return False
    res = problem.evaluate(seq, with_legs=True)
    if res is None:
        return False
    pts, _ = problem.route_polyline(seq)
    return all(problem._visible(a, b) for a, b in zip(pts, pts[1:]))


def instance_path(n: int) -> Path:
    return Path(__file__).resolve().parent.parent / "data" / f"instance_{n}.json"
