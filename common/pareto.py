"""Dominancia de Pareto, archivo no dominado, hipervolumen y diversidad.

Las soluciones se representan como dicts ``{"seq": [...], "obj": (d, r, k)}``
donde d = distancia, r = riesgo y k = número de paradas de recarga.
"""
from __future__ import annotations

import math


def dominates(a, b) -> bool:
    """a domina a b (minimización): no peor en todo y mejor en algo."""
    better = False
    for x, y in zip(a, b):
        if x > y + 1e-12:
            return False
        if x < y - 1e-12:
            better = True
    return better


def weakly_dominates(a, b) -> bool:
    return all(x <= y + 1e-12 for x, y in zip(a, b))


class Archive:
    """Archivo externo de soluciones no dominadas (sin duplicados)."""

    def __init__(self):
        self.items = []

    def add(self, seq, obj) -> bool:
        for it in self.items:
            if weakly_dominates(it["obj"], obj):
                return False
        self.items = [it for it in self.items if not dominates(obj, it["obj"])]
        self.items.append({"seq": list(seq), "obj": tuple(obj)})
        return True

    def dominated_by_archive(self, lb) -> bool:
        """True si algún punto del archivo domina débilmente el vector lb
        (se usa en la poda del B&B multiobjetivo)."""
        return any(weakly_dominates(it["obj"], lb) for it in self.items)

    def __len__(self):
        return len(self.items)


def pareto_filter(sols, dims=3):
    """Subconjunto no dominado considerando las ``dims`` primeras
    componentes de ``obj``."""
    arch = []
    for s in sols:
        o = s["obj"][:dims]
        if any(weakly_dominates(t["obj"][:dims], o) for t in arch):
            continue
        arch = [t for t in arch if not dominates(o, t["obj"][:dims])]
        arch.append(s)
    return arch


# ---------------------------------------------------------------------------
# Métricas (sobre objetivos normalizados a [0, 1])
# ---------------------------------------------------------------------------

def normalizer(points):
    """Devuelve una función que normaliza con el ideal y el nadir del
    conjunto ``points``. Se calcula una vez por instancia con la unión de
    todas las fronteras para que las métricas sean comparables."""
    dims = len(points[0])
    lo = [min(p[i] for p in points) for i in range(dims)]
    hi = [max(p[i] for p in points) for i in range(dims)]
    span = [(b - a) if b - a > 1e-12 else 1.0 for a, b in zip(lo, hi)]

    def f(p):
        return tuple((p[i] - lo[i]) / span[i] for i in range(dims))

    f.lo, f.hi = lo, hi
    return f


def hypervolume_2d(points, ref=(1.1, 1.1)) -> float:
    """Área dominada por ``points`` (2 objetivos) y acotada por ``ref``."""
    pts = sorted({(p[0], p[1]) for p in points if p[0] < ref[0] and p[1] < ref[1]})
    hv, best_y = 0.0, ref[1]
    for x, y in pts:
        if y < best_y:
            hv += (ref[0] - x) * (best_y - y)
            best_y = y
    return hv


def hypervolume_3d(points, ref=(1.1, 1.1, 1.1)) -> float:
    """Volumen dominado en 3 objetivos por barrido en la tercera
    coordenada (exacto; el tercer objetivo, recargas, toma pocos valores)."""
    pts = [p for p in points if all(p[i] < ref[i] for i in range(3))]
    if not pts:
        return 0.0
    zs = sorted({p[2] for p in pts})
    vol = 0.0
    for i, z in enumerate(zs):
        z_next = zs[i + 1] if i + 1 < len(zs) else ref[2]
        layer = [p for p in pts if p[2] <= z]
        vol += hypervolume_2d(layer, ref[:2]) * (z_next - z)
    return vol


def diversity(points) -> float:
    """Distancia euclídea media entre todos los pares de soluciones de la
    frontera (en el espacio normalizado)."""
    pts = list({tuple(p) for p in points})
    m = len(pts)
    if m < 2:
        return 0.0
    tot = 0.0
    for i in range(m):
        for j in range(i + 1, m):
            tot += math.dist(pts[i], pts[j])
    return tot / (m * (m - 1) / 2)
