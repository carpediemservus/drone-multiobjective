"""Generador de instancias sintéticas reproducibles.

Cada instancia tiene: hub central, N destinos, S estaciones de recarga,
3-4 zonas no-fly (polígonos convexos) y zonas sensibles (núcleos de riesgo).
La capacidad de batería se fija como la mínima que garantiza que cualquier
orden de visita es factible con la política de recarga del decodificador
(ver memoria, sección 2), con un 5 % de holgura.

Uso:  python scripts/gen_instances.py [--out data]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.geometry import point_in_polygon, point_polygon_distance  # noqa: E402
from common.model import Problem  # noqa: E402

AREA = 100.0
CONFIG = {  # N: (semilla, estaciones, zonas no-fly, zonas sensibles)
    10: (11, 3, 3, 3),
    15: (22, 4, 3, 3),
    20: (33, 4, 4, 4),
    25: (44, 5, 4, 4),
}


def _polygon(rng, cx, cy, r):
    k = rng.randint(4, 7)
    base = rng.uniform(0, 2 * math.pi)
    angs = sorted(base + 2 * math.pi * i / k + rng.uniform(-0.25, 0.25) for i in range(k))
    rad = [r * rng.uniform(0.75, 1.0) for _ in range(k)]
    return [[round(cx + q * math.cos(a), 3), round(cy + q * math.sin(a), 3)]
            for a, q in zip(angs, rad)]


def _free(p, polys, margin):
    return all(not point_in_polygon(p, q) and point_polygon_distance(p, q) > margin
               for q in polys)


def generate(n, seed, n_st, n_poly, n_zones):
    rng = random.Random(seed)
    hub = (AREA / 2, AREA / 2)
    polys = []
    while len(polys) < n_poly:
        r = rng.uniform(6, 11)
        cx, cy = rng.uniform(15, AREA - 15), rng.uniform(15, AREA - 15)
        if math.dist((cx, cy), hub) < r + 6:
            continue
        if any(math.dist((cx, cy), (sum(v[0] for v in q) / len(q),
                                    sum(v[1] for v in q) / len(q))) < r + 14 for q in polys):
            continue
        polys.append(_polygon(rng, cx, cy, r))
    tpolys = [[tuple(v) for v in q] for q in polys]

    def sample(margin=2.0):
        while True:
            p = (rng.uniform(4, AREA - 4), rng.uniform(4, AREA - 4))
            if _free(p, tpolys, margin):
                return (round(p[0], 3), round(p[1], 3))

    deliveries = []
    while len(deliveries) < n:
        p = sample()
        if all(math.dist(p, q) > 3 for q in deliveries) and math.dist(p, hub) > 3:
            deliveries.append(p)
    # Estaciones repartidas: una por sector angular alrededor del hub
    stations = []
    for i in range(n_st):
        a0 = 2 * math.pi * i / n_st
        while True:
            a = a0 + rng.uniform(-0.4, 0.4)
            q = rng.uniform(22, 38)
            p = (hub[0] + q * math.cos(a), hub[1] + q * math.sin(a))
            if 3 < p[0] < AREA - 3 and 3 < p[1] < AREA - 3 and _free(p, tpolys, 2.0):
                stations.append((round(p[0], 3), round(p[1], 3)))
                break
    zones = []
    for _ in range(n_zones):
        p = sample(0.0)
        zones.append({"x": p[0], "y": p[1], "sigma": round(rng.uniform(6, 11), 2),
                      "weight": round(rng.uniform(0.6, 1.0), 2)})

    inst = {
        "name": f"instance_{n}",
        "area": [AREA, AREA],
        "hub": {"id": 0, "x": hub[0], "y": hub[1]},
        "deliveries": [{"id": i + 1, "x": x, "y": y} for i, (x, y) in enumerate(deliveries)],
        "stations": [{"id": n + 1 + i, "x": x, "y": y} for i, (x, y) in enumerate(stations)],
        "nofly": [{"id": i, "vertices": v} for i, v in enumerate(polys)],
        "sensitive": zones,
        "battery": {"capacity": 1.0, "consumption_per_unit": 1.0},
    }
    # Capacidad mínima que garantiza factibilidad de cualquier orden:
    # B >= E[s*(p)][q] + reserva(q) para todo par de puntos (p, q), con s*(p)
    # el cargador más cercano a p.
    prob = Problem(inst)
    pois = list(range(n + 1))
    need = 0.0
    for p in pois:
        sp = min(prob.stations, key=lambda s: prob.E[p][s])
        for q in pois:
            if q != p:
                need = max(need, prob.E[sp][q] + prob.reserve[q], prob.E[p][q] if p == 0 else 0)
    inst["battery"]["capacity"] = round(need * 1.05, 2)
    return inst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for n, (seed, st, npoly, nz) in CONFIG.items():
        inst = generate(n, seed, st, npoly, nz)
        (out / f"instance_{n}.json").write_text(json.dumps(inst, indent=2), encoding="utf-8")
        print(f"{out}/instance_{n}.json  N={n}  estaciones={st}  no-fly={npoly}  "
              f"B={inst['battery']['capacity']}")


if __name__ == "__main__":
    main()
