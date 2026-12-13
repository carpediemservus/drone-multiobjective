"""CLI principal.

Ejemplos:
    python main.py data/instance_15.json                 # los 4 algoritmos
    python main.py data/instance_10.json --algo bb --time-limit 30
    python main.py data/instance_20.json --algo sa --seed 3 --plot
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.model import load_problem  # noqa: E402
from exact_bb.solver import solve as bb_solve  # noqa: E402
from geo_heuristic.solver import solve as geo_solve  # noqa: E402
from metaheuristic.nsga2 import solve as nsga2_solve  # noqa: E402
from metaheuristic.sa import solve as sa_solve  # noqa: E402

ALGOS = {
    "bb": ("Branch & Bound", bb_solve),
    "geo": ("Heurística geométrica", geo_solve),
    "sa": ("Simulated Annealing", sa_solve),
    "nsga2": ("NSGA-II", nsga2_solve),
}


def run_algo(key, problem, seed=0, time_limit=60.0):
    """Ejecuta un algoritmo y devuelve (frontera, stats, segundos)."""
    fn = ALGOS[key][1]
    kwargs = {"seed": seed}
    if key == "bb":
        kwargs["time_limit"] = time_limit
    t0 = time.perf_counter()
    front, stats = fn(problem, **kwargs)
    return front, stats, time.perf_counter() - t0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Rutas multiobjetivo de drones")
    ap.add_argument("instance", help="fichero .json de instancia")
    ap.add_argument("--algo", default="all", choices=["all", *ALGOS])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-limit", type=float, default=60.0, help="límite del B&B (s)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--plot", action="store_true", help="dibuja mapa y frontera")
    args = ap.parse_args(argv)

    problem = load_problem(args.instance)
    print(f"Instancia {problem.name}: N={problem.N} estaciones={problem.S} "
          f"no-fly={len(problem.polygons)} B={problem.capacity} "
          f"grafo de visibilidad={problem.vis_nodes} nodos/{problem.vis_edges} aristas")
    keys = list(ALGOS) if args.algo == "all" else [args.algo]
    results = {}
    for k in keys:
        front, stats, secs = run_algo(k, problem, args.seed, args.time_limit)
        front.sort(key=lambda s: s["obj"])
        print(f"\n== {ALGOS[k][0]} ==  t={secs:.2f}s  |F|={len(front)}  {stats}")
        for s in front[:8]:
            d, r, kk = s["obj"]
            print(f"   dist={d:8.2f}  riesgo={r:7.2f}  recargas={kk}")
        if len(front) > 8:
            print(f"   ... ({len(front) - 8} más)")
        results[k] = {"time": secs, "stats": stats,
                      "front": [{"seq": s["seq"], "obj": list(s["obj"])} for s in front]}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fp = out / f"{problem.name}_run.json"
    fp.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"\nGuardado {fp}")
    if args.plot:
        from plots import plot_map_and_front
        png = plot_map_and_front(problem, results, out / f"{problem.name}_map.png")
        print(f"Gráfica {png}")


if __name__ == "__main__":
    main()
