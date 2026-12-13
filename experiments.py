"""Experimentación completa: 4 instancias x 4 algoritmos x 5 réplicas.

* Tiempo: media y desviación de 5 réplicas (semillas 0..4) sin
  instrumentación.
* Memoria pico: una ejecución adicional por (algoritmo, instancia) con
  ``tracemalloc`` (se separa porque tracemalloc ralentiza 2-3x).
* Calidad: para cada instancia se une la frontera de todas las ejecuciones
  y se normalizan los objetivos con su ideal y nadir. Sobre esa escala
  común se calculan HV 2D (distancia, riesgo), HV 3D (con recargas) y
  diversidad (distancia media entre pares de soluciones).

Uso:  python experiments.py [--reps 5] [--time-limit 60] [--n 10 15 20 25]
Salida: results/experiments.json, results/summary.csv, results/fronts/*.json
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.model import load_problem  # noqa: E402
from common.pareto import (  # noqa: E402
    diversity,
    hypervolume_2d,
    hypervolume_3d,
    normalizer,
    pareto_filter,
)
from main import ALGOS, run_algo  # noqa: E402

ROOT = Path(__file__).resolve().parent


def measure_memory(key, problem, time_limit):
    tracemalloc.start()
    run_algo(key, problem, seed=0, time_limit=time_limit)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def front_metrics(front, norm):
    pts3 = [norm(s["obj"]) for s in front]
    f2 = pareto_filter([{"obj": p} for p in pts3], dims=2)
    return {
        "size": len(front),
        "hv2d": hypervolume_2d([s["obj"] for s in f2]),
        "hv3d": hypervolume_3d(pts3),
        "diversity": diversity(pts3),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--n", type=int, nargs="+", default=[10, 15, 20, 25])
    ap.add_argument("--algos", nargs="+", default=list(ALGOS))
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    (out / "fronts").mkdir(parents=True, exist_ok=True)

    runs = []  # una entrada por ejecución
    memory = {}
    for n in args.n:
        problem = load_problem(ROOT / "data" / f"instance_{n}.json")
        print(f"\n=== N={n} ===", flush=True)
        for key in args.algos:
            for rep in range(args.reps):
                front, stats, secs = run_algo(key, problem, seed=rep, time_limit=args.time_limit)
                runs.append({"n": n, "algo": key, "rep": rep, "time": secs, "stats": stats,
                             "front": [{"seq": s["seq"], "obj": list(s["obj"])} for s in front]})
                print(f"  {key:6s} rep={rep} t={secs:7.2f}s |F|={len(front):3d} {stats}", flush=True)
            memory[(n, key)] = measure_memory(key, problem, args.time_limit)
            print(f"  {key:6s} memoria pico={memory[(n, key)] / 1024:.1f} KB", flush=True)

    # --- métricas con normalización común por instancia -------------------
    summary = []
    reference = {}
    for n in args.n:
        rn = [r for r in runs if r["n"] == n]
        all_sols = [s for r in rn for s in r["front"]]
        ref_front = pareto_filter(all_sols)
        norm = normalizer([s["obj"] for s in all_sols])
        ref_m = front_metrics(ref_front, norm)
        reference[n] = {"front": ref_front, "metrics": ref_m,
                        "ideal": norm.lo, "nadir": norm.hi}
        (out / "fronts" / f"reference_{n}.json").write_text(json.dumps(ref_front, indent=1))
        for r in rn:
            r["metrics"] = front_metrics(r["front"], norm)
            r["metrics"]["hv3d_ratio"] = r["metrics"]["hv3d"] / ref_m["hv3d"] if ref_m["hv3d"] else 0
            r["metrics"]["in_reference"] = sum(
                1 for s in r["front"] if any(tuple(s["obj"]) == tuple(t["obj"]) for t in ref_front))
        for key in args.algos:
            rr = [r for r in rn if r["algo"] == key]

            def ms(f, rr=rr):
                vals = [f(r) for r in rr]
                return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)

            row = {"n": n, "algo": key, "label": ALGOS[key][0],
                   "mem_peak_kb": memory[(n, key)] / 1024}
            for name, f in [("time", lambda r: r["time"]),
                            ("size", lambda r: r["metrics"]["size"]),
                            ("hv2d", lambda r: r["metrics"]["hv2d"]),
                            ("hv3d", lambda r: r["metrics"]["hv3d"]),
                            ("hv3d_ratio", lambda r: r["metrics"]["hv3d_ratio"]),
                            ("diversity", lambda r: r["metrics"]["diversity"]),
                            ("best_d", lambda r: min(s["obj"][0] for s in r["front"])),
                            ("best_r", lambda r: min(s["obj"][1] for s in r["front"])),
                            ("min_k", lambda r: min(s["obj"][2] for s in r["front"])),
                            ("in_ref", lambda r: r["metrics"]["in_reference"])]:
                m, s = ms(f)
                row[f"{name}_mean"], row[f"{name}_std"] = m, s
            if key == "bb":
                row["bb_complete"] = all(r["stats"].get("complete") for r in rr)
                row["bb_nodes"] = st.mean(r["stats"]["nodes"] for r in rr)
            summary.append(row)
        print(f"N={n}: frontera de referencia {len(ref_front)} puntos, "
              f"HV3D={ref_m['hv3d']:.4f}")

    data = {"config": vars(args), "summary": summary, "runs": runs,
            "reference": {str(k): {"size": len(v["front"]), "metrics": v["metrics"],
                                   "ideal": v["ideal"], "nadir": v["nadir"]}
                          for k, v in reference.items()}}
    (out / "experiments.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        fields = []
        for row in summary:
            fields += [k for k in row if k not in fields]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary)
    print(f"\nGuardado {out / 'experiments.json'} y {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
