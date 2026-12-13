"""Gráficas a partir de results/experiments.json.

* results/fig_comparison.png  (a) tiempo vs N en escala log, (b) hipervolumen
  por técnica, (c) diversidad de la frontera.
* results/fig_fronts.png      fronteras distancia-riesgo por instancia.
* results/fig_map.png         mapa de la instancia N=15 con la ruta de
  menor distancia y una de menor riesgo.

Uso:  python plots.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent
ORDER = ["bb", "geo", "sa", "nsga2"]
LABEL = {"bb": "Branch & Bound", "geo": "Heurística geométrica",
         "sa": "Simulated Annealing", "nsga2": "NSGA-II"}
COLOR = {"bb": "#0072B2", "geo": "#E69F00", "sa": "#009E73", "nsga2": "#CC79A7"}
MARK = {"bb": "s", "geo": "^", "sa": "o", "nsga2": "D"}
KMARK = {0: "o", 1: "o", 2: "s", 3: "o", 4: "^", 5: "D", 6: "v", 7: "P", 8: "X"}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "savefig.dpi": 200})


def _load():
    return json.loads((ROOT / "results" / "experiments.json").read_text(encoding="utf-8"))


def _rows(data, algo):
    return sorted((r for r in data["summary"] if r["algo"] == algo), key=lambda r: r["n"])


def plot_comparison(data, path):
    algos = [a for a in ORDER if any(r["algo"] == a for r in data["summary"])]
    Ns = sorted({r["n"] for r in data["summary"]})
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.7))
    for a in algos:
        rr = _rows(data, a)
        ax[0].errorbar([r["n"] for r in rr], [r["time_mean"] for r in rr],
                       yerr=[r["time_std"] for r in rr], marker=MARK[a], color=COLOR[a],
                       label=LABEL[a], capsize=3, lw=1.6)
    ax[0].set_yscale("log")
    ax[0].set_xticks(Ns)
    ax[0].set_xlabel("N (destinos)")
    ax[0].set_ylabel("tiempo medio (s, log)")
    ax[0].set_title("(a) Tiempo vs N")
    tl = data["config"]["time_limit"]
    ax[0].axhline(tl, color="grey", ls=":", lw=1)
    ax[0].text(Ns[0], tl * 1.15, f"límite B&B = {tl:g} s", fontsize=8, color="grey")

    x = np.arange(len(Ns))
    w = 0.8 / len(algos)
    for i, a in enumerate(algos):
        rr = _rows(data, a)
        ax[1].bar(x + i * w, [r["hv2d_mean"] for r in rr], w, yerr=[r["hv2d_std"] for r in rr],
                  color=COLOR[a], label=LABEL[a], capsize=2)
        ax[2].bar(x + i * w, [r["diversity_mean"] for r in rr], w,
                  yerr=[r["diversity_std"] for r in rr], color=COLOR[a], capsize=2)
    for k, t, yl in [(1, "(b) Hipervolumen (distancia, riesgo)", "HV normalizado"),
                     (2, "(c) Diversidad de la frontera", "distancia media entre pares")]:
        ax[k].set_xticks(x + w * (len(algos) - 1) / 2)
        ax[k].set_xticklabels([f"N={n}" for n in Ns])
        ax[k].set_title(t)
        ax[k].set_ylabel(yl)
        ax[k].grid(axis="x", visible=False)
    ref = [data["reference"][str(n)]["metrics"]["hv2d"] for n in Ns]
    for i, v in enumerate(ref):
        ax[1].hlines(v, x[i] - w / 2, x[i] + w * (len(algos) - 0.5), color="black", lw=1, ls="--")
    ax[1].plot([], [], color="black", ls="--", lw=1, label="frontera de referencia")
    h, lab = ax[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_fronts(data, path, rep=0):
    Ns = sorted({r["n"] for r in data["summary"]})
    fig, axes = plt.subplots(1, len(Ns), figsize=(13, 3.3))
    for ax, n in zip(axes, Ns):
        for a in ORDER:
            runs = [r for r in data["runs"] if r["n"] == n and r["algo"] == a and r["rep"] == rep]
            if not runs:
                continue
            pts = sorted(s["obj"] for s in runs[0]["front"])
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=16, marker=MARK[a],
                       color=COLOR[a], alpha=0.8, label=LABEL[a], edgecolor="none")
        ax.set_title(f"N={n}")
        ax.set_xlabel("distancia")
    axes[0].set_ylabel("riesgo")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Fronteras no dominadas (réplica {rep}); cada punto puede tener distinto nº de recargas",
                 fontsize=9, y=1.0)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _draw_map(ax, problem, routes):
    xs = np.linspace(0, 100, 160)
    X, Y = np.meshgrid(xs, xs)
    Z = np.zeros_like(X)
    for z in problem.zones:
        Z += z["weight"] * np.exp(-((X - z["x"]) ** 2 + (Y - z["y"]) ** 2) / (2 * z["sigma"] ** 2))
    ax.contourf(X, Y, Z, levels=12, cmap="Reds", alpha=0.45)
    for poly in problem.polygons:
        p = np.array(poly + [poly[0]])
        ax.fill(p[:, 0], p[:, 1], color="#333333", alpha=0.85)
    for (pts, color, label) in routes:
        a = np.array(pts)
        ax.plot(a[:, 0], a[:, 1], color=color, lw=1.6, label=label)
    P = problem.points
    N = problem.N
    ax.scatter([P[i][0] for i in range(1, N + 1)], [P[i][1] for i in range(1, N + 1)],
               s=22, color="#0072B2", zorder=5, label="destino")
    ax.scatter([P[i][0] for i in range(N + 1, len(P))], [P[i][1] for i in range(N + 1, len(P))],
               s=60, marker="P", color="#009E73", zorder=5, label="estación de recarga")
    ax.scatter([P[0][0]], [P[0][1]], s=110, marker="*", color="black", zorder=6, label="hub")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")
    ax.grid(False)


def plot_map_and_front(problem, results, path):
    """Mapa + frontera para la salida de ``main.py --plot``."""
    sols = [s for r in results.values() for s in r["front"]]
    best_d = min(sols, key=lambda s: s["obj"][0])
    best_r = min(sols, key=lambda s: s["obj"][1])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    routes = [(problem.route_polyline(best_d["seq"])[0], "#0072B2",
               f"mín. distancia ({best_d['obj'][0]:.0f}, r={best_d['obj'][1]:.1f}, k={best_d['obj'][2]})"),
              (problem.route_polyline(best_r["seq"])[0], "#D55E00",
               f"mín. riesgo ({best_r['obj'][0]:.0f}, r={best_r['obj'][1]:.1f}, k={best_r['obj'][2]})")]
    _draw_map(ax[0], problem, routes)
    ax[0].legend(fontsize=7, loc="upper left", framealpha=0.9)
    for k, r in results.items():
        pts = [s["obj"] for s in r["front"]]
        ax[1].scatter([p[0] for p in pts], [p[1] for p in pts], marker=MARK[k], color=COLOR[k],
                      label=LABEL[k], s=18)
    ax[1].set_xlabel("distancia")
    ax[1].set_ylabel("riesgo")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_map(data, path, n=15):
    from common.model import load_problem
    problem = load_problem(ROOT / "data" / f"instance_{n}.json")
    ref = json.loads((ROOT / "results" / "fronts" / f"reference_{n}.json").read_text())
    best_d = min(ref, key=lambda s: (s["obj"][0], s["obj"][1]))
    best_r = min(ref, key=lambda s: (s["obj"][1], s["obj"][0]))
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1, 1.05]})
    routes = [(problem.route_polyline(best_d["seq"])[0], "#0072B2",
               f"mín. distancia: d={best_d['obj'][0]:.0f}, r={best_d['obj'][1]:.1f}, k={best_d['obj'][2]}"),
              (problem.route_polyline(best_r["seq"])[0], "#D55E00",
               f"mín. riesgo: d={best_r['obj'][0]:.0f}, r={best_r['obj'][1]:.1f}, k={best_r['obj'][2]}")]
    _draw_map(ax[0], problem, routes)
    ax[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2,
                 frameon=False)
    ax[0].set_title(f"(a) Instancia N={n}: zonas no-fly (gris) y riesgo (rojo)", fontsize=9)
    ks = sorted({s["obj"][2] for s in ref})
    cmap = plt.get_cmap("viridis", len(ks))
    for i, k in enumerate(ks):
        pts = [s["obj"] for s in ref if s["obj"][2] == k]
        ax[1].scatter([p[0] for p in pts], [p[1] for p in pts], color=cmap(i), s=22,
                      marker=KMARK.get(k, "o"), label=f"{k} recargas")
    ax[1].set_xlabel("distancia")
    ax[1].set_ylabel("riesgo")
    ax[1].set_title(f"(b) Frontera de referencia N={n} ({len(ref)} soluciones)", fontsize=9)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    data = _load()
    out = ROOT / "results"
    for p in [plot_comparison(data, out / "fig_comparison.png"),
              plot_fronts(data, out / "fig_fronts.png"),
              plot_map(data, out / "fig_map.png")]:
        print("Guardado", p)


if __name__ == "__main__":
    main()
