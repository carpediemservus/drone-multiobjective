# Planificación multiobjetivo de rutas de drones en entornos urbanos

Actividad 2 de *Diseño Avanzado de Algoritmos*. Autor: Jesús Belmonte Miñano.

Un dron sale del hub, visita N destinos una sola vez y vuelve, sin atravesar zonas
no-fly (polígonos) y recargando batería cuando la necesita. Se minimizan a la vez la
distancia total, el riesgo acumulado al sobrevolar zonas sensibles y el número de
paradas de recarga. Se comparan tres enfoques (más NSGA-II como referencia extra):

| Carpeta | Algoritmo | Idea |
|---|---|---|
| `exact_bb/` | Branch & Bound multiobjetivo | DFS con poda por dominancia de una cota inferior vectorial (MST de distancia, MST de riesgo relajado y cota de recargas por energía) |
| `geo_heuristic/` | Heurística geométrica | Grafo de visibilidad + barrido angular / vecino más próximo + eliminación de cruces (test de intersección de segmentos) + 2-opt |
| `metaheuristic/sa.py` | Simulated Annealing multiobjetivo | Recocido por vectores de pesos con archivo externo de Pareto |
| `metaheuristic/nsga2.py` | NSGA-II | Ordenación no dominada + crowding, cruce OX (mismo presupuesto que el SA) |

`common/` contiene la geometría (orientación, intersección de segmentos, punto en
polígono), el grafo de visibilidad con caminos geodésicos, el decodificador de batería y
las métricas de Pareto (hipervolumen 2D/3D y diversidad).

## Uso

Requiere Python 3.10+ y `matplotlib`/`numpy` (solo para las gráficas).

```bash
pip install -r requirements.txt
make gen        # genera data/instance_{10,15,20,25}.json (deterministas)
make run        # los 4 algoritmos sobre data/instance_15.json + mapa y frontera
make test       # 23 tests (incluye B&B frente a fuerza bruta)
make exp        # 4 instancias x 4 algoritmos x 5 réplicas (~25 min)
make plots      # figuras de la memoria en results/
```

Ejecución de una instancia concreta:

```bash
python main.py data/instance_20.json --algo sa --seed 3 --plot
python main.py mi_instancia.json --algo bb --time-limit 120
```

## Formato de instancia (`.json`)

```json
{
  "name": "instance_10",
  "hub": {"id": 0, "x": 50, "y": 50},
  "deliveries": [{"id": 1, "x": 12.3, "y": 80.1}, ...],
  "stations":   [{"id": 11, "x": 70.0, "y": 30.2}, ...],
  "nofly":      [{"id": 0, "vertices": [[20, 20], [30, 20], [30, 30], [20, 30]]}, ...],
  "sensitive":  [{"x": 40, "y": 60, "sigma": 8.0, "weight": 0.9}, ...],
  "battery":    {"capacity": 103.43, "consumption_per_unit": 1.0}
}
```

Los destinos tienen ids 1..N y las estaciones N+1..N+S. El hub también tiene cargador.

## Dataset

| Instancia | N | Estaciones | No-fly | Zonas sensibles | Batería |
|---|---|---|---|---|---|
| `instance_10.json` | 10 | 3 | 3 | 3 | 103.43 |
| `instance_15.json` | 15 | 4 | 3 | 3 | 116.90 |
| `instance_20.json` | 20 | 4 | 4 | 4 | 131.50 |
| `instance_25.json` | 25 | 5 | 4 | 4 | 126.36 |

## Resultados

`results/experiments.json` guarda todas las ejecuciones (fronteras incluidas),
`results/summary.csv` el resumen y `results/fronts/reference_N.json` la frontera de
referencia de cada instancia (unión no dominada de todo lo encontrado).

![comparación](results/fig_comparison.png)

Resumen: el B&B obtiene la frontera exacta de N=10 en menos de 1 s, pero a partir de
N=15 agota el límite de 60 s y pasa a comportarse como un método *anytime*. La heurística
geométrica es la más rápida (0,01-0,15 s) y encuentra muy bien el extremo de mínima
distancia, pero da fronteras pobres. SA y NSGA-II cubren mejor la zona de bajo riesgo;
el SA es unas 12 veces más rápido que NSGA-II con el mismo número de evaluaciones.
El análisis completo está en la memoria (`docs/memoria.pdf`).

## Licencia

MIT
