PY ?= python3
INSTANCE ?= data/instance_15.json

.PHONY: install gen run test exp plots all clean

install:          ## instala dependencias
	$(PY) -m pip install -r requirements.txt

gen:              ## genera data/instance_{10,15,20,25}.json
	$(PY) scripts/gen_instances.py

run:              ## ejecuta los 4 algoritmos sobre INSTANCE y dibuja mapa + frontera
	$(PY) main.py $(INSTANCE) --plot

test:             ## tests unitarios y de integración
	$(PY) -m pytest

exp:              ## 4 instancias x 4 algoritmos x 5 réplicas (~25 min)
	$(PY) experiments.py --reps 5 --time-limit 60

plots:            ## gráficas de la memoria a partir de results/experiments.json
	$(PY) plots.py

all: gen test exp plots

clean:
	rm -rf __pycache__ */__pycache__ .pytest_cache results/*_run.json results/*_map.png
