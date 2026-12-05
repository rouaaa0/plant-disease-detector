.PHONY: setup data train evaluate explain app test

setup:     ## create venv and install everything
	python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt && .venv/bin/pip install -e .
data:      ## download PlantVillage (~2.2 GB) + PlantDoc (~1 GB) and build data/manifest.csv
	.venv/bin/python -m plantdx.data
train:     ## train both models (~1h on an M-series Mac)
	.venv/bin/python -m plantdx.train --name lab_only --epochs 3
	.venv/bin/python -m plantdx.train --name field_ready --epochs 3 --strong-aug --with-field
evaluate:  ## lab vs field metrics -> reports/
	.venv/bin/python -m plantdx.evaluate
explain:   ## Grad-CAM figure
	.venv/bin/python -m plantdx.explain
app:       ## http://127.0.0.1:7860
	.venv/bin/python app/app.py
test:
	.venv/bin/pytest -v
