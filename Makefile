.PHONY: setup data train evaluate explain leafcheck app web deploy test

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
web:       ## export the model to ONNX for the in-browser demo (web/)
	.venv/bin/python scripts/export_web.py
deploy:    ## upload web/ to a free static Hugging Face Space
	.venv/bin/python scripts/deploy_web.py
leafcheck: ## train + test the "is this a leaf?" check (downloads ~650 MB of non-leaf photos)
	.venv/bin/python -m plantdx.leafcheck
