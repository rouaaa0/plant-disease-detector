#!/usr/bin/env bash
# Assemble a folder ready to upload to a free Hugging Face Space (Gradio SDK).
# Usage: bash scripts/build_space.sh   -> creates ./space/
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf space && mkdir -p space/models
cp -r src/plantdx space/plantdx
cp app/app.py space/app.py
cp -r app/examples space/examples
cp models/field_ready.pt space/models/
# In the Space everything sits at the top level, so adjust the two paths in app.py.
sed -i.bak 's|ROOT = Path(__file__).resolve().parents\[1\]|ROOT = Path(__file__).resolve().parent|; s|ROOT / "src"|ROOT|; s|ROOT / "app" / "examples"|ROOT / "examples"|' space/app.py && rm space/app.py.bak
# plantdx.config looks for models/ two folders up; point it at the Space root instead.
sed -i.bak 's|ROOT = Path(__file__).resolve().parents\[2\]|ROOT = Path(__file__).resolve().parents[1]|' space/plantdx/config.py && rm space/plantdx/config.py.bak
cat > space/requirements.txt <<'REQ'
torch
torchvision
timm
grad-cam
pandas
scikit-learn
matplotlib
REQ
cat > space/README.md <<'MD'
---
title: Plant Disease Detector
emoji: 🌱
colorFrom: green
colorTo: yellow
sdk: gradio
app_file: app.py
pinned: false
license: mit
---
Upload a leaf photo: the model names one of 38 plant-disease classes and shows where it looked (Grad-CAM).
MD
echo "Space folder ready: ./space"
