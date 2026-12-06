# 🌱 Plant Disease Detector: 99% in the lab, 18% in the field

![CI](https://github.com/rouaaa0/plant-disease-detector/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B0-EE4C2C) ![Gradio](https://img.shields.io/badge/demo-Gradio-F97316)

### 🔗 [**Try the live demo →**](https://rouaaaa123-plant-disease-detector.static.hf.space) (runs in your browser, nothing is uploaded)

A deep-learning model that names **38 plant diseases** from a leaf photo and shows **where it looked** to decide.

The interesting part is not the 99%. It's what happened when I tested the model on **real photos taken outdoors**.

![Lab vs field accuracy](reports/figures/lab_vs_field.png)

## 📊 Results

Two test sets that no model ever trained on:
- **Lab**: 8,060 PlantVillage photos (single leaf, plain background, studio light)
- **Field**: 445 leaves cut from PlantDoc photos taken in gardens and fields (clutter, shadows, phone cameras)

| Model | Trained on | Lab accuracy | **Field accuracy** | Field top-3 | Field: sick vs healthy |
|---|---|---|---|---|---|
| Lab-trained | 9.3k lab photos | 98.8% | **18.0%** | 40.7% | 72.6% |
| Field-ready | same + 8.2k field crops, outdoor-style augmentation | 98.2% | **67.4%** | 87.6% | 93.3% |

> In plain words: a model that is right **99 times out of 100** on lab photos is right **less than 1 time in 5** on real photos.
> Adding real-world photos and "outdoor" augmentation lifts that to **2 in 3**, and the right answer is in the **top 3 for 88%** of field photos,
> at a cost of only 0.6 points in the lab.

### Why does the lab model fail?
PlantVillage photos were all taken the same way: one leaf, centered, on a plain grey background. The model can get 99% by learning
"what this dataset looks like" instead of "what this disease looks like". On a photo with soil, other leaves and sunlight, those shortcuts break.

### Where each model looks (Grad-CAM)
![Grad-CAM](reports/figures/gradcam_lab_vs_field.png)

*Selected field photos where the lab-trained model is wrong and the field-ready one is right (illustration, not a random sample; the numbers above are the honest summary).*

## 🚫 "Is this even a leaf?"
A classifier trained on 38 leaf classes **must** pick one of them, even for a selfie or a car.
So before diagnosing, a second tiny model checks whether the photo is a leaf at all (**out-of-distribution detection**):
a logistic regression on the network's 1,280-number embedding, trained on leaves vs everyday objects (Imagenette) and faces (LFW).
The threshold is set on held-out field leaves, and it is tested on **Caltech-101**, which it never saw.

| On photos never used for training | Result |
|---|---|
| Everyday objects rejected (8,262 photos, 95 kinds) | **99.1%** |
| Faces rejected (870 photos) | **100%** |
| Real field leaves still accepted | 95.7% |
| Lab leaves still accepted | 99.5% |

![Leaf check](reports/figures/leafcheck_scores.png)

*First attempt, kept for honesty:* a pure distance check (Mahalanobis distance to the nearest class) rejected only 66% of objects and 52% of faces.
The fine-tuned features push everything towards "leaf"; showing the model examples of "not a leaf" fixed it.
Hardest objects: trilobites, brains and pizzas (13–19% slip through), which, to be fair, have leaf-like textures.

## 🧪 How I kept the evaluation honest
- **Split by leaf, not by photo.** PlantVillage has ~2.5 photos of each physical leaf (54,305 photos of 21,339 leaves).
  A random photo split would put the same leaf in train and test and inflate the score. I used the authors' leaf map so a leaf lives in only one split, and a test checks it.
- **Removed train/test duplicates.** 11 PlantDoc photos appear in both its public train and test sets; I dropped them from training.
- **No model selection on the test sets.** Each model is the last epoch of a fixed schedule.
- **Quality gate in CI:** the build fails if lab accuracy drops below 95% or the field-ready model stops beating the lab-trained one on field photos.

## 🖥️ Demo
![Demo](reports/figures/demo_screenshot.jpg)

The app returns the top 3 diagnoses, a Grad-CAM heat-map, and **warns when it is unsure** (< 50% confidence) instead of pretending.

- **Live, free:** [rouaaaa123-plant-disease-detector.static.hf.space](https://rouaaaa123-plant-disease-detector.static.hf.space).
  The model is exported to **ONNX** and runs **in the visitor's browser** (ONNX Runtime Web), so hosting is a free static page
  and photos never leave the device. The heat-map there is a class activation map (exact for EfficientNet's pooling + linear head).
- **Local Python app (Gradio + Grad-CAM):** `make app` → http://127.0.0.1:7860

## 🏗️ How it works
```
PlantVillage (lab, 54k) ──┐                         ┌──► evaluate: lab test + field test ──► reports/
                          ├─► data.py ─► manifest ──┤
PlantDoc (field, 2.5k) ───┘  (leaf-grouped split,   └──► train.py: EfficientNet-B0 (ImageNet pre-trained)
                              leaf crops, dedup)          fine-tuned on Apple-silicon GPU (MPS)
                                                                   │
                                          app.py (Gradio) ◄── explain.py (Grad-CAM)
```

- **Transfer learning:** EfficientNet-B0 pre-trained on ImageNet (via `timm`), all layers fine-tuned for 4 epochs, AdamW + one-cycle LR, label smoothing.
- **Outdoor-style augmentation:** random crops, rotations, colour jitter, blur and random erasing, to imitate phone photos.
- **Laptop budget:** trained on an M3 MacBook (~30 images/s), so I used 250 lab photos per class. Lab accuracy stayed at 98.8%.

## 🚀 Run it yourself
```bash
make setup      # venv + dependencies
make data       # downloads ~3 GB, builds data/manifest.csv
make train      # both models (~1 h on an M3)
make evaluate   # metrics + charts in reports/
make explain    # Grad-CAM figure
make leafcheck  # "is this a leaf?" check (downloads Caltech-101, Imagenette, LFW)
make test       # unit tests + quality gate
```
Online demo: `make web` (export to ONNX) then `make deploy` (upload to a free static Hugging Face Space, after `hf auth login`).

## ⚠️ Limits
- 67% on field photos is far from production-ready; agronomists should not rely on it.
- PlantDoc covers 27 of the 38 classes, and some classes have only 4–15 field test leaves, so per-class numbers are noisy.
- Field crops come from hand-drawn boxes; a real app would also need to find the leaf in the photo first.

## 📚 Data & credits
- **PlantVillage**: Hughes & Salathé (2015), via [mohanty/PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage), CC BY-SA 3.0.
- **PlantDoc**: Singh et al. (2020), *PlantDoc: A Dataset for Visual Plant Disease Detection*, via [agyaatcoder/PlantDoc](https://huggingface.co/datasets/agyaatcoder/PlantDoc), CC BY 4.0. Demo example images come from its test set.

**Stack:** Python · PyTorch · timm · Grad-CAM · ONNX Runtime Web · scikit-learn · Gradio · pytest · GitHub Actions
