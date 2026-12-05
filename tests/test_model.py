"""Tests for the network, transforms and explainer (random weights, fast)."""

import torch
from PIL import Image

from plantdx.explain import Explainer, pretty
from plantdx.model import build_model, eval_transforms, train_transforms

CLASSES = [f"Plant{i}___Disease{i}" for i in range(5)]


def test_model_outputs_one_score_per_class():
    model = build_model(len(CLASSES), pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, len(CLASSES))


def test_transforms_give_224px_tensors():
    image = Image.new("RGB", (300, 200), "green")
    for tf in (eval_transforms(), train_transforms(), train_transforms(strong=True)):
        assert tf(image).shape == (3, 224, 224)


def test_explainer_returns_sorted_top3_and_heatmap():
    model = build_model(len(CLASSES), pretrained=False)
    preds, heatmap = Explainer(model, CLASSES)(Image.new("RGB", (256, 256), "green"))
    probs = [p for _, p in preds]
    assert len(preds) == 3 and probs == sorted(probs, reverse=True)
    assert heatmap.size == (224, 224)


def test_pretty_names():
    assert pretty("Tomato___Early_blight") == "Tomato · Early blight"
    assert pretty("Pepper,_bell___healthy") == "Pepper (bell) · healthy"
    assert pretty("Corn_(maize)___Common_rust_") == "Corn · Common rust"
