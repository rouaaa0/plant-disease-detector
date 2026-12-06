"""Export the field-ready model to ONNX so it runs inside a web browser.

The exported network returns three things for one 224x224 image:
  * logits   (1, 38)       - one score per class
  * cams     (1, 38, 7, 7) - a heat-map per class
  * leaf     (1,)          - "is this even a leaf?" score (see plantdx/leafcheck.py);
                             compared with leaf_threshold in classes.json

Why the heat-map is exact and cheap here: EfficientNet ends with
"average the 7x7 feature maps, then a linear layer". So the score of class c
is the AVERAGE over the 7x7 grid of  w_c · feature(x, y)  (+ bias).
Computing  w_c · feature(x, y)  per cell, before averaging, tells us how much
each region pushed the score up. That is a Class Activation Map (CAM); for
this kind of head it gives the same map as Grad-CAM (up to scale).

Usage:  .venv/bin/python scripts/export_web.py  -> web/model.onnx, web/classes.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plantdx.evaluate import load_model  # noqa: E402
from plantdx.explain import pretty  # noqa: E402

OUT = ROOT / "web"


class WebModel(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, leaf_weight: np.ndarray, leaf_bias: float):
        super().__init__()
        self.model = model
        self.register_buffer("leaf_weight", torch.from_numpy(leaf_weight).float())
        self.register_buffer("leaf_bias", torch.tensor(float(leaf_bias)))

    def forward(self, x):
        features = self.model.forward_features(x)                    # (1, 1280, 7, 7)
        weight = self.model.classifier.weight                        # (38, 1280)
        cams = torch.einsum("kc,bchw->bkhw", weight, features)       # (1, 38, 7, 7)
        logits = cams.mean(dim=(2, 3)) + self.model.classifier.bias  # same as the normal head
        embedding = features.mean(dim=(2, 3))                         # (1, 1280)
        leaf = embedding @ self.leaf_weight + self.leaf_bias          # (1,)
        return logits, cams, leaf


def main() -> None:
    model, classes = load_model("field_ready", torch.device("cpu"))
    check = np.load(ROOT / "models" / "leafcheck.npz")
    web = WebModel(model, check["weight"], check["bias"]).eval()
    OUT.mkdir(exist_ok=True)
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(web, (dummy,), OUT / "model.onnx", input_names=["image"],
                      output_names=["logits", "cams", "leaf"], opset_version=17, dynamo=False)

    # Check: the ONNX model must give the same answers as PyTorch.
    with torch.no_grad():
        expected = model(dummy).numpy()
    got = ort.InferenceSession(str(OUT / "model.onnx")).run(None, {"image": dummy.numpy()})[0]
    assert np.allclose(expected, got, atol=1e-3), np.abs(expected - got).max()

    labels = [{"id": c, "name": pretty(c), "healthy": "healthy" in c} for c in classes]
    meta = {"leaf_threshold": float(check["threshold"]), "classes": labels}
    (OUT / "classes.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    size = (OUT / "model.onnx").stat().st_size / 1e6
    print(f"Exported web/model.onnx ({size:.1f} MB); matches PyTorch (max diff "
          f"{np.abs(expected - got).max():.2e})")


if __name__ == "__main__":
    main()
