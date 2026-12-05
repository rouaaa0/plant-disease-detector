"""Grad-CAM: a heat-map of WHERE in the photo the model looked to decide.

If the hot area sits on the spots of the leaf, the model reasons like a
plant doctor. If it sits on the background, it learned a shortcut.

Usage:
    python -m plantdx.explain --model field_ready
"""

import argparse

import matplotlib
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from plantdx.config import FIGURES_DIR, ROOT, SEED
from plantdx.dataset import load_manifest

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def pretty(label: str) -> str:
    """'Tomato___Early_blight' -> 'Tomato · Early blight'"""
    plant, disease = label.split("___")
    plant = plant.split("_(")[0].replace(",_bell", " (bell)").replace("_", " ")
    return f"{plant} · {disease.replace('_', ' ').strip()}"


class Explainer:
    """Wraps a trained model: predict + Grad-CAM heat-map for one image."""

    def __init__(self, model: torch.nn.Module, classes: list[str]):
        from plantdx.model import eval_transforms  # local import keeps module import light

        self.model = model.cpu().eval()  # Grad-CAM hooks are simplest on CPU
        self.classes = classes
        self.tf = eval_transforms()
        # Last convolutional layer: it still "sees" positions in the image,
        # but already understands high-level shapes like lesions.
        self.cam = GradCAM(model=self.model, target_layers=[self.model.conv_head])

    def __call__(self, image: Image.Image, top_k: int = 3):
        image = image.convert("RGB")
        x = self.tf(image).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(self.model(x), dim=1)[0]
        top = torch.topk(probs, top_k)
        predictions = [(self.classes[i], float(p)) for p, i in zip(top.values, top.indices)]

        heat = self.cam(input_tensor=x, targets=None)[0]  # None = explain the top prediction
        # Same resize+crop as the model input, so the heat-map lines up.
        shown = self.tf.transforms[1](self.tf.transforms[0](image))  # Resize, then CenterCrop
        overlay = show_cam_on_image(np.asarray(shown) / 255.0, heat, use_rgb=True, image_weight=0.55)
        return predictions, Image.fromarray(overlay)


def main() -> None:
    """Same field photos, two models: where does each one look?"""
    from plantdx.evaluate import load_model

    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=4)
    args = parser.parse_args()

    names = {"lab_only": "Lab-trained", "field_ready": "Field-ready"}
    explainers = {}
    for name in names:
        model, classes = load_model(name, torch.device("cpu"))
        explainers[name] = Explainer(model, classes)

    # Pick diseased field photos (one per disease) where the two models disagree:
    # the lab model is wrong and the field-ready one is right. These are
    # illustrations of the failure mode, not a random sample (see metrics.json).
    df = load_manifest("plantdoc", "test")
    df = df[~df.label.str.contains("healthy")].sample(frac=1, random_state=SEED)
    picked, seen = [], set()
    for row in df.itertuples():
        if row.label in seen:
            continue
        image = Image.open(ROOT / row.path).convert("RGB")
        if min(image.size) < 150:
            continue
        results = {n: e(image) for n, e in explainers.items()}
        if results["lab_only"][0][0][0] != row.label and results["field_ready"][0][0][0] == row.label:
            picked.append((row, image, results))
            seen.add(row.label)
        if len(picked) == args.n:
            break

    fig, axes = plt.subplots(3, args.n, figsize=(3.3 * args.n, 10.5))
    crop = explainers["lab_only"].tf
    for col, (row, image, results) in enumerate(picked):
        axes[0, col].imshow(crop.transforms[1](crop.transforms[0](image)))
        axes[0, col].set_title(f"Real photo\n{pretty(row.label)}", fontsize=10)
        for r, name in enumerate(names, start=1):
            preds, overlay = results[name]
            label, prob = preds[0]
            mark = "✓" if label == row.label else "✗"
            axes[r, col].imshow(overlay)
            axes[r, col].set_title(f"{names[name]}: {mark} {pretty(label)}\n({prob:.0%} sure)",
                                   fontsize=9, color="#1b7f4b" if mark == "✓" else "#c0392b")
        for ax in axes[:, col]:
            ax.axis("off")
    fig.suptitle("Where each model looks (Grad-CAM) on real field photos", fontsize=14)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "gradcam_lab_vs_field.png", dpi=160)
    print("Saved reports/figures/gradcam_lab_vs_field.png")


if __name__ == "__main__":
    main()
