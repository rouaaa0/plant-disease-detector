"""Score trained models on two test sets the models never trained on:

* lab   : PlantVillage test split (same studio-style photos as training)
* field : PlantDoc test split (real photos taken outdoors, messy backgrounds)

Usage:
    python -m plantdx.evaluate            # evaluates every models/*.pt
"""

import json

import matplotlib
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from plantdx.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, get_device
from plantdx.dataset import LeafDataset, load_classes, load_manifest
from plantdx.model import build_model, eval_transforms

matplotlib.use("Agg")  # draw charts to files, no window needed
import matplotlib.pyplot as plt

PRETTY = {"lab_only": "Lab-trained", "field_ready": "Field-ready"}


def load_model(name: str, device):
    """Rebuild the network and load the trained weights from models/<name>.pt."""
    ckpt = torch.load(MODELS_DIR / f"{name}.pt", map_location="cpu", weights_only=True)
    model = build_model(len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["classes"]


@torch.no_grad()
def predict_probs(model, df, classes, device) -> tuple[np.ndarray, np.ndarray]:
    """Class probabilities for every image in `df`, plus the true class indexes."""
    ds = LeafDataset(df, classes, eval_transforms())
    loader = DataLoader(ds, batch_size=128, num_workers=6)
    probs = [torch.softmax(model(x.to(device)), dim=1).cpu() for x, _ in loader]
    return torch.cat(probs).numpy(), np.array(ds.targets)


def score(probs: np.ndarray, targets: np.ndarray, classes: list[str]) -> dict:
    """Turn predictions into a few easy-to-read numbers."""
    preds = probs.argmax(1)
    top3 = np.argsort(-probs, axis=1)[:, :3]
    # Is the leaf sick at all? (class names end in "healthy" when it is not)
    healthy = np.array(["healthy" in c for c in classes])
    return {
        "n_images": len(targets),
        "accuracy": float((preds == targets).mean()),
        "top3_accuracy": float((top3 == targets[:, None]).any(1).mean()),
        "macro_f1": float(f1_score(targets, preds, average="macro",
                                   labels=np.unique(targets))),
        "sick_vs_healthy_accuracy": float((healthy[preds] == healthy[targets]).mean()),
    }


def per_class_accuracy(probs, targets, classes) -> dict:
    preds = probs.argmax(1)
    return {classes[c]: float((preds[targets == c] == c).mean()) for c in np.unique(targets)}


def plot_lab_vs_field(metrics: dict) -> None:
    """Grouped bar chart: lab accuracy vs field accuracy for each model."""
    names = [n for n in PRETTY if n in metrics] + [n for n in metrics if n not in PRETTY]
    x = np.arange(len(names))
    lab = [metrics[n]["lab"]["accuracy"] * 100 for n in names]
    field = [metrics[n]["field"]["accuracy"] * 100 for n in names]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    b1 = ax.bar(x - 0.18, lab, 0.36, label="Lab photos (PlantVillage)", color="#2a9d8f")
    b2 = ax.bar(x + 0.18, field, 0.36, label="Real field photos (PlantDoc)", color="#e76f51")
    ax.bar_label(b1, fmt="%.1f%%", padding=3)
    ax.bar_label(b2, fmt="%.1f%%", padding=3)
    ax.set_xticks(x, [PRETTY.get(n, n) for n in names])
    ax.set_ylabel("Accuracy (38 classes)")
    ax.set_ylim(0, 110)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "lab_vs_field.png", dpi=200)
    plt.close(fig)


def main() -> None:
    device = get_device()
    classes = load_classes()
    lab_df = load_manifest("plantvillage", "test")
    field_df = load_manifest("plantdoc", "test")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    metrics, per_class = {}, {}
    for path in sorted(MODELS_DIR.glob("*.pt")):
        name = path.stem
        model, _ = load_model(name, device)
        metrics[name] = {}
        for split, df in [("lab", lab_df), ("field", field_df)]:
            probs, targets = predict_probs(model, df, classes, device)
            metrics[name][split] = score(probs, targets, classes)
            if split == "field":
                per_class[name] = per_class_accuracy(probs, targets, classes)
        print(name, json.dumps(metrics[name], indent=2))

    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (REPORTS_DIR / "field_per_class_accuracy.json").write_text(json.dumps(per_class, indent=2))
    plot_lab_vs_field(metrics)
    print("Saved reports/metrics.json and reports/figures/lab_vs_field.png")


if __name__ == "__main__":
    main()
