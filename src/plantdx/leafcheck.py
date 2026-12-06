""""Is this even a leaf?" — out-of-distribution (OOD) detection.

A classifier trained on 38 leaf classes MUST answer one of them, even for a
selfie or a car. So before diagnosing, a second, tiny model answers a simpler
question: "leaf or not a leaf?"

How: the disease network already turns every photo into 1280 numbers (its
"embedding", computed just before the last layer). We train a logistic
regression on those numbers:
  * leaves     : lab photos + half of the PlantDoc field photos
  * not leaves : everyday objects (Imagenette) + human faces (LFW)

Honest protocol:
  * threshold : chosen so 95% of the OTHER half of PlantDoc field leaves
                (never seen by the logistic regression) are accepted
  * test      : PlantDoc test leaves + lab test photos (should pass) and
                Caltech-101 (101 kinds of objects, incl. 870 faces) which
                was never used for training or for the threshold.

(First attempt, kept in the README: a pure distance check, Mahalanobis to
the nearest class, rejected only 66% of non-leaves. Showing the model
examples of "not a leaf" works much better.)

Usage:  python -m plantdx.leafcheck   -> models/leafcheck.npz + reports/leafcheck.json
"""

import io
import json

import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from plantdx.config import FIGURES_DIR, MODELS_DIR, RAW_DIR, REPORTS_DIR, SEED, get_device
from plantdx.data import download
from plantdx.dataset import LeafDataset, load_classes, load_manifest
from plantdx.evaluate import load_model
from plantdx.model import eval_transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ACCEPT_RATE = 0.95  # we accept to wrongly reject ~5% of real field leaves
# Caltech-101 classes that ARE plants (but not single-leaf close-ups):
# reported separately, because rejecting them is debatable.
# "Not a leaf" photos: Caltech-101 is only used for the final test.
SOURCES = {
    "caltech101": "https://huggingface.co/datasets/flwrlabs/caltech101/resolve/main/data/train-00000-of-00001.parquet",
    "imagenette": "https://huggingface.co/datasets/johnowhitaker/imagenette2-320/resolve/main/data/train-00000-of-00001.parquet",
    "lfw": "https://huggingface.co/datasets/logasja/lfw/resolve/main/data/train-00000-of-00001.parquet",
}
PLANT_LIKE = {"bonsai", "joshua_tree", "lotus", "strawberry", "sunflower", "water_lilly"}


class ParquetImages(Dataset):
    """Images stored as bytes inside a parquet file (Imagenette, LFW, Caltech-101)."""

    def __init__(self, blobs: list[bytes]):
        self.blobs = blobs
        self.tf = eval_transforms()

    def __len__(self):
        return len(self.blobs)

    def __getitem__(self, i):
        return self.tf(Image.open(io.BytesIO(self.blobs[i])).convert("RGB")), 0


def parquet_blobs(name: str, n: int | None = None) -> pd.DataFrame:
    df = pd.read_parquet(RAW_DIR / f"{name}.parquet")
    if n:
        df = df.sample(n, random_state=SEED)
    df["blob"] = [img["bytes"] for img in df.image]
    return df.drop(columns="image").reset_index(drop=True)


@torch.no_grad()
def embed(model, dataset, device) -> np.ndarray:
    """The 1280-number summary of each image (global-average-pooled features)."""
    loader = DataLoader(dataset, batch_size=128, num_workers=6)
    out = []
    for x, _ in loader:
        feats = model.forward_features(x.to(device))
        out.append(model.forward_head(feats, pre_logits=True).cpu())
    return torch.cat(out).numpy()


class LeafCheck:
    """Load models/leafcheck.npz and answer "is this a leaf?" for one image tensor."""

    def __init__(self, path=MODELS_DIR / "leafcheck.npz"):
        data = np.load(path)
        self.weight = torch.from_numpy(data["weight"])
        self.bias, self.threshold = float(data["bias"]), float(data["threshold"])

    @torch.no_grad()
    def __call__(self, model, x: torch.Tensor) -> bool:
        z = model.forward_head(model.forward_features(x), pre_logits=True)[0].float().cpu()
        return float(z @ self.weight + self.bias) >= self.threshold


def main() -> None:
    for name, url in SOURCES.items():  # ~650 MB, skipped if already there
        download(url, RAW_DIR / f"{name}.parquet")
    device = get_device()
    classes = load_classes()
    model, _ = load_model("field_ready", device)

    def leaves(df):
        return embed(model, LeafDataset(df, classes, eval_transforms()), device)

    def others(blobs):
        return embed(model, ParquetImages(list(blobs)), device)

    # --- data --------------------------------------------------------------
    lab_train = load_manifest("plantvillage", "train").groupby("label").sample(
        frac=1, random_state=SEED).groupby("label").head(250)
    field_train = load_manifest("plantdoc", "train")
    photos = field_train.group.unique()
    calib_photos = set(np.random.default_rng(SEED).choice(photos, len(photos) // 2, replace=False))
    field_fit = field_train[~field_train.group.isin(calib_photos)]
    field_calib = field_train[field_train.group.isin(calib_photos)]
    field_test = load_manifest("plantdoc", "test")
    lab_test = load_manifest("plantvillage", "test").sample(2000, random_state=SEED)
    caltech = parquet_blobs("caltech101")
    names = CALTECH_NAMES.split("\n")
    caltech["name"] = [names[i] for i in caltech.label]

    print("Computing embeddings…", flush=True)
    z_pos = np.concatenate([leaves(lab_train), leaves(field_fit)])
    z_neg = np.concatenate([others(parquet_blobs("imagenette", 4000).blob),
                            others(parquet_blobs("lfw", 3000).blob)])
    z_calib, z_field, z_lab = leaves(field_calib), leaves(field_test), leaves(lab_test)
    z_cal = others(caltech.blob)

    # --- train "leaf vs not" ------------------------------------------------
    x = np.concatenate([z_pos, z_neg])
    y = np.concatenate([np.ones(len(z_pos)), np.zeros(len(z_neg))])
    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced").fit(scaler.transform(x), y)

    def leaf_score(z):  # the logit: > threshold means "leaf"
        return clf.decision_function(scaler.transform(z))

    threshold = float(np.quantile(leaf_score(z_calib), 1 - ACCEPT_RATE))

    # --- test ----------------------------------------------------------------
    s_field, s_lab, s_cal = leaf_score(z_field), leaf_score(z_lab), leaf_score(z_cal)
    plant_like = caltech.name.isin(PLANT_LIKE).to_numpy()
    faces = caltech.name.isin({"faces", "faces_easy"}).to_numpy()
    report = {
        "threshold": threshold,
        "field_leaves_accepted": float((s_field >= threshold).mean()),
        "lab_leaves_accepted": float((s_lab >= threshold).mean()),
        "non_leaf_objects_rejected": float((s_cal[~plant_like] < threshold).mean()),
        "faces_rejected": float((s_cal[faces] < threshold).mean()),
        "plant_like_objects_rejected": float((s_cal[plant_like] < threshold).mean()),
        "n": {"field_test": len(s_field), "lab_test": len(s_lab),
              "non_leaf_objects": int((~plant_like).sum()), "faces": int(faces.sum())},
    }
    accepted = pd.DataFrame({"name": caltech.name, "accepted": s_cal >= threshold})
    worst = accepted.groupby("name").accepted.mean().sort_values(ascending=False).head(8)
    report["most_often_mistaken_for_leaves"] = worst.round(3).to_dict()
    print(json.dumps(report, indent=2))

    # Fold the scaler into the weights so the browser only needs  w·z + b.
    w = clf.coef_[0] / scaler.scale_
    b = clf.intercept_[0] - (w * scaler.mean_).sum()
    np.savez(MODELS_DIR / "leafcheck.npz", weight=w.astype(np.float32),
             bias=np.float32(b), threshold=np.float32(threshold))
    (REPORTS_DIR / "leafcheck.json").write_text(json.dumps(report, indent=2))
    plot(s_field, s_lab, s_cal[~plant_like], threshold)


def plot(s_field, s_lab, s_other, threshold) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    lo, hi = np.quantile(np.concatenate([s_other, s_lab]), [0.005, 0.995])
    bins = np.linspace(lo, hi, 70)
    ax.hist(s_other, bins, alpha=0.6, density=True, label="Not leaves (Caltech-101)", color="#e76f51")
    ax.hist(s_field, bins, alpha=0.6, density=True, label="Real field leaves", color="#e9c46a")
    ax.hist(s_lab, bins, alpha=0.6, density=True, label="Lab leaf photos", color="#2a9d8f")
    ax.axvline(threshold, color="black", ls="--", lw=1.5)
    ax.text(threshold, ax.get_ylim()[1] * 0.92, "  threshold", fontsize=10)
    ax.set_xlabel("Leaf score (higher = more leaf-like)")
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(frameon=False)
    ax.set_title("\u201cIs this even a leaf?\u201d on photos never used for training")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "leafcheck_scores.png", dpi=200)


# Label names of the flwrlabs/caltech101 parquet, in label order.
CALTECH_NAMES = "\n".join("""accordion airplanes anchor ant barrel bass beaver binocular bonsai brain
brontosaurus buddha butterfly camera cannon car_side ceiling_fan cellphone chair chandelier
cougar_body cougar_face crab crayfish crocodile crocodile_head cup dalmatian dollar_bill dolphin
dragonfly electric_guitar elephant emu euphonium ewer faces faces_easy ferry flamingo flamingo_head
garfield gerenuk gramophone grand_piano hawksbill headphone hedgehog helicopter ibis inline_skate
joshua_tree kangaroo ketch lamp laptop leopards llama lobster lotus mandolin mayfly menorah
metronome minaret motorbikes nautilus octopus okapi pagoda panda pigeon pizza platypus pyramid
revolver rhino rooster saxophone schooner scissors scorpion sea_horse snoopy soccer_ball stapler
starfish stegosaurus stop_sign strawberry sunflower tick trilobite umbrella watch water_lilly
wheelchair wild_cat windsor_chair wrench yin_yang""".split())


if __name__ == "__main__":
    main()
