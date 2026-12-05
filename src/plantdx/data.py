"""Download both datasets and build data/manifest.csv (one row per image).

1. PlantVillage: 54k leaf photos taken in a lab, 38 classes (14 crops,
   healthy or one of 26 diseases). Several photos often show the SAME leaf,
   so we split by leaf, not by photo (see `leaf_group_split`).
2. PlantDoc: ~2.5k real photos taken in fields and gardens, with boxes
   around each leaf. We cut out every leaf and map its label to the
   matching PlantVillage class. Its official test split is our "field" test.

Usage:  python -m plantdx.data
"""

import hashlib
import io
import json
import random
import shutil
import subprocess
import zipfile
from collections import defaultdict

import pandas as pd
from PIL import Image

from plantdx.config import DATA_DIR, PLANTDOC_DIR, PV_DIR, RAW_DIR, ROOT, SEED

PV_REPO = "https://huggingface.co/datasets/mohanty/PlantVillage"
PD_REPO = "https://huggingface.co/datasets/agyaatcoder/PlantDoc"

# PlantDoc label -> PlantVillage class with the same plant and disease.
PLANTDOC_TO_PLANTVILLAGE = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}
MIN_CROP_SIDE = 32  # ignore tiny boxes: too few pixels to see a disease


def download(url: str, dest) -> None:
    """Download with curl (resumes if interrupted) unless the file exists."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")
    part = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(["curl", "-L", "--fail", "-C", "-", "-o", str(part), url], check=True)
    part.rename(dest)


# ---------------------------------------------------------------------------
# PlantVillage
# ---------------------------------------------------------------------------
def extract_plantvillage() -> None:
    """Unzip only the colour images into data/plantvillage/<class>/<file>.jpg."""
    if PV_DIR.exists():
        return
    print("Unzipping PlantVillage colour images...")
    with zipfile.ZipFile(RAW_DIR / "plantvillage.zip") as z:
        for name in z.namelist():
            parts = name.split("/")
            if "color" not in parts or name.endswith("/"):
                continue
            cls, filename = parts[-2], parts[-1]
            out = PV_DIR / cls / filename
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)


def leaf_id(path, leaf_map: dict) -> str:
    """Which physical leaf is in this photo?

    File names look like '<uuid>___RS_HL 9155.JPG'. The dataset authors
    published leaf-map.json, which maps 'rs_hl 9155' to the leaf number. Photos
    with no entry are treated as their own leaf.
    """
    cls = path.parent.name
    key = path.stem.split("___")[-1].lower()
    for entry in leaf_map.get(key, []):
        entry_cls, number = entry.split(":::")
        if entry_cls == cls:
            return f"{cls}/leaf{number}"
    return f"{cls}/{path.stem}"


def leaf_group_split(df: pd.DataFrame, fractions=(0.7, 0.15, 0.15)) -> pd.Series:
    """Assign whole leaves (not single photos) to train / val / test.

    If photo A and photo B show the same leaf and A is in train while B is in
    test, the model can "recognise the leaf" instead of the disease, and the
    test score is too optimistic. This is called data leakage.
    """
    rng = random.Random(SEED)
    split = pd.Series(index=df.index, dtype=object)
    for _, cls_df in df.groupby("label"):
        groups = list(cls_df.groupby("group").groups.items())
        rng.shuffle(groups)
        n, seen = len(cls_df), 0
        for _, idx in groups:
            share = seen / n
            split[idx] = ("train" if share < fractions[0]
                          else "val" if share < fractions[0] + fractions[1] else "test")
            seen += len(idx)
    return split


def build_plantvillage() -> pd.DataFrame:
    download(f"{PV_REPO}/resolve/main/data.zip", RAW_DIR / "plantvillage.zip")
    download(f"{PV_REPO}/raw/main/leaf_grouping/leaf-map.json", RAW_DIR / "leaf-map.json")
    extract_plantvillage()
    leaf_map = json.loads((RAW_DIR / "leaf-map.json").read_text())
    rows = [{"path": str(p.relative_to(ROOT)), "label": p.parent.name,
             "group": leaf_id(p, leaf_map)}
            for p in sorted(PV_DIR.glob("*/*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    df = pd.DataFrame(rows)
    df["split"] = leaf_group_split(df)
    df["source"] = "plantvillage"
    n_leaves = df.group.nunique()
    print(f"PlantVillage: {len(df)} photos of {n_leaves} distinct leaves, "
          f"{df.label.nunique()} classes")
    return df


# ---------------------------------------------------------------------------
# PlantDoc
# ---------------------------------------------------------------------------
def build_plantdoc() -> pd.DataFrame:
    files = {"test": ["test-00000-of-00001"],
             "train": ["train-00000-of-00002", "train-00001-of-00002"]}
    rows, test_hashes, dropped = [], set(), 0
    for split, names in files.items():  # "test" comes first, on purpose
        for name in names:
            local = RAW_DIR / "plantdoc" / f"{name}.parquet"
            download(f"{PD_REPO}/resolve/main/data/{name}.parquet", local)
            for rec in pd.read_parquet(local).itertuples():
                # The public PlantDoc split has a few photos in BOTH train and
                # test. Training on them would leak test answers, so skip them.
                digest = hashlib.md5(rec.image["bytes"]).hexdigest()
                if split == "test":
                    test_hashes.add(digest)
                elif digest in test_hashes:
                    dropped += 1
                    continue
                image = Image.open(io.BytesIO(rec.image["bytes"])).convert("RGB")
                boxes = zip(rec.objects["bbox"], rec.objects["category"])
                for k, (bbox, category) in enumerate(boxes):
                    label = PLANTDOC_TO_PLANTVILLAGE.get(category)
                    x, y, w, h = bbox  # COCO format: top-left corner + width/height
                    if label is None or min(w, h) < MIN_CROP_SIDE:
                        continue
                    out = PLANTDOC_DIR / split / f"{rec.image_id}_{k}.jpg"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    if not out.exists():
                        image.crop((x, y, x + w, y + h)).save(out, quality=92)
                    rows.append({"path": str(out.relative_to(ROOT)), "label": label,
                                 "group": f"plantdoc/{rec.image_id}", "split": split,
                                 "source": "plantdoc"})
    df = pd.DataFrame(rows)
    print(f"PlantDoc: skipped {dropped} train photos that duplicate test photos")
    print(f"PlantDoc: {len(df)} leaf crops "
          f"({(df.split == 'train').sum()} train / {(df.split == 'test').sum()} test)")
    return df


def main() -> None:
    pv = build_plantvillage()
    pdoc = build_plantdoc()
    classes = sorted(pv.label.unique())
    (DATA_DIR / "classes.json").write_text(json.dumps(classes, indent=1))
    manifest = pd.concat([pv, pdoc], ignore_index=True)
    manifest.to_csv(DATA_DIR / "manifest.csv", index=False)
    print(manifest.groupby(["source", "split"]).size().to_string())

    # Sanity check: no leaf may appear in two different splits.
    leaks = pv.groupby("group").split.nunique().gt(1).sum()
    assert leaks == 0, f"{leaks} leaves appear in more than one split!"
    counts = defaultdict(int)
    for label in pdoc.label:
        counts[label] += 1
    print(f"Field crops cover {len(counts)} of the {len(classes)} classes")


if __name__ == "__main__":
    main()
