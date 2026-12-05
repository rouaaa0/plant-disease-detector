"""PyTorch Dataset that reads images listed in data/manifest.csv."""

import json

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from plantdx.config import DATA_DIR, ROOT

MANIFEST = DATA_DIR / "manifest.csv"
CLASSES_FILE = DATA_DIR / "classes.json"


def load_classes() -> list[str]:
    """The 38 class names, in the order the model outputs them."""
    return json.loads(CLASSES_FILE.read_text())


def load_manifest(source: str, split: str) -> pd.DataFrame:
    """Rows of the manifest for one source ("plantvillage" / "plantdoc") and split."""
    df = pd.read_csv(MANIFEST)
    return df[(df.source == source) & (df.split == split)].reset_index(drop=True)


class LeafDataset(Dataset):
    """Returns (image_tensor, class_index) pairs.

    `df` must have a `path` column (relative to the project root) and a
    `label` column with the class name.
    """

    def __init__(self, df: pd.DataFrame, classes: list[str], transform):
        self.paths = df.path.tolist()
        index_of = {name: i for i, name in enumerate(classes)}
        self.targets = [index_of[label] for label in df.label]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i):
        image = Image.open(ROOT / self.paths[i]).convert("RGB")
        return self.transform(image), self.targets[i]
