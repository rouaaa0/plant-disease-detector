"""Tests for the data preparation logic (no download needed)."""

from pathlib import Path

import pandas as pd

from plantdx.data import PLANTDOC_TO_PLANTVILLAGE, leaf_group_split, leaf_id


def test_leaf_id_uses_leaf_map():
    leaf_map = {"rs_hl 9155": ["Apple___healthy:::12.0", "Tomato___healthy:::3.0"]}
    path = Path("data/plantvillage/Tomato___healthy/abc___RS_HL 9155.JPG")
    assert leaf_id(path, leaf_map) == "Tomato___healthy/leaf3.0"


def test_leaf_id_falls_back_to_photo_name():
    path = Path("data/plantvillage/Tomato___healthy/abc___XYZ 1.JPG")
    assert leaf_id(path, {}) == "Tomato___healthy/abc___XYZ 1"


def test_split_never_puts_one_leaf_in_two_splits():
    # 2 classes x 50 leaves x 3 photos of each leaf
    df = pd.DataFrame([{"label": c, "group": f"{c}/{g}"}
                       for c in "AB" for g in range(50) for _ in range(3)])
    df["split"] = leaf_group_split(df)
    assert df.groupby("group").split.nunique().max() == 1
    shares = df.split.value_counts(normalize=True)
    assert 0.6 < shares["train"] < 0.8
    assert set(shares.index) == {"train", "val", "test"}


def test_plantdoc_mapping_points_to_plantvillage_style_names():
    for target in PLANTDOC_TO_PLANTVILLAGE.values():
        plant, disease = target.split("___")
        assert plant and disease
