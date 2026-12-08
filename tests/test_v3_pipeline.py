"""Unit and integrity tests for SignalScope v3 dataset splits, transforms, and model compatibility."""

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

from model.architectures.convnext import build_convnext_tiny
from model.v3_data import (
    SPLITS_PARQUET_PATH,
    JPEGCompressionSim,
    build_balanced_eval_df,
    build_balanced_train_df,
    get_v3_transforms,
)


def test_v3_transforms_multi_resolution():
    for res in (224, 288, 320):
        tf_train = get_v3_transforms(image_size=res, is_training=True)
        tf_eval = get_v3_transforms(image_size=res, is_training=False)
        img = Image.new("RGB", (512, 512), color=(110, 140, 170))
        t_tr = tf_train(img)
        t_ev = tf_eval(img)
        assert t_tr.shape == (3, res, res)
        assert t_ev.shape == (3, res, res)


def test_v3_jpeg_compression_sim():
    sim = JPEGCompressionSim(p=1.0, quality_range=(70, 70))
    img = Image.new("RGB", (64, 64), color=(100, 150, 200))
    out = sim(img)
    assert out.size == (64, 64)
    assert out.mode == "RGB"


def test_convnext_resolution_agnostic_forward():
    model = build_convnext_tiny(pretrained=False)
    model.eval()
    for res in (224, 288, 320):
        x = torch.randn(1, 3, res, res)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, 1)


def test_v3_splits_zero_leakage_and_polarity():
    if not SPLITS_PARQUET_PATH.exists():
        pytest.skip("v3_splits.parquet not generated in CI environment")

    df = pd.read_parquet(SPLITS_PARQUET_PATH)
    assert set(df["split"].unique()) == {"train", "val", "calib", "eval_locked"}
    assert set(df["label"].unique()) == {0, 1}
    assert (~df["has_label_conflict"]).all()

    # Check canonical label polarity mapping (AiArtData -> 1, RealArt -> 0)
    assert (df.loc[df["raw_label_name"] == "AiArtData", "label"] == 1).all()
    assert (df.loc[df["raw_label_name"] == "RealArt", "label"] == 0).all()

    # Verify strict cluster, SHA-256, and index disjointness across all splits
    splits = ["train", "val", "calib", "eval_locked"]
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            d1 = df[df["split"] == splits[i]]
            d2 = df[df["split"] == splits[j]]
            assert len(set(d1["global_idx"]).intersection(set(d2["global_idx"]))) == 0
            assert len(set(d1["sha256"]).intersection(set(d2["sha256"]))) == 0
            assert len(set(d1["dup_cluster_id"]).intersection(set(d2["dup_cluster_id"]))) == 0

    bal_tr = build_balanced_train_df(df, cifake_cap_per_class=200, faces256_cap_per_class=200)
    bal_ev = build_balanced_eval_df(df, split_name="eval_locked", max_per_cohort_class=50)
    assert len(bal_tr) > 0
    assert len(bal_ev) > 0
