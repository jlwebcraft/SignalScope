"""Unit, Integrity & Inference Compatibility Tests for SignalScope v3.1."""

from pathlib import Path

import pandas as pd
from PIL import Image
import pytest

from app.inference.engine import SignalScopeInferenceEngine
from model.v3_1_data import (
    SPLITS_PARQUET_PATH,
    V31_OUT_DIR,
    ResizeDownUpSim,
    ScreenshotSimTransform,
    build_v3_1_epoch_train_df,
    categorize_web_sample,
    get_v3_1_transforms,
)


def test_v3_1_transforms_and_degradation_sims():
    img = Image.new("RGB", (320, 240), color=(90, 120, 150))
    res_img = ResizeDownUpSim(p=1.0, scale_range=(0.7, 0.7))(img)
    scr_img = ScreenshotSimTransform(p=1.0, quality_range=(80, 80))(img)
    assert res_img.size == (320, 240) and res_img.mode == "RGB"
    assert scr_img.size == (320, 240) and scr_img.mode == "RGB"

    for prof in ("standard", "photo_resilient", "format_debiased_resilient"):
        tf = get_v3_1_transforms(image_size=288, is_training=True, aug_profile=prof)
        out = tf(img)
        assert out.shape == (3, 288, 288)


def test_v3_1_categorize_web_sample():
    assert categorize_web_sample("what-color-paintings-sell-best.jpg", "JPEG") == "paintings_and_illustration"
    assert categorize_web_sample("Animals-Names.png", "PNG") == "graphics_and_pngs"
    assert categorize_web_sample("mountain_sunset_lake.jpg", "JPEG") == "landscapes_and_architecture"
    assert categorize_web_sample("1000_F_553971391_photo.jpg", "JPEG") == "general_photos_and_editorial"


def test_v3_1_cohort_exclusion_and_subcategory_balance():
    if not SPLITS_PARQUET_PATH.exists():
        pytest.skip("v3_splits.parquet not generated in CI environment")

    splits_df = pd.read_parquet(SPLITS_PARQUET_PATH)
    ep_df, counts = build_v3_1_epoch_train_df(splits_df, epoch=1, seed=42)

    assert (ep_df["source_cohort"] == "composite_faces_600x600").sum() == 0
    assert (ep_df["label"] == 0).sum() == (ep_df["label"] == 1).sum()

    for key, pair in counts.items():
        assert pair["real"] == pair["fake"], f"Unbalanced class counts for {key}: {pair}"


def test_v3_1_external_zero_leakage():
    ext_eval_p = V31_OUT_DIR / "manifests" / "v3_1_external_benchmark.parquet"
    ext_train_p = V31_OUT_DIR / "manifests" / "v3_1_external_train_pool.parquet"
    if not (SPLITS_PARQUET_PATH.exists() and ext_eval_p.exists() and ext_train_p.exists()):
        pytest.skip("External v3.1 parquet manifests not present on disk")

    hemg_hashes = set(pd.read_parquet(SPLITS_PARQUET_PATH)["sha256"].astype(str))
    eval_hashes = set(pd.read_parquet(ext_eval_p)["sha256"].astype(str))
    train_df = pd.read_parquet(ext_train_p)
    train_hashes = set(train_df["sha256"].astype(str))

    assert len(hemg_hashes.intersection(eval_hashes)) == 0
    assert len(hemg_hashes.intersection(train_hashes)) == 0
    assert len(eval_hashes.intersection(train_hashes)) == 0
    # Verify FLUX and DALL-E 3 stayed 100% zero-shot unseen in external training
    assert not train_df["generator_family"].isin(["flux", "dalle-3"]).any()


def test_v3_1_checkpoint_inference_and_evidence_compat(sample_pil_image: Image.Image):
    v31_ckpt = V31_OUT_DIR / "checkpoints" / "exp31F_diverse_refined_288" / "best_model.pt"
    v31_scaler = V31_OUT_DIR / "calibration" / "temperature_scaler_v3_1.json"
    if not (v31_ckpt.exists() and v31_scaler.exists()):
        pytest.skip("v3.1 best checkpoint/scaler not present on disk")

    # Verify v2 default preserved untouched at 224x224
    v2_eng = SignalScopeInferenceEngine(model_version="signalscope-v2", device="cpu")
    assert v2_eng.input_size == 224

    # Verify v3.1 loads dynamically at 288x288 with calibrated temperature and all evidence modules
    v31_eng = SignalScopeInferenceEngine(
        checkpoint_path=str(v31_ckpt),
        scaler_path=str(v31_scaler),
        device="cpu",
    )
    assert v31_eng.is_ready is True
    assert v31_eng.input_size == 288
    assert abs(v31_eng.scaler.temperature - 0.974612) < 1e-3

    res = v31_eng.analyze(sample_pil_image)
    assert res.structured_evidence["spatial"]["available"] is True
    assert res.structured_evidence["frequency"]["available"] is True
    assert res.structured_evidence["robustness"]["available"] is True
    assert res.structured_evidence["metadata"]["available"] is True
