"""Tests for SignalScope inference engine and multimodal fusion."""

from pathlib import Path
import tempfile

import pytest
from PIL import Image
import torch

from app.api.schemas import PredictionResponse, VerdictEnum
from app.inference.artifacts import MODEL_REGISTRY
from app.inference.engine import SignalScopeInferenceEngine, resolve_input_size
from model.architectures.convnext import build_convnext_tiny


def test_inference_engine_analysis(sample_pil_image: Image.Image):
    engine = SignalScopeInferenceEngine()
    assert engine.is_ready is True

    result = engine.analyze(sample_pil_image)

    assert isinstance(result, PredictionResponse)
    assert result.verdict in {
        VerdictEnum.LIKELY_AI_GENERATED,
        VerdictEnum.LIKELY_REAL,
        VerdictEnum.UNCERTAIN,
    }
    assert 0.0 <= result.probability <= 1.0
    assert result.raw_probability is not None and 0.0 <= result.raw_probability <= 1.0
    assert result.calibrated_probability is not None and 0.0 <= result.calibrated_probability <= 1.0
    assert isinstance(result.uncertain, bool)
    assert 0.0 <= result.stability_score <= 1.0
    assert len(result.evidence) >= 2
    assert result.structured_evidence is not None
    assert "spatial" in result.structured_evidence
    assert "frequency" in result.structured_evidence
    assert "robustness" in result.structured_evidence
    assert len(result.explanation) > 10
    assert "SignalScope" in result.disclaimer

    # Test Section 14 evidence dictionary serialization
    evidence_obj = result.to_evidence_object()
    assert "verdict" in evidence_obj
    assert "raw_probability" in evidence_obj
    assert "calibrated_probability" in evidence_obj
    assert "confidence_level" in evidence_obj
    assert "evidence" in evidence_obj
    assert "explanation" in evidence_obj
    assert "uncertain" in evidence_obj


def test_inference_engine_calibrated_predict(sample_pil_image: Image.Image):
    engine = SignalScopeInferenceEngine()
    prob = engine.predict_calibrated_probability(sample_pil_image)
    assert 0.0 <= prob <= 1.0


def test_resolve_input_size_versions():
    assert resolve_input_size(None, MODEL_REGISTRY["signalscope-baseline-v1"]) == 224
    assert resolve_input_size(None, MODEL_REGISTRY["signalscope-v2"]) == 224
    assert resolve_input_size({"input_resolution": 288}, MODEL_REGISTRY["signalscope-v2"]) == 288
    assert resolve_input_size({"input_resolution": [3, 288, 288]}, None) == 288
    assert resolve_input_size({"input_resolution": 288}, None, explicit_input_size=320) == 320
    assert resolve_input_size(None, None) == 224


def test_inference_engine_v1_v2_compatibility(sample_pil_image: Image.Image):
    v2_engine = SignalScopeInferenceEngine(model_version="signalscope-v2")
    assert v2_engine.is_ready is True
    assert v2_engine.input_size == 224

    v1_ckpt = Path("checkpoints/baseline_convnext/best_model.pt")
    if v1_ckpt.exists():
        v1_engine = SignalScopeInferenceEngine(model_version="signalscope-baseline-v1")
        assert v1_engine.is_ready is True
        assert v1_engine.input_size == 224
        res = v1_engine.analyze(sample_pil_image)
        assert isinstance(res, PredictionResponse)


def test_inference_engine_dynamic_288_checkpoint_metadata(sample_pil_image: Image.Image):
    """Verifies that a 288x288 checkpoint resolves input_size=288 dynamically without altering v1/v2."""
    v3_ckpt = Path("outputs/experiments/signalscope_v3/checkpoints/expB_imagenet_pretrained_288/best_model.pt")
    v3_scaler = Path("outputs/experiments/signalscope_v3/calibration/temperature_scaler_v3.json")

    if v3_ckpt.exists() and v3_scaler.exists():
        engine = SignalScopeInferenceEngine(
            checkpoint_path=str(v3_ckpt),
            scaler_path=str(v3_scaler),
        )
        assert engine.is_ready is True
        assert engine.input_size == 288
        assert abs(engine.scaler.temperature - 1.61709) < 1e-3
        res = engine.analyze(sample_pil_image)
        assert res.structured_evidence["spatial"]["available"] is True
        assert res.structured_evidence["spectral"]["available"] is True
        assert res.structured_evidence["robustness"]["available"] is True
        assert res.structured_evidence["metadata"]["available"] is True
    else:
        # Fallback synthetic 288x288 checkpoint test for CI environments
        model = build_convnext_tiny(pretrained=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_p = Path(tmpdir) / "tmp_288.pt"
            torch.save(
                {
                    "model_name": "convnext_tiny.in12k_ft_in1k",
                    "input_resolution": 288,
                    "calibration_temperature": 1.6171,
                    "state_dict": model.state_dict(),
                },
                ckpt_p,
            )
            engine = SignalScopeInferenceEngine(checkpoint_path=str(ckpt_p), device="cpu")
            assert engine.is_ready is True
            assert engine.input_size == 288
            assert abs(engine.scaler.temperature - 1.6171) < 1e-3
            res = engine.analyze(sample_pil_image)
            assert res.structured_evidence["spatial"]["available"] is True


