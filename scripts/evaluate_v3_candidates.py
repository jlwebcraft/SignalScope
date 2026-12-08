"""Comprehensive Multi-Domain Evaluation, Calibration & Compatibility Suite for SignalScope v3.

Evaluates `baseline-v1`, `signalscope-v2`, and all trained `signalscope-v3` candidates on:
1. Locked Evaluation Partition (`eval_locked`, 22,663 samples, strictly untouched during training/selection/calib).
2. Per-cohort metrics (`cifake_32x32`, `faces_256x256`, `composite_faces_600x600`, `web_art_photos_hires`),
   cohort-balanced macro metrics, and sub-source breakdown (`easy`/`mid`/`hard` splices, `midjourney`/web AI).
3. Disjoint Calibration fitting (`calib` split, 7,570 samples) -> Temperature Scaling, ECE, MCE, Brier, Reliability Diagram.
4. Controlled Degradation Robustness across 7 conditions comparing `v2` vs best `v3` candidate.
5. Full `SignalScopeInferenceEngine` compatibility check (Grad-CAM, 2D FFT, Stability, EXIF/C2PA, API response schema).

Outputs saved strictly under `outputs/experiments/signalscope_v3/`.
"""

import argparse
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.inference.engine import SignalScopeInferenceEngine
from model.architectures.convnext import build_convnext_tiny
from model.calibration import TemperatureScaler, compute_brier_score, compute_ece
from model.evaluate import calculate_metrics, find_optimal_threshold_youden
from model.robustness import (
    TRANSFORMATION_REGISTRY,
    compute_authenticity_stability_score,
    compute_mean_probability_drift,
    compute_prediction_flip_rate,
)
from model.v3_data import (
    V3_OUT_DIR,
    V3ArrowDataset,
    build_balanced_eval_df,
    build_group_aware_splits,
    get_v3_transforms,
    open_mmap_hf_dataset,
)


def load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> Tuple[nn.Module, int]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    res = int(ckpt.get("input_resolution", 224)) if isinstance(ckpt, dict) else 224
    model = build_convnext_tiny(pretrained=False).to(device)
    model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
    model.eval()
    return model, res


def collect_logits(
    model: nn.Module,
    df: pd.DataFrame,
    image_size: int,
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    ds = V3ArrowDataset(df, transform=get_v3_transforms(image_size=image_size, is_training=False))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    all_y, all_logits = [], []
    model.eval()
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x).squeeze(-1)
            all_y.extend(y.squeeze(-1).numpy().astype(int).tolist())
            all_logits.extend(logits.cpu().numpy().astype(float).tolist())
    return np.array(all_y, dtype=int), np.array(all_logits, dtype=float)


def fit_temperature_on_calib(
    logits: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    scaler = TemperatureScaler().to(device)
    t_logits = torch.tensor(logits, dtype=torch.float32, device=device).unsqueeze(-1)
    t_labels = torch.tensor(labels, dtype=torch.float32, device=device).unsqueeze(-1)
    fitted_t = scaler.fit(t_logits, t_labels, max_iter=100, lr=0.05)
    return {"temperature": round(float(fitted_t), 6)}


def compute_metrics_bundle(
    y_true: np.ndarray,
    logits: np.ndarray,
    cohorts: np.ndarray,
    orig_paths: np.ndarray,
    temperature: float = 1.0,
) -> Dict[str, Any]:
    probs = 1.0 / (1.0 + np.exp(-logits / temperature))
    overall = calculate_metrics(y_true, probs, operating_threshold=0.50)
    overall["pr_auc"] = round(float(average_precision_score(y_true, probs)), 4)
    overall["brier_score"] = round(float(compute_brier_score(y_true, probs)), 4)
    ece, mce, bin_details = compute_ece(y_true, probs, n_bins=15)
    overall["ece"] = round(float(ece), 4)
    overall["mce"] = round(float(mce), 4)
    overall["uncertainty_corridor_pct"] = round(float(100.0 * np.mean((probs >= 0.40) & (probs <= 0.60))), 2)

    opt_th, j_stat = find_optimal_threshold_youden(y_true, probs)
    opt_m = calculate_metrics(y_true, probs, operating_threshold=opt_th)
    overall["optimal_threshold"] = {
        "threshold": round(float(opt_th), 4),
        "youden_j": round(float(j_stat), 4),
        "accuracy": opt_m["accuracy"],
        "macro_f1": opt_m["macro_f1"],
        "fpr": opt_m["fpr"],
        "specificity": opt_m["specificity"],
        "confusion_matrix": opt_m["confusion_matrix"],
    }

    per_cohort: Dict[str, Any] = {}
    for c_name in sorted(np.unique(cohorts)):
        mask = cohorts == c_name
        cy, cp = y_true[mask], probs[mask]
        cm = calculate_metrics(cy, cp, operating_threshold=0.50)
        cm["pr_auc"] = round(float(average_precision_score(cy, cp)), 4)
        cm["brier_score"] = round(float(compute_brier_score(cy, cp)), 4)
        c_ece, _, _ = compute_ece(cy, cp, n_bins=15)
        cm["ece"] = round(float(c_ece), 4)
        per_cohort[str(c_name)] = cm

    # Sub-source analysis for composite_faces_600x600 and web_art_photos_hires
    subgroup_breakdown: Dict[str, Any] = {}
    comp_mask = cohorts == "composite_faces_600x600"
    if np.any(comp_mask):
        real_c = comp_mask & (y_true == 0)
        for prefix in ("easy_", "mid_", "hard_"):
            p_mask = comp_mask & np.array([str(p).lower().startswith(prefix) for p in orig_paths])
            if np.any(p_mask) and np.any(real_c):
                sub_y = np.concatenate([y_true[real_c], y_true[p_mask]])
                sub_p = np.concatenate([probs[real_c], probs[p_mask]])
                subgroup_breakdown[f"composite_{prefix.rstrip('_')}"] = {
                    "fake_count": int(np.sum(p_mask)),
                    "roc_auc": round(float(roc_auc_score(sub_y, sub_p)), 4),
                    "recall_at_050": round(float(np.mean(probs[p_mask] >= 0.50)), 4),
                }

    web_mask = cohorts == "web_art_photos_hires"
    if np.any(web_mask):
        real_w = web_mask & (y_true == 0)
        mj_mask = web_mask & (y_true == 1) & np.array(["midjourney" in str(p).lower() for p in orig_paths])
        if np.any(mj_mask) and np.any(real_w):
            sub_y = np.concatenate([y_true[real_w], y_true[mj_mask]])
            sub_p = np.concatenate([probs[real_w], probs[mj_mask]])
            subgroup_breakdown["web_midjourney"] = {
                "fake_count": int(np.sum(mj_mask)),
                "roc_auc": round(float(roc_auc_score(sub_y, sub_p)), 4),
                "recall_at_050": round(float(np.mean(probs[mj_mask] >= 0.50)), 4),
            }

    cohort_aucs = [v["roc_auc"] for v in per_cohort.values()]
    cohort_f1s = [v["macro_f1"] for v in per_cohort.values()]
    cohort_fprs = [v["fpr"] for v in per_cohort.values()]
    cohort_specs = [v["specificity"] for v in per_cohort.values()]

    return {
        "temperature": temperature,
        "overall": overall,
        "cohort_balanced_macro": {
            "num_cohorts": len(per_cohort),
            "macro_roc_auc": round(float(np.mean(cohort_aucs)), 4),
            "macro_f1": round(float(np.mean(cohort_f1s)), 4),
            "mean_fpr": round(float(np.mean(cohort_fprs)), 4),
            "mean_specificity": round(float(np.mean(cohort_specs)), 4),
        },
        "per_cohort": per_cohort,
        "subgroup_breakdown": subgroup_breakdown,
        "calibration_bins": bin_details,
    }


def save_reliability_diagram(
    y_true: np.ndarray,
    raw_logits: np.ndarray,
    temperature: float,
    out_png: Path,
    model_label: str,
) -> None:
    raw_probs = 1.0 / (1.0 + np.exp(-raw_logits))
    cal_probs = 1.0 / (1.0 + np.exp(-raw_logits / temperature))
    _, _, raw_bins = compute_ece(y_true, raw_probs, n_bins=15)
    _, _, cal_bins = compute_ece(y_true, cal_probs, n_bins=15)

    fig, ax = plt.subplots(figsize=(6.5, 5.0), dpi=140)
    ax.plot([0.5, 1.0], [0.5, 1.0], linestyle="--", color="#64748b", label="Perfect Calibration")

    for label, bins, color, marker in [
        ("Uncalibrated (T=1.0)", raw_bins["bins"], "#dc2626", "o"),
        (f"Temperature Scaled (T={temperature:.4f})", cal_bins["bins"], "#0284c7", "s"),
    ]:
        xs = [b["avg_confidence"] for b in bins if b["count"] > 0]
        ys = [b["avg_accuracy"] for b in bins if b["count"] > 0]
        ax.plot(xs, ys, marker=marker, linewidth=2, color=color, label=label)

    ax.set_xlabel("Predicted Confidence max(p, 1 - p)")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title(f"Reliability Diagram — {model_label} (Cohort-Balanced Eval)")
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.45, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)


class TransformedArrowDataset(Dataset):
    def __init__(self, hf_ds, df: pd.DataFrame, transform_fn, tensor_tf):
        self.hf_ds = hf_ds
        self.gidxs = df["global_idx"].to_numpy(dtype=np.int64)
        self.labels = df["label"].to_numpy(dtype=np.int64)
        self.transform_fn = transform_fn
        self.tensor_tf = tensor_tf

    def __len__(self):
        return len(self.gidxs)

    def __getitem__(self, idx):
        raw_bytes = self.hf_ds[int(self.gidxs[idx])]["image"]["bytes"]
        with Image.open(BytesIO(raw_bytes)) as img:
            if img.mode in ("P", "LA") or ("transparency" in img.info):
                img = img.convert("RGBA")
            pil_img = img.convert("RGB")
            if max(pil_img.size) > 768:
                pil_img.thumbnail((512, 512), Image.Resampling.BILINEAR)
        degraded = self.transform_fn(pil_img)
        return self.tensor_tf(degraded), int(self.labels[idx])


def run_robustness_suite(
    model: nn.Module,
    image_size: int,
    temperature: float,
    rob_df: pd.DataFrame,
    device: torch.device,
) -> Dict[str, Any]:
    hf_ds = open_mmap_hf_dataset()
    tensor_tf = get_v3_transforms(image_size=image_size, is_training=False)

    probs_by_cond: Dict[str, np.ndarray] = {}
    y_ref = None
    for cond_name, (fn, meta) in TRANSFORMATION_REGISTRY.items():
        ds = TransformedArrowDataset(hf_ds, rob_df, fn, tensor_tf)
        loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
        ys, ps = [], []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(x).squeeze(-1) / temperature
                    probs = torch.sigmoid(logits)
                ys.extend(y.numpy().tolist())
                ps.extend(probs.cpu().numpy().tolist())
        y_ref = np.array(ys, dtype=int)
        probs_by_cond[cond_name] = np.array(ps, dtype=float)

    orig_p = probs_by_cond["original"]
    cond_results = {}
    degraded_aucs, flip_rates, drifts = [], [], []
    for cond_name, ps in probs_by_cond.items():
        m = calculate_metrics(y_ref, ps, 0.50)
        flip = compute_prediction_flip_rate(orig_p, ps, 0.50)
        drift = compute_mean_probability_drift(orig_p, ps)
        cond_results[cond_name] = {
            "roc_auc": m["roc_auc"],
            "accuracy": m["accuracy"],
            "fpr": m["fpr"],
            "flip_rate": round(flip, 4),
            "mean_drift": round(drift, 4),
        }
        if cond_name != "original":
            degraded_aucs.append(m["roc_auc"])
            flip_rates.append(flip)
            drifts.append(drift)

    stability_scores = []
    cond_keys = [k for k in probs_by_cond.keys() if k != "original"]
    for i in range(len(orig_p)):
        s_val = compute_authenticity_stability_score(
            float(orig_p[i]),
            [float(probs_by_cond[k][i]) for k in cond_keys],
            threshold=0.50,
        )
        stability_scores.append(float(s_val))

    return {
        "sample_count": len(rob_df),
        "conditions": cond_results,
        "summary": {
            "mean_degraded_auc": round(float(np.mean(degraded_aucs)), 4),
            "mean_flip_rate": round(float(np.mean(flip_rates)), 4),
            "mean_prob_drift": round(float(np.mean(drifts)), 4),
            "mean_authenticity_stability_score": round(float(np.mean(stability_scores)), 4),
        },
    }


def verify_inference_compatibility(ckpt_path: Path, scaler_json: Path, image_size: int) -> Dict[str, Any]:
    """Verifies end-to-end SignalScopeInferenceEngine compatibility on demo samples
    under both drop-in 224x224 mode (existing engine default) and native v3 resolution.
    """
    samples_dir = PROJECT_ROOT / "frontend" / "public" / "samples"
    sample_files = [
        ("authentic_real", samples_dir / "authentic_real.jpg"),
        ("synthetic_ai", samples_dir / "synthetic_ai.jpg"),
        ("borderline_uncertain", samples_dir / "borderline_uncertain.jpg"),
    ]

    def run_pass(test_res: int) -> Tuple[SignalScopeInferenceEngine, Dict[str, Any]]:
        engine = SignalScopeInferenceEngine(
            checkpoint_path=str(ckpt_path),
            model_version="signalscope-v2",
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        engine.transform = get_v3_transforms(image_size=test_res, is_training=False)
        engine.scaler.load(scaler_json)

        out = {}
        for key, p in sample_files:
            with Image.open(p) as im:
                pil_img = im.convert("RGB")
            resp = engine.analyze(pil_img)
            d = resp.to_evidence_object()
            out[key] = {
                "verdict": d["verdict"],
                "probability": round(float(d["probability"]), 4),
                "calibrated_probability": round(float(d["calibrated_probability"]), 4),
                "confidence_level": d["confidence_level"],
                "uncertain": d["uncertain"],
                "spatial_available": bool(d["evidence"]["spatial"]["available"]),
                "attribution_concentration": d["evidence"]["spatial"].get("attribution_concentration"),
                "target_layer": d["evidence"]["spatial"].get("target_layer"),
                "spectral_available": bool(d["evidence"]["spectral"]["available"]),
                "high_freq_ratio": d["evidence"]["spectral"].get("high_frequency_energy_ratio"),
                "stability_score": d["evidence"]["robustness"].get("stability_score"),
                "metadata_available": bool(d["evidence"]["metadata"]["available"]),
            }
        return engine, out

    eng_native, native_outputs = run_pass(image_size)
    eng_224, compat224_outputs = run_pass(224)

    return {
        "engine_ready": eng_native.is_ready,
        "has_trained_weights": eng_native.has_trained_weights,
        "gradcam_verified": all(v["spatial_available"] for v in native_outputs.values()),
        "fft_verified": all(v["spectral_available"] for v in native_outputs.values()),
        "robustness_verified": all(v["stability_score"] is not None for v in native_outputs.values()),
        "metadata_verified": all(v["metadata_available"] for v in native_outputs.values()),
        "native_resolution": image_size,
        "demo_samples_native_res": native_outputs,
        "demo_samples_dropin_224": compat224_outputs,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--best-exp", type=str, required=True, help="Winning candidate folder under v3 checkpoints")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits_df = build_group_aware_splits(overwrite=False)

    # Full eval_locked (22,663) AND cohort-balanced eval_locked slice (for balanced ECE / calibration plots)
    eval_full_df = splits_df[splits_df["split"] == "eval_locked"].reset_index(drop=True)
    eval_bal_df = build_balanced_eval_df(splits_df, split_name="eval_locked", max_per_cohort_class=1000, seed=42)
    calib_bal_df = build_balanced_eval_df(splits_df, split_name="calib", max_per_cohort_class=600, seed=42)
    rob_df = build_balanced_eval_df(splits_df, split_name="eval_locked", max_per_cohort_class=75, seed=42)

    eval_bal_gidx_set = set(eval_bal_df["global_idx"].tolist())
    eval_bal_mask = eval_full_df["global_idx"].isin(eval_bal_gidx_set).to_numpy()
    eval_bal_sub_df = eval_full_df[eval_bal_mask].reset_index(drop=True)

    candidates = [
        ("baseline_v1", PROJECT_ROOT / "checkpoints" / "baseline_convnext" / "best_model.pt", 0.9995, False),
        ("signalscope_v2", PROJECT_ROOT / "checkpoints" / "additional_training" / "exp3_5ep" / "best_model.pt", 0.9986, False),
    ]
    ckpt_root = V3_OUT_DIR / "checkpoints"
    for exp_dir in sorted(ckpt_root.iterdir()):
        best_pt = exp_dir / "best_model.pt"
        if exp_dir.is_dir() and best_pt.exists() and not exp_dir.name.startswith("res_study_"):
            candidates.append((exp_dir.name, best_pt, None, exp_dir.name == args.best_exp))

    comparison: Dict[str, Any] = {
        "eval_locked_total_samples": int(len(eval_full_df)),
        "eval_balanced_samples": int(len(eval_bal_sub_df)),
        "calib_balanced_samples": int(len(calib_bal_df)),
        "models": {},
    }

    best_info: Dict[str, Any] = {}

    for name, ckpt_path, fixed_t, is_best in candidates:
        print(f"\nEvaluating [{name}] from {ckpt_path}...", flush=True)
        model, res = load_model_from_ckpt(ckpt_path, device)
        eval_bs = 128 if res <= 288 else 64

        # Calibration temperature
        if fixed_t is None:
            cy, clogits = collect_logits(model, calib_bal_df, res, device, batch_size=eval_bs)
            cal_fit = fit_temperature_on_calib(clogits, cy, device)
            used_t = cal_fit["temperature"]
        else:
            used_t = fixed_t

        # Full eval_locked (single inference pass; slice balanced cohort view directly)
        ey, elogits = collect_logits(model, eval_full_df, res, device, batch_size=eval_bs)
        full_metrics_raw = compute_metrics_bundle(
            ey, elogits, eval_full_df["source_cohort"].to_numpy(), eval_full_df["orig_path"].to_numpy(), temperature=1.0
        )
        full_metrics_cal = compute_metrics_bundle(
            ey, elogits, eval_full_df["source_cohort"].to_numpy(), eval_full_df["orig_path"].to_numpy(), temperature=used_t
        )

        # Cohort-balanced eval_locked (for fair aggregate ECE / PR-AUC / threshold without 72% CIFAKE skew)
        by = ey[eval_bal_mask]
        blogits = elogits[eval_bal_mask]
        bal_metrics_raw = compute_metrics_bundle(
            by, blogits, eval_bal_sub_df["source_cohort"].to_numpy(), eval_bal_sub_df["orig_path"].to_numpy(), temperature=1.0
        )
        bal_metrics_cal = compute_metrics_bundle(
            by, blogits, eval_bal_sub_df["source_cohort"].to_numpy(), eval_bal_sub_df["orig_path"].to_numpy(), temperature=used_t
        )

        print(
            f"  [{name}] T={used_t:.4f} | Full ROC-AUC={full_metrics_cal['overall']['roc_auc']:.4f} | "
            f"Cohort-Macro AUC={full_metrics_cal['cohort_balanced_macro']['macro_roc_auc']:.4f} | "
            f"Bal ECE: {bal_metrics_raw['overall']['ece']:.4f} -> {bal_metrics_cal['overall']['ece']:.4f}",
            flush=True,
        )

        comparison["models"][name] = {
            "checkpoint_path": str(ckpt_path),
            "input_resolution": res,
            "temperature": used_t,
            "eval_full": full_metrics_cal,
            "eval_balanced_raw": bal_metrics_raw,
            "eval_balanced_calibrated": bal_metrics_cal,
        }

        if is_best:
            best_info = {
                "name": name,
                "ckpt_path": ckpt_path,
                "res": res,
                "temperature": used_t,
                "by": by,
                "blogits": blogits,
            }

    comp_path = V3_OUT_DIR / "comparisons" / "v1_v2_v3_full_evaluation.json"
    comp_path.parent.mkdir(parents=True, exist_ok=True)
    comparison["elapsed_seconds"] = round(time.time() - t0, 2)
    with open(comp_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    # Save calibration artifacts, robustness comparison (v2 vs best v3), and compatibility check
    if best_info:
        cal_dir = V3_OUT_DIR / "calibration"
        cal_dir.mkdir(parents=True, exist_ok=True)
        scaler_json = cal_dir / "temperature_scaler_v3.json"
        scaler = TemperatureScaler()
        with torch.no_grad():
            scaler.log_temperature.fill_(float(np.log(best_info["temperature"])))
        scaler.save(scaler_json)

        rel_png = cal_dir / "reliability_diagram_v3.png"
        save_reliability_diagram(
            best_info["by"], best_info["blogits"], best_info["temperature"], rel_png, best_info["name"]
        )

        # Robustness comparison: v2 vs best v3
        v2_model, v2_res = load_model_from_ckpt(
            PROJECT_ROOT / "checkpoints" / "additional_training" / "exp3_5ep" / "best_model.pt", device
        )
        v3_model, v3_res = load_model_from_ckpt(best_info["ckpt_path"], device)

        print(f"\nRunning 7-condition Robustness Benchmark on {len(rob_df)} eval samples (v2 vs {best_info['name']})...", flush=True)
        rob_v2 = run_robustness_suite(v2_model, v2_res, 0.9986, rob_df, device)
        rob_v3 = run_robustness_suite(v3_model, v3_res, best_info["temperature"], rob_df, device)
        rob_out = {"v2": rob_v2, "v3_candidate": rob_v3, "v3_name": best_info["name"]}
        rob_path = V3_OUT_DIR / "robustness" / "v2_vs_v3_robustness.json"
        rob_path.parent.mkdir(parents=True, exist_ok=True)
        with open(rob_path, "w", encoding="utf-8") as f:
            json.dump(rob_out, f, indent=2)

        print(f"\nVerifying SignalScopeInferenceEngine compatibility with {best_info['name']}...", flush=True)
        compat = verify_inference_compatibility(best_info["ckpt_path"], scaler_json, best_info["res"])
        compat_path = V3_OUT_DIR / "explainability" / "v3_compatibility_check.json"
        compat_path.parent.mkdir(parents=True, exist_ok=True)
        with open(compat_path, "w", encoding="utf-8") as f:
            json.dump(compat, f, indent=2)

    comp_path = V3_OUT_DIR / "comparisons" / "v1_v2_v3_full_evaluation.json"
    comp_path.parent.mkdir(parents=True, exist_ok=True)
    comparison["elapsed_seconds"] = round(time.time() - t0, 2)
    with open(comp_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    print(f"\nAll evaluations finished in {comparison['elapsed_seconds']}s -> {comp_path}", flush=True)


if __name__ == "__main__":
    main()
