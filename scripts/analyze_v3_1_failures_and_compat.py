"""False-Positive Forensics, Calibration Plots, Comparison Figures & Inference Compatibility for SignalScope v3.1.

Generates:
1. Detailed false-positive & false-negative breakdown across:
   - `eval_locked` (`web_art_photos_hires` subcategories, `cifake_32x32`, `faces_256x256`)
   - External authentic photos (`flickr30k_test` 3,236 + `tiny_genimage_val/Real` 875)
   - External modern generators (`FLUX`, `DALL-E 3`, `ADM`, `BigGAN`, `GLIDE`, `Midjourney`, `SD15`, `VQDM`, `Wukong`)
2. Calibration Temperature Scaler JSON + Reliability Diagram comparing `v2`, `v3_expB`, and best `v3.1` candidate.
3. Multi-model cohort + cross-generator bar chart.
4. Full `SignalScopeInferenceEngine` verification (`v1`, `v2`, `v3_expB`, best `v3.1`) on demo samples & evidence modules.
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.inference.engine import SignalScopeInferenceEngine
from model.calibration import TemperatureScaler, compute_ece
from model.v3_1_data import (
    IN_SCOPE_V31_COHORTS,
    V31_OUT_DIR,
    build_group_aware_splits,
    categorize_web_sample,
)
from model.v3_data import build_balanced_eval_df
from scripts.evaluate_v3_1_candidates import collect_external_logits
from scripts.evaluate_v3_candidates import collect_logits, load_model_from_ckpt


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def plot_reliability_comparison(
    y_bal: np.ndarray,
    probs_map: Dict[str, np.ndarray],
    out_png: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 5.2), dpi=150)
    ax.plot([0.5, 1.0], [0.5, 1.0], "k--", alpha=0.5, label="Perfect Calibration")
    palette = ["#64748b", "#0284c7", "#059669", "#d97706"]
    markers = ["o", "s", "^", "D"]
    for idx, (lbl, probs) in enumerate(probs_map.items()):
        ece, _, bins = compute_ece(y_bal, probs, n_bins=15)
        xs = [b["avg_confidence"] for b in bins["bins"] if b["count"] > 0]
        ys = [b["avg_accuracy"] for b in bins["bins"] if b["count"] > 0]
        ax.plot(
            xs,
            ys,
            marker=markers[idx % len(markers)],
            linewidth=2,
            color=palette[idx % len(palette)],
            label=f"{lbl} (ECE={ece:.4f})",
        )
    ax.set_title("Reliability Diagram — 3-Cohort Balanced Eval (v2 vs v3 vs v3.1)")
    ax.set_xlabel("Predicted Confidence max(p, 1-p)")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.45, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)


def plot_model_comparison_charts(eval_json: Dict[str, Any], models_to_plot: List[str], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)
    colors = ["#94a3b8", "#64748b", "#0284c7", "#10b981", "#f59e0b", "#8b5cf6"]

    # Panel 1: Internal In-Scope Cohorts + Web Subcategories AUC
    metrics_left = ["cifake_32x32", "faces_256x256", "web_art_photos_hires", "web_general_photos", "web_graphics_pngs"]
    titles_left = ["CIFAKE 32px", "Faces 256px", "Web HiRes All", "Web Photos", "Web PNGs"]
    x1 = np.arange(len(metrics_left))
    w1 = 0.8 / max(1, len(models_to_plot))
    for i, m in enumerate(models_to_plot):
        md = eval_json["models"][m]["internal_eval_locked"]
        vals = [
            md["per_cohort"]["cifake_32x32"]["roc_auc"],
            md["per_cohort"]["faces_256x256"]["roc_auc"],
            md["per_cohort"]["web_art_photos_hires"]["roc_auc"],
            md["web_subcategories"]["general_photos_and_editorial"]["roc_auc"],
            md["web_subcategories"]["graphics_and_pngs"]["roc_auc"],
        ]
        off = (i - (len(models_to_plot) - 1) / 2.0) * w1
        axes[0].bar(x1 + off, vals, w1, label=m, color=colors[i % len(colors)])
    axes[0].set_ylim(0.4, 1.08)
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels(titles_left, fontsize=9, fontweight="bold")
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("Internal Locked Cohorts & Web Subcategories")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7.5, loc="lower right")

    # Panel 2: External Cross-Generator & Authentic Real Specificity
    metrics_right = ["Ext Real Spec", "FLUX AUC", "DALL-E 3 AUC", "Midjourney AUC", "SD15 AUC", "Mean 9-Gen AUC"]
    x2 = np.arange(len(metrics_right))
    for i, m in enumerate(models_to_plot):
        ext = eval_json["models"][m]["external_benchmark"]
        vals = [
            ext["macro_generator_summary"]["overall_ext_real_specificity"],
            ext["per_generator"]["flux"]["roc_auc_vs_ext_real"],
            ext["per_generator"]["dalle-3"]["roc_auc_vs_ext_real"],
            ext["per_generator"]["Midjourney"]["roc_auc_vs_ext_real"],
            ext["per_generator"]["SD15"]["roc_auc_vs_ext_real"],
            ext["macro_generator_summary"]["mean_roc_auc_vs_ext_real"],
        ]
        off = (i - (len(models_to_plot) - 1) / 2.0) * w1
        axes[1].bar(x2 + off, vals, w1, label=m, color=colors[i % len(colors)])
    axes[1].set_ylim(0.0, 1.08)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(metrics_right, fontsize=8.5, fontweight="bold", rotation=15)
    axes[1].set_ylabel("Specificity / ROC-AUC")
    axes[1].set_title("Independent External Benchmark (7,036 Images)")
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def run_analysis(best_exp: str, models_to_plot: List[str]) -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    comp_path = V31_OUT_DIR / "comparisons" / "v3_1_full_evaluation.json"
    with open(comp_path, "r", encoding="utf-8") as f:
        eval_json = json.load(f)

    best_info = eval_json["models"][best_exp]
    best_ckpt = Path(best_info["checkpoint_path"])
    best_temp = float(best_info["calibration"]["temperature"])

    # 1. Save best calibration temperature scaler JSON
    cal_dir = V31_OUT_DIR / "calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    scaler_json = cal_dir / "temperature_scaler_v3_1.json"
    scaler = TemperatureScaler()
    with torch.no_grad():
        scaler.log_temperature.fill_(float(np.log(best_temp)))
    scaler.save(scaler_json)

    # 2. Collect balanced eval predictions for reliability diagram & detailed FP forensics
    splits_df = build_group_aware_splits(overwrite=False)
    eval_df = splits_df[splits_df["split"] == "eval_locked"].reset_index(drop=True)
    eval_df["web_cat"] = np.where(
        eval_df["source_cohort"] == "web_art_photos_hires",
        [categorize_web_sample(p, f) for p, f in zip(eval_df["orig_path"], eval_df["format"])],
        eval_df["source_cohort"],
    )
    in_scope_mask = eval_df["source_cohort"].isin(IN_SCOPE_V31_COHORTS).to_numpy()
    in_bal_df = build_balanced_eval_df(eval_df[in_scope_mask], split_name="eval_locked", max_per_cohort_class=1000, seed=42)
    bal_mask = eval_df["global_idx"].isin(set(in_bal_df["global_idx"])).to_numpy()
    y_bal = eval_df.loc[bal_mask, "label"].to_numpy(int)

    probs_for_rel: Dict[str, np.ndarray] = {}
    best_eval_probs = None
    for m_key in ["signalscope_v2", "v3_expB", best_exp]:
        if m_key not in eval_json["models"]:
            continue
        mp = Path(eval_json["models"][m_key]["checkpoint_path"])
        mt = float(eval_json["models"][m_key]["calibration"]["temperature"])
        m_obj, m_res = load_model_from_ckpt(mp, device)
        _, logits = collect_logits(m_obj, eval_df, m_res, device, batch_size=128)
        probs_all = 1.0 / (1.0 + np.exp(-logits / mt))
        probs_for_rel[m_key] = probs_all[bal_mask]
        if m_key == best_exp:
            best_eval_probs = probs_all
        del m_obj
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    plot_reliability_comparison(y_bal, probs_for_rel, cal_dir / "reliability_diagram_v3_1.png")
    plot_model_comparison_charts(eval_json, models_to_plot, V31_OUT_DIR / "comparisons" / "v3_1_comparison_chart.png")

    # 3. False-Positive Deep-Dive (Internal web_art_photos_hires + External flickr30k_test & tiny_genimage Real)
    assert best_eval_probs is not None
    eval_df["p_cal"] = best_eval_probs
    eval_df["is_fp"] = (eval_df["label"] == 0) & (eval_df["p_cal"] >= 0.50)
    eval_df["in_corridor"] = (eval_df["p_cal"] >= 0.40) & (eval_df["p_cal"] <= 0.60)

    web_real = eval_df[(eval_df["source_cohort"] == "web_art_photos_hires") & (eval_df["label"] == 0)]
    web_fps = web_real[web_real["is_fp"]].sort_values("p_cal", ascending=False)
    web_fp_list = [
        {
            "global_idx": int(r["global_idx"]),
            "web_cat": str(r["web_cat"]),
            "orig_path": str(r["orig_path"]),
            "dims": f"{int(r['width'])}x{int(r['height'])}",
            "format": str(r["format"]),
            "p_cal": round(float(r["p_cal"]), 4),
            "caught_by_uncertain_corridor": bool(r["in_corridor"]),
        }
        for _, r in web_fps.iterrows()
    ]

    ext_df = pd.read_parquet(V31_OUT_DIR / "manifests" / "v3_1_external_benchmark.parquet")
    best_model_obj, best_res = load_model_from_ckpt(best_ckpt, device)
    _, ext_logits = collect_external_logits(best_model_obj, ext_df, best_res, device, batch_size=64)
    ext_df["p_cal"] = 1.0 / (1.0 + np.exp(-ext_logits / best_temp))
    ext_df["is_fp"] = (ext_df["label"] == 0) & (ext_df["p_cal"] >= 0.50)
    ext_df["in_corridor"] = (ext_df["p_cal"] >= 0.40) & (ext_df["p_cal"] <= 0.60)

    ext_real_fps = ext_df[ext_df["is_fp"]].sort_values("p_cal", ascending=False)
    fp_report = {
        "best_candidate": best_exp,
        "checkpoint_sha256": sha256_file(best_ckpt),
        "temperature": best_temp,
        "internal_web_real_count": int(len(web_real)),
        "internal_web_fp_count": int(len(web_fps)),
        "internal_web_fp_in_corridor": int(web_fps["in_corridor"].sum()),
        "internal_web_fps": web_fp_list,
        "external_real_count": int((ext_df["label"] == 0).sum()),
        "external_real_fp_count": int(len(ext_real_fps)),
        "external_real_fp_rate": round(float(len(ext_real_fps) / max(1, (ext_df["label"] == 0).sum())), 4),
        "external_real_fp_in_corridor": int(ext_real_fps["in_corridor"].sum()),
        "external_top_fps": [
            {
                "source_dataset": str(r["source_dataset"]),
                "row_idx": int(r["row_idx"]),
                "dims": f"{int(r['width'])}x{int(r['height'])}",
                "p_cal": round(float(r["p_cal"]), 4),
                "caught_by_uncertain_corridor": bool(r["in_corridor"]),
            }
            for _, r in ext_real_fps.head(15).iterrows()
        ],
    }
    with open(V31_OUT_DIR / "comparisons" / "v3_1_false_positive_analysis.json", "w", encoding="utf-8") as f:
        json.dump(fp_report, f, indent=2)

    # 4. SignalScopeInferenceEngine Compatibility Check across v2 vs best v3.1
    eng_v2 = SignalScopeInferenceEngine(model_version="signalscope-v2", device=str(device))
    eng_v31 = SignalScopeInferenceEngine(checkpoint_path=str(best_ckpt), scaler_path=str(scaler_json), device=str(device))
    assert eng_v2.input_size == 224
    assert eng_v31.input_size == best_res

    samples_dir = PROJECT_ROOT / "frontend" / "public" / "samples"
    demo_results = {}
    for sname in ("authentic_real.jpg", "synthetic_ai.jpg", "borderline_uncertain.jpg"):
        with Image.open(samples_dir / sname) as im:
            pil_im = im.convert("RGB")
        r2 = eng_v2.analyze(pil_im).to_evidence_object()
        r31 = eng_v31.analyze(pil_im).to_evidence_object()
        demo_results[sname] = {
            "v2": {
                "input_size": eng_v2.input_size,
                "verdict": r2["verdict"],
                "probability": round(float(r2["calibrated_probability"]), 4),
                "stability": round(float(r2["evidence"]["robustness"]["stability_score"]), 4),
                "spatial_ok": bool(r2["evidence"]["spatial"]["available"]),
                "spectral_ok": bool(r2["evidence"]["spectral"]["available"]),
            },
            "v3_1": {
                "input_size": eng_v31.input_size,
                "verdict": r31["verdict"],
                "probability": round(float(r31["calibrated_probability"]), 4),
                "stability": round(float(r31["evidence"]["robustness"]["stability_score"]), 4),
                "spatial_ok": bool(r31["evidence"]["spatial"]["available"]),
                "spectral_ok": bool(r31["evidence"]["spectral"]["available"]),
                "metadata_ok": bool(r31["evidence"]["metadata"]["available"]),
            },
        }

    compat_out = {
        "best_candidate": best_exp,
        "checkpoint_sha256": sha256_file(best_ckpt),
        "input_resolution_resolved": eng_v31.input_size,
        "temperature_resolved": round(float(eng_v31.scaler.temperature), 6),
        "v2_preserved_input_size": eng_v2.input_size,
        "all_modules_ok": all(
            v["v3_1"]["spatial_ok"] and v["v3_1"]["spectral_ok"] and v["v3_1"]["metadata_ok"]
            for v in demo_results.values()
        ),
        "demo_samples": demo_results,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    exp_dir = V31_OUT_DIR / "explainability"
    exp_dir.mkdir(parents=True, exist_ok=True)
    with open(exp_dir / "v3_1_compatibility_check.json", "w", encoding="utf-8") as f:
        json.dump(compat_out, f, indent=2)
    print(json.dumps(compat_out, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--best-exp", type=str, required=True)
    parser.add_argument("--plot-models", nargs="+", required=True)
    args = parser.parse_args()
    run_analysis(args.best_exp, args.plot_models)


if __name__ == "__main__":
    main()
