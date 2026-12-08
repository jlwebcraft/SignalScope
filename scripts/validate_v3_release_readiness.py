"""SignalScope v3 Release-Readiness Validation, Scope-Filtered Evaluation & Diagnostic Plots.

Executes Phase B/C/E/F/G diagnostics comparing `signalscope-v2` (224x224, T=0.9986)
against `expB_imagenet_pretrained_288` (`signalscope-v3-candidate`, 288x288, T=1.6171):
1. SIH Scope-Compliant Subset Comparison (excluding `composite_faces_600x600` face-splices).
2. `web_art_photos_hires` sub-category analysis (photography vs paintings/art vs PNG graphics/infographics)
   with individual false-positive inspection.
3. Cohort-disaggregated 7-condition Robustness Root-Cause Analysis (FP vs FN flips under resize & screenshot).
4. Publication-grade ROC, Precision-Recall, Confusion Matrix, and Reliability Comparison plots.
"""

from io import BytesIO
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.inference.engine import SignalScopeInferenceEngine
from model.calibration import compute_brier_score, compute_ece
from model.evaluate import calculate_metrics
from model.robustness import (
    TRANSFORMATION_REGISTRY,
    compute_authenticity_stability_score,
    compute_mean_probability_drift,
    compute_prediction_flip_rate,
)
from model.v3_data import (
    V3_OUT_DIR,
    build_balanced_eval_df,
    build_group_aware_splits,
    get_v3_transforms,
    open_mmap_hf_dataset,
)
from scripts.evaluate_v3_candidates import collect_logits, load_model_from_ckpt


def categorize_web_sample(row: pd.Series) -> str:
    p = str(row["orig_path"]).lower()
    fmt = str(row["format"]).upper()
    if any(k in p for k in ("painting", "van-gogh", "picasso", "monet", "abstract", "artw", "draw", "sketch", "canvas", "oil")):
        return "paintings_and_artwork"
    if fmt == "PNG" or any(k in p for k in ("infographic", "chart", "diagram", "list-of", "banner", "logo", "poster", "icon", "slide")):
        return "graphics_and_pngs"
    if any(k in p for k in ("landscape", "mountain", "forest", "nature", "sunset", "beach", "lake", "river", "city", "building", "street", "bridge", "arch", "temple", "house", "room")):
        return "landscapes_and_architecture"
    return "general_photos_and_editorial"


class TransformedCohortDataset(Dataset):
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
        return self.tensor_tf(self.transform_fn(pil_img)), int(self.labels[idx])


def generate_diagnostic_plots(
    y_bal: np.ndarray,
    p_v2_bal: np.ndarray,
    p_v3_bal: np.ndarray,
    y_web: np.ndarray,
    p_v2_web: np.ndarray,
    p_v3_web: np.ndarray,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Combined ROC & PR Curves (Balanced 3-cohort in-scope & web_art_photos_hires)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=150)

    # ROC
    for label, yt, yp, col, ls in [
        ("v2 (224px) — 3-Cohort Bal", y_bal, p_v2_bal, "#64748b", "--"),
        ("v3 (288px) — 3-Cohort Bal", y_bal, p_v3_bal, "#0284c7", "-"),
        ("v2 (224px) — Web HiRes", y_web, p_v2_web, "#f59e0b", "--"),
        ("v3 (288px) — Web HiRes", y_web, p_v3_web, "#059669", "-"),
    ]:
        fpr, tpr, _ = roc_curve(yt, yp)
        auc_v = roc_auc_score(yt, yp)
        axes[0].plot(fpr, tpr, color=col, linestyle=ls, linewidth=2, label=f"{label} (AUC={auc_v:.4f})")
    axes[0].plot([0, 1], [0, 1], "k:", alpha=0.4)
    axes[0].set_title("ROC Curves: v2 (224px) vs v3 (288px)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(alpha=0.25)

    # PR
    for label, yt, yp, col, ls in [
        ("v2 (224px) — 3-Cohort Bal", y_bal, p_v2_bal, "#64748b", "--"),
        ("v3 (288px) — 3-Cohort Bal", y_bal, p_v3_bal, "#0284c7", "-"),
        ("v2 (224px) — Web HiRes", y_web, p_v2_web, "#f59e0b", "--"),
        ("v3 (288px) — Web HiRes", y_web, p_v3_web, "#059669", "-"),
    ]:
        prec, rec, _ = precision_recall_curve(yt, yp)
        ap_v = average_precision_score(yt, yp)
        axes[1].plot(rec, prec, color=col, linestyle=ls, linewidth=2, label=f"{label} (AP={ap_v:.4f})")
    axes[1].set_title("Precision-Recall Curves: v2 vs v3")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_dir / "v2_vs_v3_roc_pr_curves.png")
    plt.close(fig)

    # 2. Calibration Reliability Comparison (v2 vs v3 on 3-cohort balanced in-scope eval)
    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=150)
    ax.plot([0.5, 1.0], [0.5, 1.0], "k--", alpha=0.5, label="Ideal Calibration")
    for lbl, probs, col, marker in [
        ("signalscope-v2 (T=0.9986)", p_v2_bal, "#dc2626", "o"),
        ("signalscope-v3-cand (T=1.6171)", p_v3_bal, "#059669", "s"),
    ]:
        ece, _, bins = compute_ece(y_bal, probs, n_bins=15)
        xs = [b["avg_confidence"] for b in bins["bins"] if b["count"] > 0]
        ys = [b["avg_accuracy"] for b in bins["bins"] if b["count"] > 0]
        ax.plot(xs, ys, marker=marker, linewidth=2, color=col, label=f"{lbl} (ECE={ece:.4f})")
    ax.set_title("Reliability Diagram — SIH-Scoped Balanced Eval (v2 vs v3)")
    ax.set_xlabel("Predicted Confidence max(p, 1-p)")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.45, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_dir / "v2_vs_v3_reliability_comparison.png")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits_df = build_group_aware_splits(overwrite=False)
    eval_df = splits_df[splits_df["split"] == "eval_locked"].reset_index(drop=True)

    v2_ckpt = PROJECT_ROOT / "checkpoints" / "additional_training" / "exp3_5ep" / "best_model.pt"
    v3_ckpt = V3_OUT_DIR / "checkpoints" / "expB_imagenet_pretrained_288" / "best_model.pt"
    v3_scaler = V3_OUT_DIR / "calibration" / "temperature_scaler_v3.json"

    v2_model, _ = load_model_from_ckpt(v2_ckpt, device)
    v3_model, v3_res = load_model_from_ckpt(v3_ckpt, device)
    assert v3_res == 288

    # 1. Collect logits at exact model-appropriate resolutions (v2=224, v3=288)
    print("Collecting eval_locked logits for v2 (224x224) and v3 (288x288)...", flush=True)
    y_true, v2_logits = collect_logits(v2_model, eval_df, 224, device, batch_size=128)
    _, v3_logits = collect_logits(v3_model, eval_df, 288, device, batch_size=128)

    p_v2 = 1.0 / (1.0 + np.exp(-v2_logits / 0.9986))
    p_v3 = 1.0 / (1.0 + np.exp(-v3_logits / 1.61709))

    eval_df["p_v2"] = p_v2
    eval_df["p_v3"] = p_v3
    eval_df["web_cat"] = eval_df.apply(
        lambda r: categorize_web_sample(r) if r["source_cohort"] == "web_art_photos_hires" else r["source_cohort"],
        axis=1,
    )

    # 2. SIH Scope-Filtered Evaluation (excluding composite_faces_600x600 face-splices)
    in_scope_mask = eval_df["source_cohort"] != "composite_faces_600x600"
    in_scope_df = eval_df[in_scope_mask].reset_index(drop=True)
    in_scope_bal_df = build_balanced_eval_df(
        in_scope_df, split_name="eval_locked", max_per_cohort_class=1000, seed=42
    )
    bal_gidxs = set(in_scope_bal_df["global_idx"].tolist())
    bal_mask = eval_df["global_idx"].isin(bal_gidxs).to_numpy()

    def summarize_slice(df_slice: pd.DataFrame) -> Dict[str, Any]:
        yt = df_slice["label"].to_numpy(dtype=int)
        pv2 = df_slice["p_v2"].to_numpy(dtype=float)
        pv3 = df_slice["p_v3"].to_numpy(dtype=float)
        m2 = calculate_metrics(yt, pv2, 0.50)
        m3 = calculate_metrics(yt, pv3, 0.50)
        m2["pr_auc"] = round(float(average_precision_score(yt, pv2)), 4)
        m3["pr_auc"] = round(float(average_precision_score(yt, pv3)), 4)
        m2["ece"] = compute_ece(yt, pv2, 15)[0]
        m3["ece"] = compute_ece(yt, pv3, 15)[0]
        m2["brier"] = round(compute_brier_score(yt, pv2), 4)
        m3["brier"] = round(compute_brier_score(yt, pv3), 4)
        return {"n": len(df_slice), "v2": m2, "v3": m3}

    scope_eval = {
        "in_scope_full_3cohorts": summarize_slice(in_scope_df),
        "in_scope_balanced_3cohorts": summarize_slice(eval_df[bal_mask]),
        "non_face_in_scope_2cohorts": summarize_slice(
            eval_df[eval_df["source_cohort"].isin(["cifake_32x32", "web_art_photos_hires"])]
        ),
        "web_art_photos_hires_all": summarize_slice(eval_df[eval_df["source_cohort"] == "web_art_photos_hires"]),
        "web_art_photos_hires_by_category": {},
    }

    web_df = eval_df[eval_df["source_cohort"] == "web_art_photos_hires"]
    for cat, cgrp in web_df.groupby("web_cat"):
        yt = cgrp["label"].to_numpy(dtype=int)
        pv2 = cgrp["p_v2"].to_numpy(dtype=float)
        pv3 = cgrp["p_v3"].to_numpy(dtype=float)
        entry: Dict[str, Any] = {
            "total": int(len(cgrp)),
            "real_n": int(np.sum(yt == 0)),
            "fake_n": int(np.sum(yt == 1)),
            "v2_acc": round(float(np.mean((pv2 >= 0.50) == yt)), 4),
            "v3_acc": round(float(np.mean((pv3 >= 0.50) == yt)), 4),
            "v2_fpr": round(float(np.mean(pv2[yt == 0] >= 0.50)), 4) if np.any(yt == 0) else None,
            "v3_fpr": round(float(np.mean(pv3[yt == 0] >= 0.50)), 4) if np.any(yt == 0) else None,
            "v2_auc": round(float(roc_auc_score(yt, pv2)), 4) if len(np.unique(yt)) > 1 else None,
            "v3_auc": round(float(roc_auc_score(yt, pv3)), 4) if len(np.unique(yt)) > 1 else None,
        }
        scope_eval["web_art_photos_hires_by_category"][str(cat)] = entry

    # Real-only FPR across every valid real subgroup
    scope_eval["real_only_false_positives"] = {}
    for cohort, cgrp in eval_df.groupby("source_cohort"):
        rgrp = cgrp[cgrp["label"] == 0]
        scope_eval["real_only_false_positives"][str(cohort)] = {
            "real_n": int(len(rgrp)),
            "v2_fp": int(np.sum(rgrp["p_v2"] >= 0.50)),
            "v2_fpr": round(float(np.mean(rgrp["p_v2"] >= 0.50)), 4),
            "v3_fp": int(np.sum(rgrp["p_v3"] >= 0.50)),
            "v3_fpr": round(float(np.mean(rgrp["p_v3"] >= 0.50)), 4),
        }

    # 3. Diagnostic plots
    generate_diagnostic_plots(
        eval_df.loc[bal_mask, "label"].to_numpy(dtype=int),
        eval_df.loc[bal_mask, "p_v2"].to_numpy(dtype=float),
        eval_df.loc[bal_mask, "p_v3"].to_numpy(dtype=float),
        web_df["label"].to_numpy(dtype=int),
        web_df["p_v2"].to_numpy(dtype=float),
        web_df["p_v3"].to_numpy(dtype=float),
        V3_OUT_DIR / "comparisons",
    )

    # 4. Cohort-disaggregated Robustness Root-Cause Analysis (600 samples)
    print("Running cohort-disaggregated 7-condition robustness diagnostics...", flush=True)
    rob_df = build_balanced_eval_df(splits_df, split_name="eval_locked", max_per_cohort_class=75, seed=42).reset_index(drop=True)
    hf_ds = open_mmap_hf_dataset()

    def eval_rob_per_cohort(model, res: int, temp: float):
        tf = get_v3_transforms(res, is_training=False)
        probs_map: Dict[str, np.ndarray] = {}
        for cname, (fn, _) in TRANSFORMATION_REGISTRY.items():
            ds = TransformedCohortDataset(hf_ds, rob_df, fn, tf)
            loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
            ps = []
            with torch.no_grad():
                for x, _ in loader:
                    x = x.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        logits = model(x).squeeze(-1) / temp
                        ps.extend(torch.sigmoid(logits).cpu().numpy().tolist())
            probs_map[cname] = np.array(ps, dtype=float)

        orig = probs_map["original"]
        y_rob = rob_df["label"].to_numpy(dtype=int)
        cohorts_rob = rob_df["source_cohort"].to_numpy()
        out = {}
        for cohort in sorted(np.unique(cohorts_rob)):
            cmask = cohorts_rob == cohort
            cy = y_rob[cmask]
            co = orig[cmask]
            c_res = {}
            for cname, cp_all in probs_map.items():
                cp = cp_all[cmask]
                orig_pred = (co >= 0.50).astype(int)
                new_pred = (cp >= 0.50).astype(int)
                fp_flips = int(np.sum((cy == 0) & (orig_pred == 0) & (new_pred == 1)))
                fn_flips = int(np.sum((cy == 1) & (orig_pred == 1) & (new_pred == 0)))
                total_flips = int(np.sum(orig_pred != new_pred))
                c_res[cname] = {
                    "auc": round(float(roc_auc_score(cy, cp)), 4),
                    "fpr": round(float(np.mean(cp[cy == 0] >= 0.50)), 4),
                    "recall": round(float(np.mean(cp[cy == 1] >= 0.50)), 4),
                    "flip_rate": round(float(total_flips / len(cy)), 4),
                    "real_to_fake_fp_flips": fp_flips,
                    "fake_to_real_fn_flips": fn_flips,
                    "mean_drift": round(float(np.mean(np.abs(cp - co))), 4),
                }
            out[str(cohort)] = c_res
        return out

    rob_diag = {
        "sample_count": int(len(rob_df)),
        "v2_by_cohort": eval_rob_per_cohort(v2_model, 224, 0.9986),
        "v3_by_cohort": eval_rob_per_cohort(v3_model, 288, 1.61709),
    }

    # 5. Live SignalScopeInferenceEngine regression check (v2=224 vs v3=288)
    eng_v2 = SignalScopeInferenceEngine(model_version="signalscope-v2", device="cuda")
    eng_v3 = SignalScopeInferenceEngine(
        checkpoint_path=str(v3_ckpt),
        scaler_path=str(v3_scaler),
        device="cuda",
    )
    samples_dir = PROJECT_ROOT / "frontend" / "public" / "samples"
    demo_comp = {}
    for sname in ["authentic_real.jpg", "synthetic_ai.jpg", "borderline_uncertain.jpg"]:
        with Image.open(samples_dir / sname) as im:
            pil_im = im.convert("RGB")
        r2 = eng_v2.analyze(pil_im).to_evidence_object()
        r3 = eng_v3.analyze(pil_im).to_evidence_object()
        demo_comp[sname] = {
            "v2": {
                "input_size": eng_v2.input_size,
                "verdict": r2["verdict"],
                "prob": r2["calibrated_probability"],
                "stability": r2["evidence"]["robustness"]["stability_score"],
            },
            "v3": {
                "input_size": eng_v3.input_size,
                "verdict": r3["verdict"],
                "prob": r3["calibrated_probability"],
                "stability": r3["evidence"]["robustness"]["stability_score"],
            },
        }

    final_out = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "scope_filtered_evaluation": scope_eval,
        "robustness_by_cohort": rob_diag,
        "engine_demo_comparison": demo_comp,
    }
    out_json = V3_OUT_DIR / "comparisons" / "v3_release_validation_details.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(final_out, f, indent=2)
    print(f"Release validation details saved in {final_out['elapsed_seconds']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
