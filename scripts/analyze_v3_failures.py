"""Detailed Failure Analysis & Comparison Figure Generator for SignalScope v3.

Inspects false positives & false negatives of `expB_imagenet_pretrained_288` on `eval_locked`
and generates:
- outputs/experiments/signalscope_v3/comparisons/v3_failure_analysis.json
- outputs/experiments/signalscope_v3/comparisons/v1_v2_v3_comparison_chart.png
"""

import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.v3_data import V3_OUT_DIR, build_group_aware_splits
from scripts.evaluate_v3_candidates import collect_logits, load_model_from_ckpt


def generate_comparison_chart(eval_json_path: Path, out_png: Path) -> None:
    with open(eval_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    models = ["baseline_v1", "signalscope_v2", "expA_v2_finetune_288", "expC_source_disjoint_288", "expB_imagenet_pretrained_288"]
    labels = ["v1 (Baseline)", "v2 (Prod)", "v3 ExpA (v2-FT)", "v3 ExpC (Disjoint)", "v3 ExpB (Pretrained)"]
    cohorts = ["cifake_32x32", "faces_256x256", "composite_faces_600x600", "web_art_photos_hires"]
    cohort_titles = ["CIFAKE 32x32", "Faces 256x256", "Composite 600x600", "Web Art/Photos HiRes"]

    x = np.arange(len(cohorts))
    width = 0.16

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    colors = ["#94a3b8", "#64748b", "#38bdf8", "#f59e0b", "#059669"]
    for idx, (m, lbl, col) in enumerate(zip(models, labels, colors)):
        aucs = [data["models"][m]["eval_full"]["per_cohort"][c]["roc_auc"] for c in cohorts]
        offset = (idx - 2) * width
        bars = ax.bar(x + offset, aucs, width, label=lbl, color=col)
        for b, val in zip(bars, aucs):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.01, f"{val:.2f}", ha="center", va="bottom", fontsize=7, rotation=90)

    ax.set_ylim(0.35, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(cohort_titles, fontsize=10, fontweight="bold")
    ax.set_ylabel("ROC-AUC on Locked Holdout (N=22,663)", fontsize=10)
    ax.set_title("SignalScope v1 vs v2 vs v3 Candidates — Per-Cohort Locked Evaluation ROC-AUC", fontsize=11, fontweight="bold")
    ax.axhline(0.50, color="#ef4444", linestyle=":", linewidth=1, label="Random Chance (0.50)")
    ax.legend(loc="lower right", ncol=2, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits_df = build_group_aware_splits(overwrite=False)
    eval_df = splits_df[splits_df["split"] == "eval_locked"].reset_index(drop=True)

    ckpt_path = V3_OUT_DIR / "checkpoints" / "expB_imagenet_pretrained_288" / "best_model.pt"
    model, res = load_model_from_ckpt(ckpt_path, device)
    with open(V3_OUT_DIR / "calibration" / "temperature_scaler_v3.json", "r", encoding="utf-8") as f:
        temp = float(json.load(f)["temperature"])

    y_true, logits = collect_logits(model, eval_df, res, device, batch_size=128)
    probs = 1.0 / (1.0 + np.exp(-logits / temp))

    eval_df["p_cal"] = probs
    eval_df["pred"] = (probs >= 0.50).astype(int)
    eval_df["is_fp"] = (eval_df["label"] == 0) & (eval_df["pred"] == 1)
    eval_df["is_fn"] = (eval_df["label"] == 1) & (eval_df["pred"] == 0)
    eval_df["in_uncertain_band"] = (eval_df["p_cal"] >= 0.40) & (eval_df["p_cal"] <= 0.60)

    failure_summary: dict = {
        "model": "expB_imagenet_pretrained_288",
        "temperature": temp,
        "total_eval": int(len(eval_df)),
        "total_fp": int(eval_df["is_fp"].sum()),
        "total_fn": int(eval_df["is_fn"].sum()),
        "fp_inside_uncertain_corridor": int((eval_df["is_fp"] & eval_df["in_uncertain_band"]).sum()),
        "fn_inside_uncertain_corridor": int((eval_df["is_fn"] & eval_df["in_uncertain_band"]).sum()),
        "by_cohort": {},
        "sample_high_res_fps": [],
        "sample_high_res_fns": [],
    }

    for cohort, grp in eval_df.groupby("source_cohort"):
        fps = grp[grp["is_fp"]]
        fns = grp[grp["is_fn"]]
        failure_summary["by_cohort"][str(cohort)] = {
            "total": int(len(grp)),
            "fp_count": int(len(fps)),
            "fn_count": int(len(fns)),
            "fp_in_corridor": int(fps["in_uncertain_band"].sum()),
            "fn_in_corridor": int(fns["in_uncertain_band"].sum()),
            "fp_mean_conf": round(float(fps["p_cal"].mean()), 4) if len(fps) else None,
            "fn_mean_conf": round(float((1.0 - fns["p_cal"]).mean()), 4) if len(fns) else None,
            "fp_median_max_dim": int(np.median(np.maximum(fps["width"], fps["height"]))) if len(fps) else None,
            "fn_median_max_dim": int(np.median(np.maximum(fns["width"], fns["height"]))) if len(fns) else None,
        }

    web_fps = eval_df[(eval_df["source_cohort"] == "web_art_photos_hires") & eval_df["is_fp"]].sort_values("p_cal", ascending=False)
    web_fns = eval_df[(eval_df["source_cohort"] == "web_art_photos_hires") & eval_df["is_fn"]].sort_values("p_cal", ascending=True)

    for _, r in web_fps.iterrows():
        failure_summary["sample_high_res_fps"].append({
            "global_idx": int(r["global_idx"]),
            "orig_path": str(r["orig_path"]),
            "dims": f"{int(r['width'])}x{int(r['height'])}",
            "format": str(r["format"]),
            "p_cal": round(float(r["p_cal"]), 4),
        })
    for _, r in web_fns.iterrows():
        failure_summary["sample_high_res_fns"].append({
            "global_idx": int(r["global_idx"]),
            "orig_path": str(r["orig_path"]),
            "dims": f"{int(r['width'])}x{int(r['height'])}",
            "format": str(r["format"]),
            "p_cal": round(float(r["p_cal"]), 4),
        })

    # Also check composite_faces_600x600 difficulty breakdown
    comp = eval_df[eval_df["source_cohort"] == "composite_faces_600x600"]
    comp_err = {}
    for pfx in ("easy_", "mid_", "hard_"):
        sub = comp[comp["orig_path"].str.lower().str.startswith(pfx)]
        comp_err[pfx.rstrip("_")] = {
            "count": int(len(sub)),
            "fn_count": int(sub["is_fn"].sum()),
            "fn_rate": round(float(sub["is_fn"].mean()), 4) if len(sub) else 0.0,
        }
    failure_summary["composite_difficulty_errors"] = comp_err

    out_json = V3_OUT_DIR / "comparisons" / "v3_failure_analysis.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(failure_summary, f, indent=2)

    generate_comparison_chart(
        V3_OUT_DIR / "comparisons" / "v1_v2_v3_full_evaluation.json",
        V3_OUT_DIR / "comparisons" / "v1_v2_v3_comparison_chart.png",
    )
    print(f"Failure analysis & comparison chart saved in {time.time() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
