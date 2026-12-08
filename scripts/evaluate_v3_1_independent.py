"""Independent Zero-Overlap Holdout Evaluation & Operating-Point Audit for SignalScope v3.1.

Evaluates frozen `signalscope-v2` (T=0.9986, 224x224), `v3_expB` (T=1.6171, 288x288),
and `exp31F_diverse_refined_288` (T=0.974612, 288x288) on identical images from the
newly acquired `v3_1_independent_holdout.parquet` manifest, computing:
- Overall, Balanced-Category, Per-Category, Per-Unseen-Generator, Format, and Resolution metrics
- 95% Bootstrap Confidence Intervals
- Controlled format-matched real vs unseen-AI controls (JPEG Q=90 vs PNG vs Native)
- Operating-point sensitivity/specificity sweep on the dev benchmark + holdout comparison at fixed 0.50
"""

from io import BytesIO
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.calibration import compute_brier_score, compute_ece
from model.evaluate import calculate_metrics
from model.v3_1_data import V31_OUT_DIR, get_v3_1_transforms
from model.v3_data import V3_OUT_DIR
from scripts.audit_v3_1_source_bias import ControlledInterventionDataset, predict_probs
from scripts.evaluate_v3_candidates import load_model_from_ckpt

COMP_DIR = V31_OUT_DIR / "comparisons"


def bootstrap_auc_and_fpr(y_true: np.ndarray, probs: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.RandomState(seed)
    n = len(y_true)
    aucs, fprs, recs = [], [], []
    has_both = len(np.unique(y_true)) > 1
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yb, pb = y_true[idx], probs[idx]
        if has_both and len(np.unique(yb)) > 1:
            aucs.append(float(roc_auc_score(yb, pb)))
        if np.any(yb == 0):
            fprs.append(float(np.mean(pb[yb == 0] >= 0.50)))
        if np.any(yb == 1):
            recs.append(float(np.mean(pb[yb == 1] >= 0.50)))
    out: Dict[str, Any] = {}
    if aucs:
        out["roc_auc_ci95"] = [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)]
    if fprs:
        out["fpr_ci95"] = [round(float(np.percentile(fprs, 2.5)), 4), round(float(np.percentile(fprs, 97.5)), 4)]
    if recs:
        out["recall_ci95"] = [round(float(np.percentile(recs, 2.5)), 4), round(float(np.percentile(recs, 97.5)), 4)]
    return out


def compute_bundle(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    if len(np.unique(y_true)) > 1:
        m = calculate_metrics(y_true, probs, operating_threshold=0.50)
        m["pr_auc"] = round(float(average_precision_score(y_true, probs)), 4)
        m["ece"] = round(float(compute_ece(y_true, probs, 15)[0]), 4)
        m["brier_score"] = round(float(compute_brier_score(y_true, probs)), 4)
    else:
        lbl = int(y_true[0])
        preds = (probs >= 0.50).astype(int)
        m = {
            "sample_count": {"total": int(len(y_true)), "real": int(np.sum(y_true == 0)), "synthetic": int(np.sum(y_true == 1))},
            "fpr": round(float(np.mean(preds == 1)), 4) if lbl == 0 else None,
            "specificity": round(float(np.mean(preds == 0)), 4) if lbl == 0 else None,
            "recall": round(float(np.mean(preds == 1)), 4) if lbl == 1 else None,
            "accuracy": round(float(np.mean(preds == y_true)), 4),
            "mean_p": round(float(np.mean(probs)), 4),
            "ece": round(float(compute_ece(y_true, probs, 15)[0]), 4),
            "brier_score": round(float(compute_brier_score(y_true, probs)), 4),
        }
    m["uncertainty_corridor_pct"] = round(float(100.0 * np.mean((probs >= 0.40) & (probs <= 0.60))), 2)
    m.update(bootstrap_auc_and_fpr(y_true, probs))
    return m


def evaluate_operating_point_tradeoff(model, temp: float, res: int, device: torch.device) -> Dict[str, Any]:
    """Sweeps thresholds strictly on the dev benchmark (`v3_1_external_benchmark.parquet`)
    so the independent holdout operating point remains unpeeked at 0.50."""
    dev_df = pd.read_parquet(V31_OUT_DIR / "manifests" / "v3_1_external_benchmark.parquet")
    y_dev, p_dev = predict_probs(model, temp, ControlledInterventionDataset(dev_df, res, "native"), device)
    rows = {}
    for th in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
        m = calculate_metrics(y_dev, p_dev, operating_threshold=th)
        per_gen_rec = {}
        for g in sorted(dev_df[dev_df["label"] == 1]["generator_family"].unique()):
            gm = (dev_df["generator_family"] == g).to_numpy()
            per_gen_rec[g] = round(float(np.mean(p_dev[gm] >= th)), 4)
        fl_fpr = float(np.mean(p_dev[(dev_df["source_dataset"] == "flickr30k_test").to_numpy()] >= th))
        tg_fpr = float(np.mean(p_dev[((dev_df["source_dataset"] == "tiny_genimage_val") & (dev_df["label"] == 0)).to_numpy()] >= th))
        rows[f"th_{th:.2f}"] = {
            "threshold": th,
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "precision": m["precision"],
            "recall": m["recall"],
            "fpr": m["fpr"],
            "flickr_fpr": round(fl_fpr, 4),
            "tiny_real_fpr": round(tg_fpr, 4),
            "confusion_matrix": m["confusion_matrix"],
            "mean_9gen_recall": round(float(np.mean(list(per_gen_rec.values()))), 4),
            "per_generator_recall": per_gen_rec,
        }
    return rows


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    COMP_DIR.mkdir(parents=True, exist_ok=True)

    ind_df = pd.read_parquet(V31_OUT_DIR / "manifests" / "v3_1_independent_holdout.parquet")
    ind_df["max_dim"] = np.maximum(ind_df["width"], ind_df["height"])
    print(f"Loaded v3_1_independent_holdout: {len(ind_df):,} images across {ind_df['category'].nunique()} categories", flush=True)

    models_cfg = [
        ("signalscope_v2", PROJECT_ROOT / "checkpoints" / "additional_training" / "exp3_5ep" / "best_model.pt", 0.9986),
        ("v3_expB", V3_OUT_DIR / "checkpoints" / "expB_imagenet_pretrained_288" / "best_model.pt", 1.61709),
        ("exp31F_diverse_refined_288", V31_OUT_DIR / "checkpoints" / "exp31F_diverse_refined_288" / "best_model.pt", 0.974612),
    ]

    out: Dict[str, Any] = {
        "holdout_total": int(len(ind_df)),
        "holdout_real": int((ind_df["label"] == 0).sum()),
        "holdout_fake": int((ind_df["label"] == 1).sum()),
        "predefined_threshold": 0.50,
        "predefined_corridor": [0.40, 0.60],
        "models": {},
    }

    # Format-matched control slice: COCO real photos (800) vs Qwen-Image-2512 + Rapidata unseen AI (800) at JPEG Q=90
    real_coco = ind_df[ind_df["source_dataset"] == "coco_val2017"]
    fake_unseen = ind_df[ind_df["label"] == 1]
    matched_ctrl_df = pd.concat([
        real_coco.sample(min(800, len(real_coco)), random_state=42),
        fake_unseen.sample(min(800, len(fake_unseen)), random_state=42),
    ], ignore_index=True)

    for mname, ckpt_p, temp in models_cfg:
        m_obj, res = load_model_from_ckpt(ckpt_p, device)
        print(f"\n>>> Independent Holdout Eval [{mname}] (res={res}, T={temp})...", flush=True)
        y_all, p_all = predict_probs(m_obj, temp, ControlledInterventionDataset(ind_df, res, "native"), device)

        m_entry: Dict[str, Any] = {
            "input_resolution": res,
            "temperature": temp,
            "overall": compute_bundle(y_all, p_all),
            "photo_vs_unseen_ai": {},
            "by_category": {},
            "by_generator_family_vs_coco_real": {},
            "by_format": {},
            "by_resolution_bucket": {},
            "matched_jpeg90_photo_vs_ai": {},
            "matched_png_photo_vs_ai": {},
            "matched_res512_jpeg90_photo_vs_ai": {},
            "coco_heavy_jpeg60": {},
        }

        # Clean Photo vs Unseen AI slice (excluding non-photo art/infographics/UI to test pure photo vs AI)
        photo_ai_mask = ind_df["source_dataset"].isin(["coco_val2017", "rapidata_57models", "qwen_image_2512"]).to_numpy()
        m_entry["photo_vs_unseen_ai"] = compute_bundle(y_all[photo_ai_mask], p_all[photo_ai_mask])

        # Category breakdown (authentic_photo, paintings_and_art, infographics_and_diagrams, charts_and_diagrams, ui_screenshots, unseen_modern_ai)
        for cat, grp in ind_df.groupby("category"):
            cm = (ind_df["category"] == cat).to_numpy()
            m_entry["by_category"][str(cat)] = compute_bundle(y_all[cm], p_all[cm])

        # Generator families (each unseen generator with >=20 fake samples paired against COCO real photos)
        coco_mask = (ind_df["source_dataset"] == "coco_val2017").to_numpy()
        yc, pc = y_all[coco_mask], p_all[coco_mask]
        gen_aucs, gen_recs = [], []
        for gen, ggrp in ind_df[ind_df["label"] == 1].groupby("generator_family"):
            if len(ggrp) < 20:
                continue
            gm = (ind_df["generator_family"] == gen).to_numpy()
            yg, pg = y_all[gm], p_all[gm]
            pair_y = np.concatenate([yc, yg])
            pair_p = np.concatenate([pc, pg])
            auc = round(float(roc_auc_score(pair_y, pair_p)), 4)
            rec = round(float(np.mean(pg >= 0.50)), 4)
            m_entry["by_generator_family_vs_coco_real"][str(gen)] = {
                "count": int(len(ggrp)),
                "roc_auc_vs_coco": auc,
                "recall_at_050": rec,
                "mean_p": round(float(np.mean(pg)), 4),
            }
            gen_aucs.append(auc)
            gen_recs.append(rec)
        if gen_aucs:
            m_entry["unseen_generator_macro"] = {
                "num_generators_ge20": len(gen_aucs),
                "mean_roc_auc_vs_coco": round(float(np.mean(gen_aucs)), 4),
                "mean_recall_at_050": round(float(np.mean(gen_recs)), 4),
            }

        # Format breakdown
        for fmt in ("JPEG", "PNG", "WEBP"):
            fm = (ind_df["format"].str.upper() == fmt).to_numpy()
            if np.sum(fm) >= 20:
                m_entry["by_format"][fmt] = compute_bundle(y_all[fm], p_all[fm])

        # Resolution buckets
        for bname, lo, hi in [("<=512px", 0, 512), ("513-1024px", 513, 1024), (">1024px", 1025, 99999)]:
            rm = (ind_df["max_dim"] >= lo).to_numpy() & (ind_df["max_dim"] <= hi).to_numpy()
            if np.sum(rm) >= 20:
                m_entry["by_resolution_bucket"][bname] = compute_bundle(y_all[rm], p_all[rm])

        # Format-matched & resolution-matched controls + heavy JPEG compression on independent COCO real photos
        ym, pm = predict_probs(m_obj, temp, ControlledInterventionDataset(matched_ctrl_df, res, "JPEG", 90), device)
        m_entry["matched_jpeg90_photo_vs_ai"] = compute_bundle(ym, pm)

        yp_m, pp_m = predict_probs(m_obj, temp, ControlledInterventionDataset(matched_ctrl_df, res, "PNG", 90), device)
        m_entry["matched_png_photo_vs_ai"] = compute_bundle(yp_m, pp_m)

        yr_m, pr_m = predict_probs(m_obj, temp, ControlledInterventionDataset(matched_ctrl_df, res, "JPEG", 90, 512), device)
        m_entry["matched_res512_jpeg90_photo_vs_ai"] = compute_bundle(yr_m, pr_m)

        yc60, pc60 = predict_probs(m_obj, temp, ControlledInterventionDataset(real_coco, res, "JPEG", 60), device)
        m_entry["coco_heavy_jpeg60"] = compute_bundle(yc60, pc60)

        out["models"][mname] = m_entry
        print(
            f"  [{mname}] OverallAUC={m_entry['overall']['roc_auc']} | PhotoVsAI_AUC={m_entry['photo_vs_unseen_ai']['roc_auc']} "
            f"| CocoFPR={m_entry['by_category']['authentic_photo']['fpr']} | PaintFPR={m_entry['by_category']['paintings_and_art']['fpr']} "
            f"| InfoFPR={m_entry['by_category']['infographics_and_diagrams']['fpr']} | ChartFPR={m_entry['by_category']['charts_and_diagrams']['fpr']} "
            f"| ScreenFPR={m_entry['by_category']['ui_screenshots']['fpr']} | UnseenAI_Rec={m_entry['by_category']['unseen_modern_ai']['recall']}",
            flush=True,
        )

    # Operating-point sensitivity/specificity sweep on dev benchmark for exp31F (without touching holdout threshold)
    exp31f_obj, exp31f_res = load_model_from_ckpt(models_cfg[2][1], device)
    out["exp31F_dev_operating_point_sweep"] = evaluate_operating_point_tradeoff(exp31f_obj, 0.974612, exp31f_res, device)

    out["elapsed_seconds"] = round(time.time() - t0, 2)
    out_path = COMP_DIR / "v3_1_independent_evaluation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved independent holdout audit in {out['elapsed_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
