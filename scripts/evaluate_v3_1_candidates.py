"""Comprehensive Evaluation, Calibration, Robustness & Compatibility Suite for SignalScope v3.1.

Evaluates `baseline_v1`, `signalscope_v2`, `v3 ExpB`, and trained `v3.1` candidates across:
1. Calibrated fit on disjoint `calib` split (3 in-scope cohorts).
2. Historical internal holdout (`eval_locked`, N=22,663) disaggregated by:
   - In-scope 3-cohort full & balanced
   - Separate `composite_faces_600x600` manipulated-image cohort
   - Source cohort, `web_art_photos_hires` semantic subcategories, resolution buckets, and format
3. Genuinely independent External Benchmark (`v3_1_external_benchmark.parquet`, N=7,036):
   - Authentic real photographs (`flickr30k_test` 3,236 + `tiny_genimage_val/Real` 875)
   - Modern diffusion (`FLUX` 1,036, `DALL-E 3` 1,014) & 7 Tiny-GenImage generators
4. False-positive deep dive across authentic subcategories and external real photos.
5. Cohort-disaggregated & external 7-condition degradation robustness benchmark.
"""

import argparse
from io import BytesIO
import json
from pathlib import Path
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.calibration import TemperatureScaler, compute_brier_score, compute_ece
from model.evaluate import calculate_metrics
from model.robustness import (
    TRANSFORMATION_REGISTRY,
    compute_authenticity_stability_score,
    compute_mean_probability_drift,
    compute_prediction_flip_rate,
)
from model.v3_1_data import (
    IN_SCOPE_V31_COHORTS,
    V31_OUT_DIR,
    build_group_aware_splits,
    categorize_web_sample,
    get_v3_1_transforms,
)
from model.v3_data import (
    V3_OUT_DIR,
    build_balanced_eval_df,
    open_mmap_hf_dataset,
)
from scripts.evaluate_v3_candidates import (
    collect_logits,
    fit_temperature_on_calib,
    load_model_from_ckpt,
    run_robustness_suite,
)


class ExternalParquetDataset(Dataset):
    """Loads external benchmark images directly from their cached Parquet shards cleanly via PyArrow."""

    def __init__(self, df: pd.DataFrame, image_size: int, transform_fn=None) -> None:
        import pyarrow.parquet as pq

        self.df = df.reset_index(drop=True)
        self.tensor_tf = get_v3_1_transforms(image_size=image_size, is_training=False)
        self.transform_fn = transform_fn
        self._cols_by_path: Dict[str, Dict[str, Any]] = {}
        for p, grp in self.df.groupby("parquet_path"):
            needed_cols = sorted(grp["image_col"].unique().tolist())
            tbl = pq.read_table(p, columns=needed_cols)
            self._cols_by_path[p] = {c: tbl[c] for c in needed_cols}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        col_arr = self._cols_by_path[row["parquet_path"]][row["image_col"]]
        cell = col_arr[int(row["row_idx"])].as_py()
        raw_bytes = cell["bytes"] if isinstance(cell, dict) else bytes(cell)
        with Image.open(BytesIO(raw_bytes)) as img:
            if getattr(img, "format", None) == "JPEG":
                try:
                    img.draft("RGB", (512, 512))
                except Exception:
                    pass
            if img.mode in ("P", "LA") or ("transparency" in img.info):
                img = img.convert("RGBA")
            pil_img = img.convert("RGB")
            if max(pil_img.size) > 768:
                pil_img.thumbnail((512, 512), Image.Resampling.BILINEAR)
        if self.transform_fn is not None:
            pil_img = self.transform_fn(pil_img)
        return self.tensor_tf(pil_img), int(row["label"])


def collect_external_logits(
    model: nn.Module,
    ext_df: pd.DataFrame,
    image_size: int,
    device: torch.device,
    batch_size: int = 64,
    transform_fn=None,
) -> Tuple[np.ndarray, np.ndarray]:
    ds = ExternalParquetDataset(ext_df, image_size=image_size, transform_fn=transform_fn)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    ys, logits_list = [], []
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x).squeeze(-1)
            ys.extend(y.numpy().astype(int).tolist())
            logits_list.extend(logits.cpu().numpy().astype(float).tolist())
    return np.array(ys, dtype=int), np.array(logits_list, dtype=float)


def compute_slice_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    """Computes full forensic binary metrics plus ECE/Brier/PR-AUC/uncertainty corridor share."""
    m = calculate_metrics(y_true, probs, operating_threshold=0.50)
    m["pr_auc"] = round(float(average_precision_score(y_true, probs)), 4) if len(np.unique(y_true)) > 1 else None
    m["ece"] = round(float(compute_ece(y_true, probs, n_bins=15)[0]), 4)
    m["brier_score"] = round(float(compute_brier_score(y_true, probs)), 4)
    m["uncertainty_corridor_pct"] = round(float(100.0 * np.mean((probs >= 0.40) & (probs <= 0.60))), 2)
    return m


def evaluate_external_benchmark(
    ext_df: pd.DataFrame,
    probs: np.ndarray,
) -> Dict[str, Any]:
    """Evaluates real specificity, balanced Tiny-GenImage, and per-generator cross-gen performance."""
    df = ext_df.copy()
    df["p"] = probs
    df["pred"] = (probs >= 0.50).astype(int)
    df["in_corridor"] = (probs >= 0.40) & (probs <= 0.60)

    out: Dict[str, Any] = {}

    # 1. Authentic-Real Specificity Gates
    for src in ("flickr30k_test",):
        sub = df[df["source_dataset"] == src]
        out[src] = {
            "count": int(len(sub)),
            "fp_count": int((sub["pred"] == 1).sum()),
            "fpr": round(float((sub["pred"] == 1).mean()), 4),
            "specificity": round(float((sub["pred"] == 0).mean()), 4),
            "mean_p": round(float(sub["p"].mean()), 4),
            "in_uncertain_corridor": int(sub["in_corridor"].sum()),
            "fp_in_corridor": int(((sub["pred"] == 1) & sub["in_corridor"]).sum()),
        }

    # 2. Tiny-GenImage Balanced Validation (875 Real vs 875 AI across 7 generators)
    tg = df[df["source_dataset"] == "tiny_genimage_val"]
    out["tiny_genimage_balanced"] = compute_slice_metrics(tg["label"].to_numpy(int), tg["p"].to_numpy(float))

    tg_real = tg[tg["label"] == 0]
    out["tiny_genimage_real"] = {
        "count": int(len(tg_real)),
        "fp_count": int((tg_real["pred"] == 1).sum()),
        "fpr": round(float((tg_real["pred"] == 1).mean()), 4),
        "specificity": round(float((tg_real["pred"] == 0).mean()), 4),
        "mean_p": round(float(tg_real["p"].mean()), 4),
    }

    # 3. Full External Combined (all 7,036 external images)
    out["external_overall_7036"] = compute_slice_metrics(df["label"].to_numpy(int), df["p"].to_numpy(float))

    # 4. Per-Generator Metrics (paired against all 4,111 external real images for ROC-AUC)
    all_real = df[df["label"] == 0]
    per_gen: Dict[str, Any] = {}
    fake_gens = sorted(df[df["label"] == 1]["generator_family"].unique().tolist())
    gen_aucs, gen_recalls = [], []
    for gen in fake_gens:
        gsub = df[(df["label"] == 1) & (df["generator_family"] == gen)]
        pair_y = np.concatenate([all_real["label"].to_numpy(int), gsub["label"].to_numpy(int)])
        pair_p = np.concatenate([all_real["p"].to_numpy(float), gsub["p"].to_numpy(float)])
        auc = round(float(roc_auc_score(pair_y, pair_p)), 4)
        rec = round(float((gsub["pred"] == 1).mean()), 4)
        per_gen[gen] = {
            "fake_count": int(len(gsub)),
            "source_dataset": str(gsub["source_dataset"].iloc[0]),
            "recall_at_050": rec,
            "roc_auc_vs_ext_real": auc,
            "mean_p": round(float(gsub["p"].mean()), 4),
            "fn_in_corridor": int(((gsub["pred"] == 0) & gsub["in_corridor"]).sum()),
        }
        gen_aucs.append(auc)
        gen_recalls.append(rec)

    out["per_generator"] = per_gen
    out["macro_generator_summary"] = {
        "num_generators": len(fake_gens),
        "mean_roc_auc_vs_ext_real": round(float(np.mean(gen_aucs)), 4),
        "mean_recall_at_050": round(float(np.mean(gen_recalls)), 4),
        "overall_ext_real_fpr": round(float((all_real["pred"] == 1).mean()), 4),
        "overall_ext_real_specificity": round(float((all_real["pred"] == 0).mean()), 4),
        "overall_ext_real_count": int(len(all_real)),
    }
    return out


def evaluate_external_robustness(
    model: nn.Module,
    image_size: int,
    temperature: float,
    ext_rob_df: pd.DataFrame,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluates 7-condition degradation robustness on external high-res real photos + AI generators."""
    probs_map: Dict[str, np.ndarray] = {}
    y_ref = None
    for cname, (fn, _) in TRANSFORMATION_REGISTRY.items():
        y_arr, logits = collect_external_logits(model, ext_rob_df, image_size, device, batch_size=64, transform_fn=fn)
        probs_map[cname] = 1.0 / (1.0 + np.exp(-logits / temperature))
        y_ref = y_arr

    orig_p = probs_map["original"]
    conds = {}
    aucs, flips, drifts = [], [], []
    for cname, ps in probs_map.items():
        m = calculate_metrics(y_ref, ps, 0.50)
        fl = compute_prediction_flip_rate(orig_p, ps, 0.50)
        dr = compute_mean_probability_drift(orig_p, ps)
        conds[cname] = {
            "roc_auc": m["roc_auc"],
            "accuracy": m["accuracy"],
            "fpr": m["fpr"],
            "flip_rate": round(fl, 4),
            "mean_drift": round(dr, 4),
        }
        if cname != "original":
            aucs.append(m["roc_auc"])
            flips.append(fl)
            drifts.append(dr)

    cond_keys = [k for k in probs_map.keys() if k != "original"]
    stabs = [
        compute_authenticity_stability_score(
            float(orig_p[i]), [float(probs_map[k][i]) for k in cond_keys], threshold=0.50
        )
        for i in range(len(orig_p))
    ]
    return {
        "sample_count": int(len(ext_rob_df)),
        "conditions": conds,
        "summary": {
            "mean_degraded_auc": round(float(np.mean(aucs)), 4),
            "mean_flip_rate": round(float(np.mean(flips)), 4),
            "mean_prob_drift": round(float(np.mean(drifts)), 4),
            "mean_authenticity_stability_score": round(float(np.mean(stabs)), 4),
        },
    }


def evaluate_all_candidates(
    target_models: Optional[List[str]] = None,
    run_robustness_for: Optional[List[str]] = None,
    merge_existing: bool = False,
    robustness_only: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits_df = build_group_aware_splits(overwrite=False)
    eval_df = splits_df[splits_df["split"] == "eval_locked"].reset_index(drop=True)
    eval_df["web_cat"] = np.where(
        eval_df["source_cohort"] == "web_art_photos_hires",
        [categorize_web_sample(p, f) for p, f in zip(eval_df["orig_path"], eval_df["format"])],
        eval_df["source_cohort"],
    )

    in_scope_mask = eval_df["source_cohort"].isin(IN_SCOPE_V31_COHORTS).to_numpy()
    in_scope_bal_df = build_balanced_eval_df(
        eval_df[in_scope_mask], split_name="eval_locked", max_per_cohort_class=1000, seed=42
    )
    in_scope_bal_mask = eval_df["global_idx"].isin(set(in_scope_bal_df["global_idx"])).to_numpy()

    # Calibration split (strictly 3 in-scope cohorts)
    calib_df = splits_df[(splits_df["split"] == "calib") & (splits_df["source_cohort"].isin(IN_SCOPE_V31_COHORTS))].copy()
    calib_bal_df = build_balanced_eval_df(calib_df, split_name="calib", max_per_cohort_class=600, seed=42)

    ext_manifest_path = V31_OUT_DIR / "manifests" / "v3_1_external_benchmark.parquet"
    ext_df = pd.read_parquet(ext_manifest_path)

    # Registry of models to evaluate: (key, path, fixed_temp_or_None)
    registry: List[Tuple[str, Path, Optional[float]]] = [
        ("baseline_v1", PROJECT_ROOT / "checkpoints" / "baseline_convnext" / "best_model.pt", 0.9995),
        ("signalscope_v2", PROJECT_ROOT / "checkpoints" / "additional_training" / "exp3_5ep" / "best_model.pt", 0.9986),
        ("v3_expB", V3_OUT_DIR / "checkpoints" / "expB_imagenet_pretrained_288" / "best_model.pt", 1.61709),
    ]
    v31_ckpt_root = V31_OUT_DIR / "checkpoints"
    if v31_ckpt_root.exists():
        for d in sorted(v31_ckpt_root.iterdir()):
            bp = d / "best_model.pt"
            if d.is_dir() and bp.exists():
                registry.append((d.name, bp, None))

    if target_models is not None:
        registry = [r for r in registry if r[0] in set(target_models)]

    results: Dict[str, Any] = {
        "eval_locked_total": int(len(eval_df)),
        "in_scope_full": int(np.sum(in_scope_mask)),
        "in_scope_balanced": int(np.sum(in_scope_bal_mask)),
        "external_total": int(len(ext_df)),
        "models": {},
    }

    comp_dir = V31_OUT_DIR / "comparisons"
    comp_dir.mkdir(parents=True, exist_ok=True)
    out_path = comp_dir / "v3_1_full_evaluation.json"

    if robustness_only and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as ef:
            results = json.load(ef)
        registry = []

    for name, ckpt_path, fixed_t in registry:
        print(f"\n>>> Evaluating [{name}] ({ckpt_path})...", flush=True)
        model, res = load_model_from_ckpt(ckpt_path, device)
        bs = 128 if res <= 288 else 64

        # 1. Calibration Temperature on disjoint `calib`
        cy, clogits = collect_logits(model, calib_bal_df, res, device, batch_size=bs)
        if fixed_t is None:
            fitted = fit_temperature_on_calib(clogits, cy, device)
            used_t = float(fitted["temperature"])
        else:
            used_t = float(fixed_t)
        cal_raw_probs = 1.0 / (1.0 + np.exp(-clogits))
        cal_scaled_probs = 1.0 / (1.0 + np.exp(-clogits / used_t))
        cal_stats = {
            "temperature": round(used_t, 6),
            "calib_raw_ece": round(float(compute_ece(cy, cal_raw_probs, 15)[0]), 4),
            "calib_scaled_ece": round(float(compute_ece(cy, cal_scaled_probs, 15)[0]), 4),
            "calib_raw_brier": round(float(compute_brier_score(cy, cal_raw_probs)), 4),
            "calib_scaled_brier": round(float(compute_brier_score(cy, cal_scaled_probs)), 4),
        }

        # 2. Internal eval_locked
        ey, elogits = collect_logits(model, eval_df, res, device, batch_size=bs)
        eprobs_raw = 1.0 / (1.0 + np.exp(-elogits))
        eprobs = 1.0 / (1.0 + np.exp(-elogits / used_t))

        in_full = compute_slice_metrics(ey[in_scope_mask], eprobs[in_scope_mask])
        in_bal = compute_slice_metrics(ey[in_scope_bal_mask], eprobs[in_scope_bal_mask])
        in_bal_raw = compute_slice_metrics(ey[in_scope_bal_mask], eprobs_raw[in_scope_bal_mask])

        # Per cohort
        per_cohort = {}
        for c in sorted(eval_df["source_cohort"].unique()):
            cm = (eval_df["source_cohort"] == c).to_numpy()
            per_cohort[c] = compute_slice_metrics(ey[cm], eprobs[cm])

        # Equal-weight 3-cohort macro
        in_cohs = [per_cohort[c] for c in IN_SCOPE_V31_COHORTS]
        cohort_macro_3 = {
            "macro_roc_auc": round(float(np.mean([x["roc_auc"] for x in in_cohs])), 4),
            "macro_f1": round(float(np.mean([x["macro_f1"] for x in in_cohs])), 4),
            "mean_fpr": round(float(np.mean([x["fpr"] for x in in_cohs])), 4),
            "mean_specificity": round(float(np.mean([x["specificity"] for x in in_cohs])), 4),
        }

        # Web subcategories
        web_subcats = {}
        for wc in sorted(eval_df[eval_df["source_cohort"] == "web_art_photos_hires"]["web_cat"].unique()):
            wm = (eval_df["web_cat"] == wc).to_numpy()
            web_subcats[wc] = compute_slice_metrics(ey[wm], eprobs[wm])

        # Resolution breakdown on in-scope eval_locked
        res_buckets = {}
        max_dims = np.maximum(eval_df["width"].to_numpy(), eval_df["height"].to_numpy())
        for bname, lo, hi in [
            ("<=32px", 0, 32),
            ("33-256px", 33, 256),
            ("257-600px", 257, 600),
            (">600px", 601, 99999),
        ]:
            rm = in_scope_mask & (max_dims >= lo) & (max_dims <= hi)
            if np.sum(rm) > 10 and len(np.unique(ey[rm])) > 1:
                res_buckets[bname] = compute_slice_metrics(ey[rm], eprobs[rm])

        # Format breakdown (JPEG vs PNG) in `web_art_photos_hires`
        fmt_buckets = {}
        for fmt in ("JPEG", "PNG"):
            fm = (eval_df["source_cohort"] == "web_art_photos_hires").to_numpy() & (eval_df["format"].str.upper() == fmt).to_numpy()
            if np.sum(fm) > 5 and len(np.unique(ey[fm])) > 1:
                fmt_buckets[f"web_{fmt}"] = compute_slice_metrics(ey[fm], eprobs[fm])

        # 3. External Benchmark Evaluation
        _, ext_logits = collect_external_logits(model, ext_df, res, device, batch_size=64)
        ext_probs = 1.0 / (1.0 + np.exp(-ext_logits / used_t))
        ext_metrics = evaluate_external_benchmark(ext_df, ext_probs)

        print(
            f"  [{name}] T={used_t:.4f} | InScopeBal AUC={in_bal['roc_auc']:.4f} FPR={in_bal['fpr']:.4f} ECE={in_bal['ece']:.4f} | "
            f"WebFPR={per_cohort['web_art_photos_hires']['fpr']:.4f} CifakeFPR={per_cohort['cifake_32x32']['fpr']:.4f} | "
            f"ExtRealFPR={ext_metrics['macro_generator_summary']['overall_ext_real_fpr']:.4f} "
            f"ExtGenAUC={ext_metrics['macro_generator_summary']['mean_roc_auc_vs_ext_real']:.4f} "
            f"ExtGenRec={ext_metrics['macro_generator_summary']['mean_recall_at_050']:.4f}",
            flush=True,
        )

        results["models"][name] = {
            "checkpoint_path": str(ckpt_path),
            "input_resolution": res,
            "calibration": cal_stats,
            "internal_eval_locked": {
                "in_scope_full": in_full,
                "in_scope_balanced": in_bal,
                "in_scope_balanced_uncalibrated": in_bal_raw,
                "cohort_macro_3": cohort_macro_3,
                "per_cohort": per_cohort,
                "web_subcategories": web_subcats,
                "resolution_buckets": res_buckets,
                "web_formats": fmt_buckets,
            },
            "external_benchmark": ext_metrics,
        }

    if merge_existing and out_path.exists() and not robustness_only:
        with open(out_path, "r", encoding="utf-8") as ef:
            prev = json.load(ef)
        merged_models = prev.get("models", {})
        merged_models.update(results["models"])
        results["models"] = merged_models
        if "robustness" in prev:
            prev_rob = prev["robustness"]
            prev_rob.update(results.get("robustness", {}))
            results["robustness"] = prev_rob

    # Optional 7-condition robustness check on specified models (internal 450 in-scope + external 400 subset)
    if run_robustness_for:
        rob_in_df = build_balanced_eval_df(
            eval_df[in_scope_mask], split_name="eval_locked", max_per_cohort_class=75, seed=42
        ).reset_index(drop=True)
        # External robustness subset: 200 flickr real + 200 modern AI (100 FLUX + 100 DALLE-3)
        ext_rob_parts = [
            ext_df[ext_df["source_dataset"] == "flickr30k_test"].sample(n=200, random_state=42),
            ext_df[(ext_df["generator_family"] == "flux")].sample(n=100, random_state=42),
            ext_df[(ext_df["generator_family"] == "dalle-3")].sample(n=100, random_state=42),
        ]
        ext_rob_df = pd.concat(ext_rob_parts, ignore_index=True)

        results.setdefault("robustness", {})
        for mname in run_robustness_for:
            if mname not in results["models"]:
                continue
            ckpt_p = Path(results["models"][mname]["checkpoint_path"])
            temp = float(results["models"][mname]["calibration"]["temperature"])
            m_obj, res = load_model_from_ckpt(ckpt_p, device)
            print(f"\n>>> Running Robustness Suites for [{mname}] (T={temp:.4f}, res={res})...", flush=True)
            rob_in = run_robustness_suite(m_obj, res, temp, rob_in_df, device)
            rob_ext = evaluate_external_robustness(m_obj, res, temp, ext_rob_df, device)
            results["robustness"][mname] = {
                "internal_3cohort_450": rob_in,
                "external_hires_400": rob_ext,
            }

    results["elapsed_seconds"] = round(time.time() - t0, 2)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full evaluation report in {results['elapsed_seconds']}s -> {out_path}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--robustness-models", nargs="*", default=None)
    parser.add_argument("--merge-existing", action="store_true")
    parser.add_argument("--robustness-only", action="store_true")
    args = parser.parse_args()
    evaluate_all_candidates(
        target_models=args.models,
        run_robustness_for=args.robustness_models,
        merge_existing=args.merge_existing,
        robustness_only=args.robustness_only,
    )


if __name__ == "__main__":
    main()
