"""SignalScope v3 Controlled Training & Resolution Experiment Runner.

Supports:
- `--mode resolution`: Controlled comparison across 224x224, 288x288, and 320x320.
- `--mode expA`: V2 fine-tuning (warm-start from signalscope-v2) on balanced multi-domain pool.
- `--mode expB`: Pretrained ImageNet backbone (convnext_tiny) on identical pool.
- `--mode expC`: Source-disjoint training (cifake_32x32 + faces_256x256 only; holds out web_art_photos_hires & composite_faces_600x600).

Strict data safety:
- Uses only group-disjoint splits from `outputs/experiments/signalscope_v3/manifests/v3_splits.parquet`.
- Never accesses `C:\\Programming\\SignalScope-data\\test` or `eval_locked` during training/selection.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.architectures.convnext import build_convnext_tiny
from model.calibration import compute_brier_score, compute_ece
from model.evaluate import calculate_metrics, find_optimal_threshold_youden
from model.v3_data import (
    V3_OUT_DIR,
    V3ArrowDataset,
    build_balanced_eval_df,
    build_group_aware_splits,
    get_v3_transforms,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def query_gpu_stats() -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"],
            encoding="utf-8",
            timeout=3,
        ).strip()
        parts = [float(x.strip()) for x in out.split(",")]
        return {
            "gpu_util_pct": parts[0],
            "vram_used_mb": parts[1],
            "vram_total_mb": parts[2],
            "gpu_temp_c": parts[3],
        }
    except Exception:
        return {}


def build_epoch_train_df(
    train_df: pd.DataFrame,
    epoch: int,
    seed: int = 42,
    cifake_per_class: int = 2000,
    faces256_per_class: int = 5000,
    composite_repeat: int = 2,
    web_repeat: int = 3,
    include_cohorts: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Builds a strictly 50/50 cohort-balanced training DataFrame for a given epoch.
    Uses rotating offsets over large pools (`cifake_32x32`, `faces_256x256`) so multiple
    epochs cover broad sample diversity without letting 32x32 overwhelm high-res cohorts.
    """
    sub_root = train_df if include_cohorts is None else train_df[train_df["source_cohort"].isin(include_cohorts)]
    parts: List[pd.DataFrame] = []
    rng = np.random.RandomState(seed + epoch * 997)

    for cohort, grp in sub_root.groupby("source_cohort"):
        for lbl in [0, 1]:
            c_sub = grp[grp["label"] == lbl].sort_values("global_idx").reset_index(drop=True)
            if cohort == "cifake_32x32" and len(c_sub) > cifake_per_class:
                # Deterministic shuffled cyclic window per epoch
                perm = np.random.RandomState(seed + 11).permutation(len(c_sub))
                start = ((epoch - 1) * cifake_per_class) % len(c_sub)
                idxs = [perm[(start + k) % len(c_sub)] for k in range(cifake_per_class)]
                parts.append(c_sub.iloc[idxs])
            elif cohort == "faces_256x256" and len(c_sub) > faces256_per_class:
                perm = np.random.RandomState(seed + 29).permutation(len(c_sub))
                start = ((epoch - 1) * faces256_per_class) % len(c_sub)
                idxs = [perm[(start + k) % len(c_sub)] for k in range(faces256_per_class)]
                parts.append(c_sub.iloc[idxs])
            elif cohort == "composite_faces_600x600":
                for _ in range(composite_repeat):
                    parts.append(c_sub)
            elif cohort == "web_art_photos_hires":
                for _ in range(web_repeat):
                    parts.append(c_sub)
            else:
                parts.append(c_sub)

    out = pd.concat(parts, ignore_index=True)
    return out.sample(frac=1.0, random_state=int(rng.randint(0, 100000))).reset_index(drop=True)


def evaluate_v3_split(
    model: nn.Module,
    eval_df: pd.DataFrame,
    image_size: int,
    device: torch.device,
    batch_size: int = 64,
    temperature: float = 1.0,
) -> Dict[str, Any]:
    """Evaluates model cleanly across all samples and computes per-cohort + balanced macro metrics."""
    ds = V3ArrowDataset(eval_df, transform=get_v3_transforms(image_size=image_size, is_training=False))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    criterion = nn.BCEWithLogitsLoss()
    model.eval()
    all_targets, all_probs, all_logits, all_cohorts = [], [], [], []
    total_loss = 0.0
    total_n = 0

    with torch.no_grad():
        for x, y, cohorts in loader:
            x = x.to(device, non_blocking=True)
            y_dev = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                raw_logits = model(x)
                loss = criterion(raw_logits, y_dev)
                probs = torch.sigmoid(raw_logits / temperature)

            bs = x.size(0)
            total_loss += float(loss.item()) * bs
            total_n += bs
            all_targets.extend(y.squeeze(-1).numpy().astype(int).tolist())
            all_probs.extend(probs.squeeze(-1).cpu().numpy().astype(float).tolist())
            all_logits.extend(raw_logits.squeeze(-1).cpu().numpy().astype(float).tolist())
            all_cohorts.extend(list(cohorts))

    y_true = np.array(all_targets, dtype=int)
    y_probs = np.array(all_probs, dtype=float)
    cohorts_arr = np.array(all_cohorts)

    overall = calculate_metrics(y_true, y_probs, operating_threshold=0.50)
    overall["pr_auc"] = round(float(average_precision_score(y_true, y_probs)), 4)
    overall["loss"] = round(float(total_loss / max(1, total_n)), 4)
    overall["brier_score"] = round(float(compute_brier_score(y_true, y_probs)), 4)
    ece, mce, _ = compute_ece(y_true, y_probs, n_bins=15)
    overall["ece"] = round(float(ece), 4)
    overall["mce"] = round(float(mce), 4)

    opt_th, youden_j = find_optimal_threshold_youden(y_true, y_probs)
    opt_m = calculate_metrics(y_true, y_probs, operating_threshold=opt_th)
    overall["optimal_threshold"] = {
        "threshold": round(float(opt_th), 4),
        "youden_j": round(float(youden_j), 4),
        "accuracy": opt_m["accuracy"],
        "macro_f1": opt_m["macro_f1"],
        "fpr": opt_m["fpr"],
        "specificity": opt_m["specificity"],
    }

    per_cohort = {}
    for cohort_name in sorted(np.unique(cohorts_arr)):
        mask = cohorts_arr == cohort_name
        cy = y_true[mask]
        cp = y_probs[mask]
        cm = calculate_metrics(cy, cp, operating_threshold=0.50)
        cm["pr_auc"] = round(float(average_precision_score(cy, cp)), 4)
        cm["brier_score"] = round(float(compute_brier_score(cy, cp)), 4)
        c_ece, _, _ = compute_ece(cy, cp, n_bins=15)
        cm["ece"] = round(float(c_ece), 4)
        per_cohort[cohort_name] = cm

    # Cohort-balanced macro summary (equal weight across evaluated cohorts)
    cohort_aucs = [v["roc_auc"] for v in per_cohort.values()]
    cohort_f1s = [v["macro_f1"] for v in per_cohort.values()]
    cohort_fprs = [v["fpr"] for v in per_cohort.values()]
    cohort_specs = [v["specificity"] for v in per_cohort.values()]

    return {
        "overall": overall,
        "cohort_balanced_macro": {
            "num_cohorts": len(per_cohort),
            "macro_roc_auc": round(float(np.mean(cohort_aucs)), 4),
            "macro_f1": round(float(np.mean(cohort_f1s)), 4),
            "mean_fpr": round(float(np.mean(cohort_fprs)), 4),
            "mean_specificity": round(float(np.mean(cohort_specs)), 4),
        },
        "per_cohort": per_cohort,
    }


def train_experiment(
    exp_name: str,
    init_mode: str,  # "v2" | "imagenet"
    image_size: int,
    micro_batch_size: int,
    grad_accum_steps: int,
    max_epochs: int,
    patience: int,
    learning_rate: float,
    splits_df: pd.DataFrame,
    val_df: pd.DataFrame,
    include_cohorts: Optional[List[str]] = None,
    cifake_per_class: int = 2000,
    faces256_per_class: int = 5000,
    composite_repeat: int = 2,
    web_repeat: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda"

    ckpt_dir = V3_OUT_DIR / "checkpoints" / exp_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = V3_OUT_DIR / "logs" / f"{exp_name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    metric_path = V3_OUT_DIR / "metrics" / f"{exp_name}_results.json"
    metric_path.parent.mkdir(parents=True, exist_ok=True)

    if init_mode == "v2":
        model = build_convnext_tiny(pretrained=False).to(device)
        v2_ckpt = PROJECT_ROOT / "checkpoints" / "additional_training" / "exp3_5ep" / "best_model.pt"
        b_ckpt = torch.load(v2_ckpt, map_location=device, weights_only=False)
        b_state = b_ckpt.get("state_dict", b_ckpt)
        model.load_state_dict({k.replace("module.", ""): v for k, v in b_state.items()})
        init_desc = f"Warm-start from signalscope-v2 ({v2_ckpt.name})"
    elif init_mode == "imagenet":
        model = build_convnext_tiny(pretrained=True).to(device)
        init_desc = "Pretrained ImageNet ConvNeXt-Tiny (convnext_tiny.in12k_ft_in1k)"
    else:
        raise ValueError(f"Unsupported init_mode: {init_mode}")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")

    train_pool = splits_df[splits_df["split"] == "train"].copy()
    history: List[Dict[str, Any]] = []
    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    t_run_start = time.time()

    best_ckpt_path = ckpt_dir / "best_model.pt"
    latest_ckpt_path = ckpt_dir / "latest_model.pt"

    print(
        f"\n======================================================================\n"
        f" START EXPERIMENT: {exp_name} | {init_desc}\n"
        f" Res={image_size}x{image_size} | micro_bs={micro_batch_size} x accum={grad_accum_steps} (eff={micro_batch_size*grad_accum_steps})\n"
        f" LR={learning_rate} | max_epochs={max_epochs} | patience={patience} | cohorts={include_cohorts or 'ALL'}\n"
        f"======================================================================",
        flush=True,
    )

    for epoch in range(1, max_epochs + 1):
        ep_t0 = time.time()
        torch.cuda.reset_peak_memory_stats(device)

        ep_train_df = build_epoch_train_df(
            train_pool,
            epoch=epoch,
            seed=seed,
            cifake_per_class=cifake_per_class,
            faces256_per_class=faces256_per_class,
            composite_repeat=composite_repeat,
            web_repeat=web_repeat,
            include_cohorts=include_cohorts,
        )
        ep_ds = V3ArrowDataset(ep_train_df, transform=get_v3_transforms(image_size=image_size, is_training=True))
        ep_loader = DataLoader(ep_ds, batch_size=micro_batch_size, shuffle=True, num_workers=0, pin_memory=True)

        model.train()
        running_loss = 0.0
        n_samples = 0
        optimizer.zero_grad(set_to_none=True)

        for step, (x, y, _) in enumerate(ep_loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.amp.autocast("cuda"):
                logits = model(x)
                loss = criterion(logits, y) / grad_accum_steps

            scaler.scale(loss).backward()

            if ((step + 1) % grad_accum_steps == 0) or (step + 1 == len(ep_loader)):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            bs = x.size(0)
            running_loss += float(loss.item()) * grad_accum_steps * bs
            n_samples += bs

        scheduler.step()
        train_loss = running_loss / max(1, n_samples)
        peak_vram_mb = torch.cuda.max_memory_reserved(device) / (1024**2)
        gpu_stats = query_gpu_stats()

        # Validation evaluation
        val_res = evaluate_v3_split(
            model=model,
            eval_df=val_df,
            image_size=image_size,
            device=device,
            batch_size=max(32, micro_batch_size * 2),
        )
        ep_dur = time.time() - ep_t0

        # Checkpoint selection score:
        # In source-disjoint mode (expC), select only on trained cohorts (`cifake_32x32` + `faces_256x256`)
        # so unseen cohorts remain genuinely held-out from early stopping!
        if include_cohorts is not None:
            sel_aucs = [val_res["per_cohort"][c]["roc_auc"] for c in include_cohorts if c in val_res["per_cohort"]]
            selection_score = float(np.mean(sel_aucs))
        else:
            selection_score = float(val_res["cohort_balanced_macro"]["macro_roc_auc"])

        ep_record = {
            "epoch": epoch,
            "lr": round(optimizer.param_groups[0]["lr"], 8),
            "train_samples": n_samples,
            "train_loss": round(train_loss, 4),
            "val_loss": val_res["overall"]["loss"],
            "selection_score_macro_auc": round(selection_score, 4),
            "val_overall": val_res["overall"],
            "val_cohort_balanced": val_res["cohort_balanced_macro"],
            "val_per_cohort": val_res["per_cohort"],
            "epoch_duration_sec": round(ep_dur, 2),
            "peak_vram_reserved_mb": round(peak_vram_mb, 1),
            "gpu_stats": gpu_stats,
        }
        history.append(ep_record)

        cohort_str = " | ".join(
            f"{c[:8]}:{v['roc_auc']:.4f}(fpr={v['fpr']:.3f})"
            for c, v in val_res["per_cohort"].items()
        )
        line = (
            f"[{exp_name}] Ep {epoch}/{max_epochs} ({ep_dur:.1f}s, {peak_vram_mb:.0f}MB) | "
            f"TrLoss={train_loss:.4f} ValLoss={val_res['overall']['loss']:.4f} | "
            f"SelAUC={selection_score:.4f} | {cohort_str}"
        )
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(line + "\n")

        # Save latest checkpoint
        ckpt_payload = {
            "epoch": epoch,
            "experiment_name": exp_name,
            "model_version": "signalscope-v3-candidate",
            "model_name": "convnext_tiny.in12k_ft_in1k",
            "input_resolution": image_size,
            "selection_score": round(selection_score, 4),
            "state_dict": model.state_dict(),
        }
        torch.save(ckpt_payload, latest_ckpt_path)

        if selection_score > best_score:
            best_score = selection_score
            best_epoch = epoch
            no_improve = 0
            torch.save(ckpt_payload, best_ckpt_path)
            print(f"  -> New BEST checkpoint saved (Epoch {epoch}, SelAUC={best_score:.4f})", flush=True)
        else:
            no_improve += 1
            print(f"  -> No improvement ({no_improve}/{patience})", flush=True)
            if no_improve >= patience:
                print(f"  -> Early stopping triggered at epoch {epoch}", flush=True)
                break

    total_time = time.time() - t_run_start
    best_sha = compute_file_sha256(best_ckpt_path)
    best_size = best_ckpt_path.stat().st_size

    summary = {
        "experiment_name": exp_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "init_mode": init_mode,
        "init_description": init_desc,
        "image_size": image_size,
        "micro_batch_size": micro_batch_size,
        "grad_accum_steps": grad_accum_steps,
        "effective_batch_size": micro_batch_size * grad_accum_steps,
        "learning_rate": learning_rate,
        "max_epochs": max_epochs,
        "best_epoch": best_epoch,
        "best_selection_macro_auc": round(best_score, 4),
        "total_duration_sec": round(total_time, 2),
        "best_checkpoint_path": str(best_ckpt_path),
        "best_checkpoint_sha256": best_sha,
        "best_checkpoint_bytes": best_size,
        "include_cohorts": include_cohorts or ["all"],
        "history": history,
    }
    with open(metric_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["resolution", "expA", "expB", "expC"], required=True)
    parser.add_argument("--resolution", type=int, default=288)
    args = parser.parse_args()

    splits_df = build_group_aware_splits(overwrite=False)
    val_df = build_balanced_eval_df(splits_df, split_name="val", max_per_cohort_class=1000, seed=42)
    print(f"Loaded validation balanced slice: {len(val_df):,} samples across {val_df['source_cohort'].nunique()} cohorts", flush=True)

    if args.mode == "resolution":
        res_configs = [
            (224, 32, 2),
            (288, 32, 2),
            (320, 16, 4),
        ]
        res_summary = {}
        for res, mbs, accum in res_configs:
            out = train_experiment(
                exp_name=f"res_study_{res}",
                init_mode="v2",
                image_size=res,
                micro_batch_size=mbs,
                grad_accum_steps=accum,
                max_epochs=2,
                patience=2,
                learning_rate=3e-5,
                splits_df=splits_df,
                val_df=val_df,
                cifake_per_class=1500,
                faces256_per_class=3000,
                composite_repeat=2,
                web_repeat=2,
                seed=42,
            )
            res_summary[f"{res}x{res}"] = out

        out_path = V3_OUT_DIR / "comparisons" / "resolution_comparison.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(res_summary, f, indent=2)
        print(f"\nSaved resolution comparison to {out_path}", flush=True)

    elif args.mode == "expA":
        mbs, accum = (32, 2) if args.resolution <= 288 else (16, 4)
        train_experiment(
            exp_name=f"expA_v2_finetune_{args.resolution}",
            init_mode="v2",
            image_size=args.resolution,
            micro_batch_size=mbs,
            grad_accum_steps=accum,
            max_epochs=5,
            patience=2,
            learning_rate=3e-5,
            splits_df=splits_df,
            val_df=val_df,
            cifake_per_class=2000,
            faces256_per_class=5000,
            composite_repeat=2,
            web_repeat=3,
            seed=42,
        )

    elif args.mode == "expB":
        mbs, accum = (32, 2) if args.resolution <= 288 else (16, 4)
        train_experiment(
            exp_name=f"expB_imagenet_pretrained_{args.resolution}",
            init_mode="imagenet",
            image_size=args.resolution,
            micro_batch_size=mbs,
            grad_accum_steps=accum,
            max_epochs=5,
            patience=2,
            learning_rate=3e-5,
            splits_df=splits_df,
            val_df=val_df,
            cifake_per_class=2000,
            faces256_per_class=5000,
            composite_repeat=2,
            web_repeat=3,
            seed=42,
        )

    elif args.mode == "expC":
        mbs, accum = (32, 2) if args.resolution <= 288 else (16, 4)
        train_experiment(
            exp_name=f"expC_source_disjoint_{args.resolution}",
            init_mode="imagenet",
            image_size=args.resolution,
            micro_batch_size=mbs,
            grad_accum_steps=accum,
            max_epochs=3,
            patience=2,
            learning_rate=3e-5,
            splits_df=splits_df,
            val_df=val_df,
            include_cohorts=["cifake_32x32", "faces_256x256"],
            cifake_per_class=2500,
            faces256_per_class=6000,
            composite_repeat=0,
            web_repeat=0,
            seed=42,
        )


if __name__ == "__main__":
    main()
