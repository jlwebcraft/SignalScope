"""Controlled Training Experiment Runner for SignalScope v3.1.

Experiments:
- `exp31A`: Warm-start fine-tuning of `v3 ExpB` on clean 3-cohort + web-subcategory-balanced pool.
- `exp31B`: Clean ImageNet-pretrained `288x288` with clean 3-cohort + web-subcategory balance.
- `exp31C`: ImageNet-pretrained `288x288` with `photo_resilient` degradations (resize + screenshot + JPEG).
- `exp31D`: ImageNet-pretrained `288x288` with label-smoothed (`0.04`) & authentic-FP-aware weighted BCE.

Strict separation:
- Excludes `composite_faces_600x600` Photoshop splices from binary AI-generated training.
- Uses ONLY `train` and in-scope `val` partitions (never touches `calib`, `eval_locked`, or external sets).
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.architectures.convnext import build_convnext_tiny
from model.train_v3_experiments import (
    compute_file_sha256,
    evaluate_v3_split,
    query_gpu_stats,
    set_seed,
)
from model.v3_1_data import (
    V31_OUT_DIR,
    MixedV31TrainDataset,
    V31WeightedArrowDataset,
    build_group_aware_splits,
    build_v3_1_epoch_train_df,
    build_v3_1_mixed_epoch_train_df,
    build_v3_1_val_df,
    get_v3_1_transforms,
)
from model.v3_data import V3_OUT_DIR


def compute_sample_weights(df: pd.DataFrame, weight_mode: str) -> np.ndarray:
    """Computes per-sample loss weights for authentic false-positive suppression."""
    w = np.ones(len(df), dtype=np.float32)
    if weight_mode == "uniform":
        return w
    if weight_mode == "fp_aware":
        # Mildly emphasize avoiding false positives on authentic content, especially high-res web art/photos
        is_real = (df["label"].to_numpy() == 0)
        cohorts = df["source_cohort"].to_numpy()
        is_web = (cohorts == "web_art_photos_hires")
        is_ext_real = (cohorts == "flickr30k_train") | (cohorts == "tiny_genimage_train")
        w[is_real] = 1.15
        w[is_real & (is_web | is_ext_real)] = 1.25
        return w
    raise ValueError(f"Unknown weight_mode: {weight_mode}")


def run_v31_experiment(
    exp_name: str,
    init_mode: str,
    aug_profile: str,
    loss_mode: str,
    weight_mode: str,
    learning_rate: float,
    max_epochs: int,
    patience: int = 2,
    image_size: int = 288,
    micro_batch_size: int = 32,
    grad_accum_steps: int = 2,
    label_smoothing: float = 0.0,
    use_external_train: bool = False,
    selection_metric: str = "auc_fpr",
    seed: int = 42,
) -> Dict[str, Any]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for SignalScope v3.1 training"

    splits_df = build_group_aware_splits(overwrite=False)
    val_df = build_v3_1_val_df(splits_df, max_per_cohort_class=1000, seed=42)
    ext_train_df = None
    ext_tables_cache: Dict[str, pd.DataFrame] = {}
    if use_external_train:
        ext_train_df = pd.read_parquet(V31_OUT_DIR / "manifests" / "v3_1_external_train_pool.parquet")

    ckpt_dir = V31_OUT_DIR / "checkpoints" / exp_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = V31_OUT_DIR / "logs" / f"{exp_name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    metric_path = V31_OUT_DIR / "metrics" / f"{exp_name}_results.json"
    metric_path.parent.mkdir(parents=True, exist_ok=True)

    exp_b_ckpt = V3_OUT_DIR / "checkpoints" / "expB_imagenet_pretrained_288" / "best_model.pt"
    exp_31c_ckpt = V31_OUT_DIR / "checkpoints" / "exp31C_photo_resilient_aug_288" / "best_model.pt"
    if init_mode == "expB":
        model = build_convnext_tiny(pretrained=False).to(device)
        ckpt = torch.load(exp_b_ckpt, map_location=device, weights_only=False)
        state = ckpt.get("state_dict", ckpt)
        model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
        init_desc = f"Warm-start from v3 expB ({compute_file_sha256(exp_b_ckpt)[:12]})"
    elif init_mode == "exp31C":
        model = build_convnext_tiny(pretrained=False).to(device)
        ckpt = torch.load(exp_31c_ckpt, map_location=device, weights_only=False)
        state = ckpt.get("state_dict", ckpt)
        model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
        init_desc = f"Warm-start from exp31C ({compute_file_sha256(exp_31c_ckpt)[:12]})"
    elif init_mode == "imagenet":
        model = build_convnext_tiny(pretrained=True).to(device)
        init_desc = "Pretrained ImageNet ConvNeXt-Tiny (convnext_tiny.in12k_ft_in1k)"
    else:
        raise ValueError(f"Unsupported init_mode: {init_mode}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")

    history: List[Dict[str, Any]] = []
    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    t_run_start = time.time()

    best_ckpt_path = ckpt_dir / "best_model.pt"
    latest_ckpt_path = ckpt_dir / "latest_model.pt"

    print(
        f"\n======================================================================\n"
        f" START V3.1 EXPERIMENT: {exp_name}\n"
        f" Init={init_desc} | Aug={aug_profile} | Loss={loss_mode} (smooth={label_smoothing}, weights={weight_mode})\n"
        f" Res={image_size}x{image_size} | LR={learning_rate} | epochs={max_epochs} | patience={patience}\n"
        f"======================================================================",
        flush=True,
    )

    effective_sampling_ref: Optional[Dict[str, Any]] = None

    for epoch in range(1, max_epochs + 1):
        ep_t0 = time.time()
        torch.cuda.reset_peak_memory_stats(device)

        if use_external_train:
            assert ext_train_df is not None
            ep_train_df, effective_counts = build_v3_1_mixed_epoch_train_df(
                splits_df, ext_train_df=ext_train_df, epoch=epoch, seed=seed
            )
            if effective_sampling_ref is None:
                effective_sampling_ref = effective_counts
            sample_weights = compute_sample_weights(ep_train_df, weight_mode=weight_mode)
            train_tf = get_v3_1_transforms(image_size=image_size, is_training=True, aug_profile=aug_profile)
            ep_ds = MixedV31TrainDataset(
                ep_train_df, transform=train_tf, sample_weights=sample_weights, ext_tables_cache=ext_tables_cache
            )
        else:
            ep_train_df, effective_counts = build_v3_1_epoch_train_df(splits_df, epoch=epoch, seed=seed)
            if effective_sampling_ref is None:
                effective_sampling_ref = effective_counts
            sample_weights = compute_sample_weights(ep_train_df, weight_mode=weight_mode)
            train_tf = get_v3_1_transforms(image_size=image_size, is_training=True, aug_profile=aug_profile)
            ep_ds = V31WeightedArrowDataset(ep_train_df, transform=train_tf, sample_weights=sample_weights)
        ep_loader = DataLoader(ep_ds, batch_size=micro_batch_size, shuffle=True, num_workers=0, pin_memory=True)

        model.train()
        running_loss = 0.0
        n_samples = 0
        optimizer.zero_grad(set_to_none=True)

        for step, (x, y, _, w) in enumerate(ep_loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            w = w.to(device, non_blocking=True)

            if label_smoothing > 0.0:
                targets = y * (1.0 - label_smoothing) + 0.5 * label_smoothing
            else:
                targets = y

            with torch.amp.autocast("cuda"):
                logits = model(x)
                per_sample_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
                loss = (per_sample_loss * w).mean() / grad_accum_steps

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

        # Validation evaluation on 3 in-scope cohorts
        val_res = evaluate_v3_split(
            model=model,
            eval_df=val_df,
            image_size=image_size,
            device=device,
            batch_size=max(32, micro_batch_size * 2),
        )
        ep_dur = time.time() - ep_t0

        # Composite model selection: Cohort-Balanced Macro AUC minus gentle penalty
        macro_auc = float(val_res["cohort_balanced_macro"]["macro_roc_auc"])
        mean_fpr = float(val_res["cohort_balanced_macro"]["mean_fpr"])
        val_loss = float(val_res["overall"]["loss"])
        if selection_metric == "auc_loss":
            selection_score = macro_auc - 0.15 * val_loss
        else:
            selection_score = macro_auc - 0.10 * mean_fpr

        ep_record = {
            "epoch": epoch,
            "lr": round(optimizer.param_groups[0]["lr"], 8),
            "train_samples": n_samples,
            "train_loss": round(train_loss, 4),
            "val_loss": val_res["overall"]["loss"],
            "selection_score": round(selection_score, 4),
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
            f"MacroAUC={macro_auc:.4f} MeanFPR={mean_fpr:.4f} Sel={selection_score:.4f} | {cohort_str}"
        )
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(line + "\n")

        ckpt_payload = {
            "epoch": epoch,
            "experiment_name": exp_name,
            "model_version": "signalscope-v3.1-candidate",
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
            print(f"  -> New BEST checkpoint saved (Epoch {epoch}, Sel={best_score:.4f}, MacroAUC={macro_auc:.4f}, MeanFPR={mean_fpr:.4f})", flush=True)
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
        "aug_profile": aug_profile,
        "loss_mode": loss_mode,
        "label_smoothing": label_smoothing,
        "weight_mode": weight_mode,
        "seed": seed,
        "image_size": image_size,
        "micro_batch_size": micro_batch_size,
        "grad_accum_steps": grad_accum_steps,
        "effective_batch_size": micro_batch_size * grad_accum_steps,
        "learning_rate": learning_rate,
        "max_epochs": max_epochs,
        "best_epoch": best_epoch,
        "best_selection_score": round(best_score, 4),
        "total_duration_sec": round(total_time, 2),
        "best_checkpoint_path": str(best_ckpt_path),
        "best_checkpoint_sha256": best_sha,
        "best_checkpoint_bytes": best_size,
        "excluded_cohorts": ["composite_faces_600x600"],
        "effective_samples_per_epoch": effective_sampling_ref,
        "history": history,
    }
    with open(metric_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


EXPERIMENTS: Dict[str, Dict[str, Any]] = {
    "exp31A": {
        "exp_name": "exp31A_expB_finetune_clean_288",
        "init_mode": "expB",
        "aug_profile": "standard",
        "loss_mode": "bce",
        "weight_mode": "uniform",
        "learning_rate": 1.5e-5,
        "max_epochs": 4,
        "label_smoothing": 0.0,
    },
    "exp31B": {
        "exp_name": "exp31B_imagenet_cohort_bal_288",
        "init_mode": "imagenet",
        "aug_profile": "standard",
        "loss_mode": "bce",
        "weight_mode": "uniform",
        "learning_rate": 3.0e-5,
        "max_epochs": 5,
        "label_smoothing": 0.0,
    },
    "exp31C": {
        "exp_name": "exp31C_photo_resilient_aug_288",
        "init_mode": "imagenet",
        "aug_profile": "photo_resilient",
        "loss_mode": "bce",
        "weight_mode": "uniform",
        "learning_rate": 3.0e-5,
        "max_epochs": 5,
        "label_smoothing": 0.0,
    },
    "exp31D": {
        "exp_name": "exp31D_fp_aware_loss_288",
        "init_mode": "imagenet",
        "aug_profile": "standard",
        "loss_mode": "label_smoothed_weighted_bce",
        "weight_mode": "fp_aware",
        "learning_rate": 3.0e-5,
        "max_epochs": 5,
        "label_smoothing": 0.04,
        "use_external_train": False,
    },
    "exp31E": {
        "exp_name": "exp31E_gen_diverse_fp_aware_288",
        "init_mode": "imagenet",
        "aug_profile": "format_debiased_resilient",
        "loss_mode": "label_smoothed_weighted_bce",
        "weight_mode": "fp_aware",
        "learning_rate": 3.0e-5,
        "max_epochs": 5,
        "label_smoothing": 0.03,
        "use_external_train": True,
    },
    "exp31F": {
        "exp_name": "exp31F_diverse_refined_288",
        "init_mode": "exp31C",
        "aug_profile": "format_debiased_resilient",
        "loss_mode": "label_smoothed_weighted_bce",
        "weight_mode": "fp_aware",
        "learning_rate": 2.0e-5,
        "max_epochs": 4,
        "label_smoothing": 0.02,
        "use_external_train": True,
        "selection_metric": "auc_loss",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=list(EXPERIMENTS.keys()) + ["all"], required=True)
    args = parser.parse_args()

    keys = list(EXPERIMENTS.keys()) if args.exp == "all" else [args.exp]
    for k in keys:
        cfg = EXPERIMENTS[k]
        run_v31_experiment(**cfg)


if __name__ == "__main__":
    main()
