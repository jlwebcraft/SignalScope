"""Smoke Test, VRAM Profiling, and Throughput Benchmark for SignalScope v3.

Verifies on NVIDIA RTX 3050 6GB Laptop GPU:
1. End-to-end smoke test (dataset load, labels, transforms, GPU forward+backward,
   AMP GradScaler, AdamW, metrics, checkpoint save & reload verification).
2. DataLoader worker throughput benchmark (`num_workers=0` vs `2` vs `4`) on Windows.
3. Feasible micro-batch sizes & peak VRAM across resolutions:
   224x224, 288x288, 320x320, 384x384.
"""

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.architectures.convnext import build_convnext_tiny
from model.evaluate import calculate_metrics
from model.v3_data import (
    V3_OUT_DIR,
    V3ArrowDataset,
    build_balanced_eval_df,
    build_group_aware_splits,
    get_v3_transforms,
)

BENCH_JSON_PATH = V3_OUT_DIR / "audit" / "v3_hardware_benchmark.json"


def run_smoke_test(splits_df, device: torch.device) -> Dict[str, Any]:
    print("\n=== 1. Running End-to-End Training & Reload Smoke Test ===", flush=True)
    smoke_df = build_balanced_eval_df(splits_df, split_name="train", max_per_cohort_class=40, seed=42)
    ds = V3ArrowDataset(smoke_df, transform=get_v3_transforms(224, is_training=True))
    loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=0, pin_memory=True)

    model = build_convnext_tiny(pretrained=False).to(device)
    v2_ckpt = PROJECT_ROOT / "checkpoints" / "additional_training" / "exp3_5ep" / "best_model.pt"
    ckpt = torch.load(v2_ckpt, map_location=device, weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    model.train()
    losses = []
    all_y, all_p = [], []
    for step, (x, y, _) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        losses.append(float(loss.item()))
        with torch.no_grad():
            probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
        all_y.extend(y.squeeze(-1).cpu().numpy().astype(int).tolist())
        all_p.extend(probs.tolist())
        if step >= 9:
            break

    metrics = calculate_metrics(np.array(all_y), np.array(all_p), 0.50)

    # Save & reload check
    tmp_ckpt = V3_OUT_DIR / "checkpoints" / "smoke_test.pt"
    tmp_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "smoke": True}, tmp_ckpt)

    reloaded = build_convnext_tiny(pretrained=False).to(device)
    r_state = torch.load(tmp_ckpt, map_location=device, weights_only=False)["state_dict"]
    reloaded.load_state_dict(r_state)
    reloaded.eval()
    model.eval()

    x_test = torch.randn(2, 3, 224, 224, device=device)
    with torch.no_grad():
        diff = float((model(x_test) - reloaded(x_test)).abs().max().item())
    assert diff < 1e-6, f"Reload mismatch: {diff}"
    tmp_ckpt.unlink(missing_ok=True)

    print(
        f"Smoke test PASSED: {len(losses)} steps, mean_loss={np.mean(losses):.4f}, "
        f"roc_auc={metrics['roc_auc']:.4f}, reload_max_diff={diff:.2e}",
        flush=True,
    )
    return {
        "passed": True,
        "steps": len(losses),
        "mean_loss": round(float(np.mean(losses)), 4),
        "roc_auc": metrics["roc_auc"],
        "reload_max_diff": diff,
    }


def benchmark_dataloader(splits_df, image_size: int = 224) -> Dict[str, Any]:
    print("\n=== 2. Benchmarking DataLoader num_workers (0 vs 2 vs 4) ===", flush=True)
    sub_df = build_balanced_eval_df(splits_df, split_name="train", max_per_cohort_class=200, seed=42)
    ds = V3ArrowDataset(sub_df, transform=get_v3_transforms(image_size, is_training=True))
    res = {}
    for nw in [0, 2, 4]:
        t0 = time.time()
        kwargs = {"persistent_workers": True, "prefetch_factor": 2} if nw > 0 else {}
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=nw, pin_memory=True, **kwargs)
        n = 0
        for x, y, _ in loader:
            n += x.size(0)
        dt = time.time() - t0
        sps = n / max(1e-6, dt)
        print(f"  num_workers={nw}: {n} samples in {dt:.2f}s ({sps:.1f} samples/s)", flush=True)
        res[f"workers_{nw}"] = {"samples": n, "seconds": round(dt, 2), "samples_per_sec": round(sps, 1)}
    return res


def benchmark_vram_and_speed(device: torch.device) -> List[Dict[str, Any]]:
    print("\n=== 3. Benchmarking Resolutions & Batch Sizes on RTX 3050 6GB ===", flush=True)
    configs = [
        (224, [16, 32, 48, 64]),
        (288, [16, 24, 32, 48]),
        (320, [16, 24, 32]),
        (384, [8, 16, 24]),
    ]
    results = []
    criterion = nn.BCEWithLogitsLoss()

    for res, batch_sizes in configs:
        for bs in batch_sizes:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            try:
                model = build_convnext_tiny(pretrained=False).to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-2)
                scaler = torch.amp.GradScaler("cuda")
                model.train()

                x = torch.randn(bs, 3, res, res, device=device)
                y = torch.ones(bs, 1, device=device)

                # Warmup
                for _ in range(2):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda"):
                        out = model(x)
                        loss = criterion(out, y)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
                t0 = time.time()
                n_iters = 8
                for _ in range(n_iters):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda"):
                        out = model(x)
                        loss = criterion(out, y)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                torch.cuda.synchronize()
                dt = time.time() - t0
                peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
                peak_resv_mb = torch.cuda.max_memory_reserved(device) / (1024**2)
                sps = (bs * n_iters) / dt

                status = "OK" if peak_resv_mb < 5600 else "TIGHT_VRAM"
                entry = {
                    "resolution": res,
                    "batch_size": bs,
                    "status": status,
                    "peak_allocated_mb": round(peak_alloc_mb, 1),
                    "peak_reserved_mb": round(peak_resv_mb, 1),
                    "gpu_samples_per_sec": round(sps, 1),
                    "est_min_per_25k_samples": round((25000.0 / sps) / 60.0, 2),
                }
                print(
                    f"  {res}x{res} | bs={bs:2d} | alloc={peak_alloc_mb:6.1f} MB | "
                    f"reserved={peak_resv_mb:6.1f} MB | {sps:6.1f} img/s | {status}",
                    flush=True,
                )
                results.append(entry)
                del model, optimizer, scaler, x, y, out, loss
            except RuntimeError as exc:
                entry = {
                    "resolution": res,
                    "batch_size": bs,
                    "status": "OOM",
                    "error": str(exc)[:120],
                }
                print(f"  {res}x{res} | bs={bs:2d} | OOM", flush=True)
                results.append(entry)
            torch.cuda.empty_cache()

    return results


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for v3 training benchmarks"
    splits_df = build_group_aware_splits(overwrite=False)

    smoke = run_smoke_test(splits_df, device)
    dl_bench = benchmark_dataloader(splits_df, image_size=224)
    vram_bench = benchmark_vram_and_speed(device)

    out = {
        "gpu_name": torch.cuda.get_device_name(0),
        "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 3),
        "smoke_test": smoke,
        "dataloader_benchmark": dl_bench,
        "vram_resolution_benchmark": vram_bench,
    }
    BENCH_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BENCH_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved hardware benchmark to {BENCH_JSON_PATH}", flush=True)


if __name__ == "__main__":
    main()
