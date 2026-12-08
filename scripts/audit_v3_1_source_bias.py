"""Source, Format & Compression Bias Audit for SignalScope v3.1 (Phase 7).

Tests whether `signalscope-v2`, `v3_expB`, and frozen `exp31F_diverse_refined_288`
rely on container/format encoding (JPEG vs PNG vs WEBP), resolution mismatches,
or acquisition artifacts by running format-standardized & resolution-matched
interventions on identical image content from the dev external benchmark.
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

from model.evaluate import calculate_metrics
from model.v3_1_data import V31_OUT_DIR, get_v3_1_transforms
from model.v3_data import V3_OUT_DIR
from scripts.evaluate_v3_candidates import load_model_from_ckpt

AUDIT_DIR = V31_OUT_DIR / "audit"


def reencode_image(pil_img: Image.Image, target_fmt: str, quality: int = 90) -> Image.Image:
    buf = BytesIO()
    if target_fmt == "JPEG":
        pil_img.save(buf, format="JPEG", quality=quality)
    elif target_fmt == "WEBP":
        pil_img.save(buf, format="WEBP", quality=quality)
    elif target_fmt == "PNG":
        pil_img.save(buf, format="PNG")
    else:
        return pil_img
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class ControlledInterventionDataset(Dataset):
    """Applies format standardization or resolution matching cleanly on decoded RGB pixels."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_size: int,
        target_fmt: str = "native",
        jpeg_q: int = 90,
        match_long_side: int = 0,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.tensor_tf = get_v3_1_transforms(image_size=image_size, is_training=False)
        self.target_fmt = target_fmt
        self.jpeg_q = jpeg_q
        self.match_long_side = match_long_side
        self._cols: Dict[str, Dict[str, Any]] = {}
        for p, grp in self.df.groupby("parquet_path"):
            cols = sorted(grp["image_col"].unique().tolist())
            tbl = pq.read_table(p, columns=cols)
            self._cols[p] = {c: tbl[c] for c in cols}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        cell = self._cols[row["parquet_path"]][row["image_col"]][int(row["row_idx"])].as_py()
        raw_bytes = cell["bytes"] if isinstance(cell, dict) else bytes(cell)
        with Image.open(BytesIO(raw_bytes)) as img:
            if img.mode in ("P", "LA") or ("transparency" in img.info):
                img = img.convert("RGBA")
            pil_img = img.convert("RGB")

        if self.match_long_side > 0:
            w, h = pil_img.size
            scale = self.match_long_side / max(w, h)
            nw, nh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
            pil_img = pil_img.resize((nw, nh), Image.Resampling.BICUBIC)

        if self.target_fmt != "native":
            pil_img = reencode_image(pil_img, self.target_fmt, quality=self.jpeg_q)

        return self.tensor_tf(pil_img), int(row["label"])


def predict_probs(model, temp: float, ds: Dataset, device: torch.device, bs: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                probs = torch.sigmoid(model(x).squeeze(-1) / temp)
            ys.extend(y.numpy().astype(int).tolist())
            ps.extend(probs.cpu().numpy().astype(float).tolist())
    return np.array(ys, dtype=int), np.array(ps, dtype=float)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    ext_df = pd.read_parquet(V31_OUT_DIR / "manifests" / "v3_1_external_benchmark.parquet")

    # Build two diagnostic subsets from the dev external benchmark:
    # Pair 1: Tiny-GenImage Val (JPEG Real vs PNG Fake, 875R / 875F -> sample 400R / 400F)
    tg_sub = pd.concat([
        ext_df[(ext_df["source_dataset"] == "tiny_genimage_val") & (ext_df["label"] == 0)].sample(400, random_state=42),
        ext_df[(ext_df["source_dataset"] == "tiny_genimage_val") & (ext_df["label"] == 1)].sample(400, random_state=42),
    ], ignore_index=True)

    # Pair 2: Flickr30k (JPEG <=500px Real) vs Rapidata (FLUX WEBP 1024px + DALLE-3 JPEG 1024px)
    fl_rap_sub = pd.concat([
        ext_df[ext_df["source_dataset"] == "flickr30k_test"].sample(500, random_state=42),
        ext_df[ext_df["generator_family"] == "flux"].sample(250, random_state=42),
        ext_df[ext_df["generator_family"] == "dalle-3"].sample(250, random_state=42),
    ], ignore_index=True)

    models_cfg = [
        ("signalscope_v2", PROJECT_ROOT / "checkpoints" / "additional_training" / "exp3_5ep" / "best_model.pt", 0.9986),
        ("v3_expB", V3_OUT_DIR / "checkpoints" / "expB_imagenet_pretrained_288" / "best_model.pt", 1.61709),
        ("exp31F_diverse_refined_288", V31_OUT_DIR / "checkpoints" / "exp31F_diverse_refined_288" / "best_model.pt", 0.974612),
    ]

    report: Dict[str, Any] = {"subsets": {"tiny_genimage_800": len(tg_sub), "flickr_vs_rapidata_1000": len(fl_rap_sub)}, "models": {}}

    for mname, ckpt_p, temp in models_cfg:
        m_obj, res = load_model_from_ckpt(ckpt_p, device)
        m_res: Dict[str, Any] = {"resolution": res, "temperature": temp, "tiny_genimage_controls": {}, "flickr_rapidata_controls": {}}

        # Control runs on Tiny-GenImage (JPEG real vs PNG fake)
        _, p_tg_native = predict_probs(m_obj, temp, ControlledInterventionDataset(tg_sub, res, "native"), device)
        for ctrl_name, tfmt, q, side in [
            ("native_jpeg_vs_png", "native", 90, 0),
            ("matched_jpeg_q90", "JPEG", 90, 0),
            ("matched_jpeg_q75", "JPEG", 75, 0),
            ("matched_png_lossless", "PNG", 90, 0),
            ("matched_webp_q90", "WEBP", 90, 0),
            ("matched_res384_jpeg_q90", "JPEG", 90, 384),
        ]:
            y_arr, p_arr = predict_probs(m_obj, temp, ControlledInterventionDataset(tg_sub, res, tfmt, q, side), device)
            met = calculate_metrics(y_arr, p_arr, 0.50)
            m_res["tiny_genimage_controls"][ctrl_name] = {
                "roc_auc": met["roc_auc"],
                "accuracy": met["accuracy"],
                "fpr": met["fpr"],
                "recall": met["recall"],
                "mean_abs_shift_vs_native": round(float(np.mean(np.abs(p_arr - p_tg_native))), 4),
            }

        # Control runs on Flickr (JPEG <=500) vs FLUX (WEBP 1024) + DALLE-3 (JPEG 1024)
        _, p_fr_native = predict_probs(m_obj, temp, ControlledInterventionDataset(fl_rap_sub, res, "native"), device)
        for ctrl_name, tfmt, q, side in [
            ("native_mixed_formats", "native", 90, 0),
            ("matched_jpeg_q90", "JPEG", 90, 0),
            ("matched_webp_q90", "WEBP", 90, 0),
            ("matched_res512_jpeg_q90", "JPEG", 90, 512),
        ]:
            y_arr, p_arr = predict_probs(m_obj, temp, ControlledInterventionDataset(fl_rap_sub, res, tfmt, q, side), device)
            met = calculate_metrics(y_arr, p_arr, 0.50)
            flux_mask = (fl_rap_sub["generator_family"] == "flux").to_numpy()
            dalle_mask = (fl_rap_sub["generator_family"] == "dalle-3").to_numpy()
            real_mask = (fl_rap_sub["label"] == 0).to_numpy()
            flux_auc = roc_auc_score(np.concatenate([y_arr[real_mask], y_arr[flux_mask]]), np.concatenate([p_arr[real_mask], p_arr[flux_mask]]))
            dalle_auc = roc_auc_score(np.concatenate([y_arr[real_mask], y_arr[dalle_mask]]), np.concatenate([p_arr[real_mask], p_arr[dalle_mask]]))
            m_res["flickr_rapidata_controls"][ctrl_name] = {
                "roc_auc": met["roc_auc"],
                "fpr": met["fpr"],
                "recall": met["recall"],
                "flux_auc": round(float(flux_auc), 4),
                "flux_recall": round(float(np.mean(p_arr[flux_mask] >= 0.50)), 4),
                "dalle3_auc": round(float(dalle_auc), 4),
                "dalle3_recall": round(float(np.mean(p_arr[dalle_mask] >= 0.50)), 4),
                "mean_abs_shift_vs_native": round(float(np.mean(np.abs(p_arr - p_fr_native))), 4),
            }

        report["models"][mname] = m_res
        print(f"Completed source bias checks for {mname}", flush=True)

    report["elapsed_seconds"] = round(time.time() - t0, 2)
    out_path = AUDIT_DIR / "v3_1_source_bias_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved source bias audit in {report['elapsed_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
