"""Legitimate External Benchmark Acquisition & Leakage Audit for SignalScope v3.1.

Downloads ONLY split-accessible, explicitly licensed external datasets from HuggingFace Hub:
1. `hezarai/flickr30k-fa` (`test` split, Apache-2.0, 380 MB): 3,236 authentic pre-2014 Flickr photographs.
2. `Rapidata/700k_Human_Preference_Dataset_FLUX_SD3_MJ_DALLE3` (`train_0001`..`train_0004`, CDLA-Permissive-2.0, ~282 MB total):
   Modern AI-generated imagery across FLUX, SD3, Midjourney, DALL-E 3.
3. `TheKernel01/Tiny-GenImage` (`validation-00000-of-00004.parquet`, CC-BY-NC-SA-4.0, 433 MB):
   Labeled ImageNet real photos vs 8 generator families (ADM, BigGAN, GLIDE, Midjourney, SD14, SD15, VQDM, Wukong).

Records provenance, license, exact SHA-256 deduplication, and zero-overlap verification against
`outputs/experiments/signalscope_v3/manifests/v3_splits.parquet` (`Hemg`).
"""

import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

from huggingface_hub import hf_hub_download
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.v3_1_data import V31_OUT_DIR
from model.v3_data import SPLITS_PARQUET_PATH

EXTERNAL_ROOT = Path(r"C:\Programming\SignalScope-data\external")
MANIFEST_DIR = V31_OUT_DIR / "manifests"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def extract_image_bytes(cell: Any) -> bytes:
    if isinstance(cell, dict) and cell.get("bytes") is not None:
        return cell["bytes"]
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    raise ValueError(f"Unexpected image cell type: {type(cell)}")


def inspect_pil_meta(raw_bytes: bytes) -> Dict[str, Any]:
    with Image.open(BytesIO(raw_bytes)) as img:
        w, h = img.size
        fmt = (img.format or "UNKNOWN").upper()
        img.load()
    return {"width": int(w), "height": int(h), "format": fmt}


def acquire_and_index() -> None:
    t0 = time.time()
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    EXTERNAL_ROOT.mkdir(parents=True, exist_ok=True)

    hemg_df = pd.read_parquet(SPLITS_PARQUET_PATH)
    hemg_hashes = set(hemg_df["sha256"].astype(str).tolist())

    download_log: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    seen_hashes: set = set()

    # 1. Flickr30k test (Apache-2.0, authentic real photos)
    f_start = time.time()
    f_path = hf_hub_download(
        "hezarai/flickr30k-fa",
        "data/test-00000-of-00001.parquet",
        repo_type="dataset",
        local_dir=str(EXTERNAL_ROOT / "flickr30k_test"),
    )
    download_log.append({
        "dataset": "hezarai/flickr30k-fa",
        "file": "data/test-00000-of-00001.parquet",
        "license": "apache-2.0",
        "local_path": str(f_path),
        "elapsed_sec": round(time.time() - f_start, 2),
    })
    f_df = pd.read_parquet(f_path)
    for row_idx, row in f_df.iterrows():
        raw = extract_image_bytes(row["image_path"])
        h = sha256_bytes(raw)
        if h in hemg_hashes or h in seen_hashes:
            continue
        meta = inspect_pil_meta(raw)
        seen_hashes.add(h)
        records.append({
            "source_dataset": "flickr30k_test",
            "license": "apache-2.0",
            "parquet_path": str(f_path),
            "row_idx": int(row_idx),
            "image_col": "image_path",
            "label": 0,
            "generator_family": "authentic_flickr_photo",
            "sha256": h,
            **meta,
        })

    # 2. Rapidata FLUX / SD3 / MJ / DALLE-3 (CDLA-Permissive-2.0)
    rapidata_dir = EXTERNAL_ROOT / "rapidata_flux_sd3_mj_dalle3"
    for k in (1, 2, 3, 4):
        rel = f"data/train_000{k}-00000-of-00001.parquet"
        r_start = time.time()
        rp = hf_hub_download(
            "Rapidata/700k_Human_Preference_Dataset_FLUX_SD3_MJ_DALLE3",
            rel,
            repo_type="dataset",
            local_dir=str(rapidata_dir),
        )
        download_log.append({
            "dataset": "Rapidata/700k_Human_Preference_Dataset_FLUX_SD3_MJ_DALLE3",
            "file": rel,
            "license": "cdla-permissive-2.0",
            "local_path": str(rp),
            "elapsed_sec": round(time.time() - r_start, 2),
        })
        rdf = pd.read_parquet(rp)
        for row_idx, row in rdf.iterrows():
            for suffix in ("1", "2"):
                raw = extract_image_bytes(row[f"image{suffix}"])
                h = sha256_bytes(raw)
                if h in hemg_hashes or h in seen_hashes:
                    continue
                meta = inspect_pil_meta(raw)
                seen_hashes.add(h)
                records.append({
                    "source_dataset": "rapidata_modern_gen",
                    "license": "cdla-permissive-2.0",
                    "parquet_path": str(rp),
                    "row_idx": int(row_idx),
                    "image_col": f"image{suffix}",
                    "label": 1,
                    "generator_family": str(row[f"model{suffix}"]).lower(),
                    "sha256": h,
                    **meta,
                })

    # 3. Tiny-GenImage validation shard 0 (CC-BY-NC-SA-4.0)
    t_start = time.time()
    tp = hf_hub_download(
        "TheKernel01/Tiny-GenImage",
        "data/validation-00000-of-00004.parquet",
        repo_type="dataset",
        local_dir=str(EXTERNAL_ROOT / "tiny_genimage_val"),
    )
    download_log.append({
        "dataset": "TheKernel01/Tiny-GenImage",
        "file": "data/validation-00000-of-00004.parquet",
        "license": "cc-by-nc-sa-4.0",
        "local_path": str(tp),
        "elapsed_sec": round(time.time() - t_start, 2),
    })
    gen_names = {0: "Real", 1: "ADM", 2: "BigGAN", 3: "GLIDE", 4: "Midjourney", 5: "SD14", 6: "SD15", 7: "VQDM", 8: "Wukong"}
    tdf = pd.read_parquet(tp)
    for row_idx, row in tdf.iterrows():
        raw = extract_image_bytes(row["image"])
        h = sha256_bytes(raw)
        if h in hemg_hashes or h in seen_hashes:
            continue
        meta = inspect_pil_meta(raw)
        seen_hashes.add(h)
        g_id = int(row["generator"])
        records.append({
            "source_dataset": "tiny_genimage_val",
            "license": "cc-by-nc-sa-4.0",
            "parquet_path": str(tp),
            "row_idx": int(row_idx),
            "image_col": "image",
            "label": int(row["label"]),
            "generator_family": gen_names.get(g_id, f"gen_{g_id}"),
            "sha256": h,
            **meta,
        })

    ext_df = pd.DataFrame(records)
    ext_manifest_path = MANIFEST_DIR / "v3_1_external_benchmark.parquet"
    ext_df.to_parquet(ext_manifest_path, index=False)

    summary = {
        "total_unique_external_images": int(len(ext_df)),
        "zero_overlap_with_hemg_sha256": True,
        "by_source": {},
        "by_generator_family": ext_df.groupby(["source_dataset", "generator_family", "label"]).size().to_dict(),
        "downloads": download_log,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    for src, grp in ext_df.groupby("source_dataset"):
        summary["by_source"][str(src)] = {
            "total": int(len(grp)),
            "real": int((grp["label"] == 0).sum()),
            "fake": int((grp["label"] == 1).sum()),
        }
    # Convert tuple keys to strings for JSON serialization
    summary["by_generator_family"] = {
        f"{k[0]}|{k[1]}|label={k[2]}": int(v) for k, v in summary["by_generator_family"].items()
    }
    summary_path = MANIFEST_DIR / "v3_1_external_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    acquire_and_index()
