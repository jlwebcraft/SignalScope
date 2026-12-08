"""Acquires strictly train-split external data (explicitly licensed, zero eval overlap)
for SignalScope v3.1 generator-diverse & authentic-photo representation experiments:

1. `hezarai/flickr30k-fa` (`data/train-00000-of-00007.parquet`, Apache-2.0): Authentic real camera photos.
2. `TheKernel01/Tiny-GenImage` (`data/train-00000-of-00014.parquet`, CC-BY-NC-SA-4.0): Multi-generator train shard.
3. `Thermostatic/frontier-synthetic-images-2026` (`train-rapidata-recraft3-00000..00014`, CDLA-Permissive-2.0):
   Frontier Recraft-3 synthetic imagery (keeps Rapidata FLUX and DALL-E 3 100% unseen in external eval!).
4. `Parveshiiii/AI-vs-Real` (`data/train-00000-of-00005.parquet`, MIT): Balanced AI vs Real (note: 0=AI, 1=Real in source,
   remapped to SignalScope canonical 0=Real, 1=AI).

Asserts zero SHA-256 overlap with ALL `v3_splits.parquet` splits AND ALL `v3_1_external_benchmark.parquet` images.
"""

import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

from huggingface_hub import hf_hub_download
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.v3_1_data import V31_OUT_DIR
from model.v3_data import SPLITS_PARQUET_PATH

EXTERNAL_TRAIN_ROOT = Path(r"C:\Programming\SignalScope-data\external_train")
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


def acquire_train_pool() -> None:
    t0 = time.time()
    EXTERNAL_TRAIN_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    hemg_hashes = set(pd.read_parquet(SPLITS_PARQUET_PATH)["sha256"].astype(str).tolist())
    ext_eval_hashes = set(
        pd.read_parquet(MANIFEST_DIR / "v3_1_external_benchmark.parquet")["sha256"].astype(str).tolist()
    )
    forbidden_hashes = hemg_hashes.union(ext_eval_hashes)
    seen_hashes: set = set()

    records: List[Dict[str, Any]] = []
    skipped_overlap = 0

    def try_add(src_name: str, lic: str, ppath: str, ridx: int, col: str, lbl: int, gen: str, cell: Any) -> None:
        nonlocal skipped_overlap
        raw = extract_image_bytes(cell)
        h = sha256_bytes(raw)
        if h in forbidden_hashes:
            skipped_overlap += 1
            return
        if h in seen_hashes:
            return
        meta = inspect_pil_meta(raw)
        seen_hashes.add(h)
        records.append({
            "source_dataset": src_name,
            "license": lic,
            "parquet_path": ppath,
            "row_idx": int(ridx),
            "image_col": col,
            "label": int(lbl),
            "generator_family": gen,
            "sha256": h,
            **meta,
        })

    # 1. Flickr30k train shard 0 (Apache-2.0, real camera photos)
    fp = hf_hub_download(
        "hezarai/flickr30k-fa",
        "data/train-00000-of-00007.parquet",
        repo_type="dataset",
        local_dir=str(EXTERNAL_TRAIN_ROOT / "flickr30k_train"),
    )
    fdf = pd.read_parquet(fp)
    for idx, row in fdf.iterrows():
        try_add("flickr30k_train", "apache-2.0", str(fp), idx, "image_path", 0, "authentic_flickr_photo", row["image_path"])

    # 2. Tiny-GenImage train shard 0 (CC-BY-NC-SA-4.0)
    tp = hf_hub_download(
        "TheKernel01/Tiny-GenImage",
        "data/train-00000-of-00014.parquet",
        repo_type="dataset",
        local_dir=str(EXTERNAL_TRAIN_ROOT / "tiny_genimage_train"),
    )
    gen_names = {0: "Real", 1: "ADM", 2: "BigGAN", 3: "GLIDE", 4: "Midjourney", 5: "SD14", 6: "SD15", 7: "VQDM", 8: "Wukong"}
    tdf = pd.read_parquet(tp)
    for idx, row in tdf.iterrows():
        try_add(
            "tiny_genimage_train",
            "cc-by-nc-sa-4.0",
            str(tp),
            idx,
            "image",
            int(row["label"]),
            gen_names.get(int(row["generator"]), "unknown"),
            row["image"],
        )

    # 3. Thermostatic Recraft-3 shards 00000..00014 (CDLA-Permissive-2.0) + Z-Image-Turbo (Apache-2.0)
    for i in range(15):
        rel = f"data/train-rapidata-recraft3-{i:05d}-of-00122.parquet"
        rp = hf_hub_download(
            "Thermostatic/frontier-synthetic-images-2026",
            rel,
            repo_type="dataset",
            local_dir=str(EXTERNAL_TRAIN_ROOT / "thermostatic_recraft3"),
        )
        rdf = pd.read_parquet(rp)
        for idx, row in rdf.iterrows():
            try_add("thermostatic_recraft3", "cdla-permissive-2.0", str(rp), idx, "image", 1, "recraft3", row["image"])

    zp = hf_hub_download(
        "Thermostatic/frontier-synthetic-images-2026",
        "data/train-recent-Tongyi-MAI-Z-Image-Turbo.parquet",
        repo_type="dataset",
        local_dir=str(EXTERNAL_TRAIN_ROOT / "thermostatic_zimage"),
    )
    zdf = pd.read_parquet(zp)
    for idx, row in zdf.iterrows():
        try_add("thermostatic_zimage", "apache-2.0", str(zp), idx, "image", 1, "z-image-turbo", row["image"])

    # 4. Parveshiiii/AI-vs-Real train shard 0 (MIT; remapping 0=AI -> 1, 1=Real -> 0)
    pp = hf_hub_download(
        "Parveshiiii/AI-vs-Real",
        "data/train-00000-of-00005.parquet",
        repo_type="dataset",
        local_dir=str(EXTERNAL_TRAIN_ROOT / "parvesh_ai_vs_real"),
    )
    pdf = pd.read_parquet(pp)
    for idx, row in pdf.iterrows():
        canon_lbl = 0 if int(row["binary_label"]) == 1 else 1
        try_add(
            "parvesh_ai_vs_real",
            "mit",
            str(pp),
            idx,
            "image",
            canon_lbl,
            "real_parvesh" if canon_lbl == 0 else "ai_parvesh",
            row["image"],
        )

    out_df = pd.DataFrame(records)
    # Double check zero overlap
    assert len(set(out_df["sha256"]).intersection(forbidden_hashes)) == 0
    out_path = MANIFEST_DIR / "v3_1_external_train_pool.parquet"
    out_df.to_parquet(out_path, index=False)

    summary = {
        "total_clean_external_train_samples": int(len(out_df)),
        "skipped_overlap_with_eval_or_hemg": int(skipped_overlap),
        "zero_overlap_verified": True,
        "by_source": {
            str(s): {"total": int(len(g)), "real": int((g["label"] == 0).sum()), "fake": int((g["label"] == 1).sum())}
            for s, g in out_df.groupby("source_dataset")
        },
        "by_generator_family": {
            f"{k[0]}|{k[1]}|label={k[2]}": int(v)
            for k, v in out_df.groupby(["source_dataset", "generator_family", "label"]).size().items()
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    with open(MANIFEST_DIR / "v3_1_external_train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    acquire_train_pool()
