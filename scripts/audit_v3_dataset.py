"""Comprehensive Dataset Audit for SignalScope v3 (New Dataset).

Audits C:\\Programming\\SignalScope-data (HuggingFace cached Arrow shards for
Hemg/AI-Generated-vs-Real-Images-Datasets) without copying dataset images into
the Git repository and strictly without accessing any restricted `test` directory.

Outputs:
- outputs/experiments/signalscope_v3/audit/v3_dataset_audit.json
- outputs/experiments/signalscope_v3/manifests/v3_full_index.parquet
"""

from collections import Counter
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageFile
import pyarrow.ipc as ipc

ImageFile.LOAD_TRUNCATED_IMAGES = False
Image.MAX_IMAGE_PIXELS = 128_000_000

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_ROOT = Path(r"C:\Programming\SignalScope-data")
ARROW_DIR = (
    DATA_ROOT
    / "dataset_cache"
    / "Hemg___ai-generated-vs-real-images-datasets"
    / "default"
    / "0.0.0"
    / "e270a0ad14b3b18a80a78d64e8ad5ec3eb6f798c"
)
DATASET_INFO_PATH = ARROW_DIR / "dataset_info.json"

OUT_DIR = PROJECT_ROOT / "outputs" / "experiments" / "signalscope_v3"
AUDIT_JSON_PATH = OUT_DIR / "audit" / "v3_dataset_audit.json"
MANIFEST_PARQUET_PATH = OUT_DIR / "manifests" / "v3_full_index.parquet"

# Explicit safety assertion: never touch any restricted organizer test directory
assert "test" not in str(ARROW_DIR).lower()

GENERATOR_PATTERNS = {
    "stable_diffusion": re.compile(r"stable\s*diffusion|sdxl|automatic1111|comfyui|invokeai|steps:\s*\d+|cfg\s*scale", re.I),
    "midjourney": re.compile(r"midjourney|\bmj\b", re.I),
    "dall_e": re.compile(r"dall[-_ ]?e", re.I),
    "firefly": re.compile(r"firefly", re.I),
    "flux": re.compile(r"\bflux\b", re.I),
    "imagen": re.compile(r"\bimagen\b", re.I),
    "gemini_gpt_ai": re.compile(r"gemini|gpt[-_ ]?image|openai", re.I),
    "c2pa_ai": re.compile(r"c2pa|content\s*credentials|trainedalgorithmicmedia|digitalcapture", re.I),
}

SOFTWARE_PATTERNS = re.compile(r"(photoshop|lightroom|gimp|adobe|canva|snapseed|picsart|paint)", re.I)


def compute_dhash_uint64(pil_img: Image.Image) -> int:
    """Computes 64-bit difference hash (dHash) using fast grayscale 9x8 resize."""
    gray = pil_img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.uint8)
    diff = arr[:, :-1] > arr[:, 1:]
    bits = diff.reshape(-1).astype(np.uint64)
    powers = np.uint64(1) << np.arange(64, dtype=np.uint64)
    return int(np.sum(bits * powers, dtype=np.uint64))


def resolution_bucket(w: int, h: int) -> str:
    if w == 32 and h == 32:
        return "32x32"
    m = max(w, h)
    if m <= 64:
        return "<=64px"
    if m <= 256:
        return "65-256px"
    if w == 512 and h == 512:
        return "512x512_exact"
    if m <= 512:
        return "257-512px"
    if m <= 1024:
        return "513-1024px"
    if m <= 2048:
        return "1025-2048px"
    return ">2048px"


def extract_metadata_signals(img: Image.Image) -> Dict[str, Any]:
    info_keys = sorted(str(k) for k in img.info.keys())
    has_exif = "exif" in img.info
    has_xmp = "xmp" in img.info
    has_icc = "icc_profile" in img.info

    text_blobs: List[str] = []
    camera_make = None
    camera_model = None
    software = None

    if has_exif:
        try:
            exif = img.getexif()
            if exif:
                if 271 in exif:
                    camera_make = str(exif[271]).strip()[:80]
                    text_blobs.append(camera_make)
                if 272 in exif:
                    camera_model = str(exif[272]).strip()[:80]
                    text_blobs.append(camera_model)
                if 305 in exif:
                    software = str(exif[305]).strip()[:120]
                    text_blobs.append(software)
        except Exception:
            pass

    for k in ("parameters", "prompt", "Comment", "Description", "Software", "Source", "Author", "xmp"):
        if k in img.info:
            val = img.info[k]
            if isinstance(val, bytes):
                text_blobs.append(val[:2048].decode("utf-8", errors="ignore"))
            else:
                text_blobs.append(str(val)[:2048])

    combined_text = " | ".join(text_blobs)
    gen_hits = [name for name, pat in GENERATOR_PATTERNS.items() if pat.search(combined_text)]
    has_camera_hw = bool(camera_make or camera_model)
    sw_hit = None
    if combined_text:
        m = SOFTWARE_PATTERNS.search(combined_text)
        if m:
            sw_hit = m.group(1).lower()

    return {
        "info_keys": info_keys,
        "has_exif": has_exif,
        "has_xmp": has_xmp,
        "has_icc": has_icc,
        "has_camera_hw": has_camera_hw,
        "camera_make": camera_make,
        "camera_model": camera_model,
        "software": software or sw_hit,
        "generator_hints": gen_hits,
    }


def find_near_duplicates_bands(dhashes: np.ndarray, valid_mask: np.ndarray, max_dist: int = 4) -> Dict[str, Any]:
    """Finds near-duplicate pairs (Hamming distance <= max_dist) using 5 disjoint bit bands."""
    band_defs = [(0, 13), (13, 26), (26, 39), (39, 52), (52, 64)]
    valid_indices = np.where(valid_mask)[0]
    candidate_pairs: Set[Tuple[int, int]] = set()

    for lo, hi in band_defs:
        width = hi - lo
        mask = np.uint64((1 << width) - 1)
        keys = (dhashes[valid_indices] >> np.uint64(lo)) & mask
        order = np.argsort(keys, kind="mergesort")
        sorted_keys = keys[order]
        sorted_idx = valid_indices[order]

        n = len(sorted_keys)
        i = 0
        while i < n:
            j = i + 1
            k_val = sorted_keys[i]
            while j < n and sorted_keys[j] == k_val:
                j += 1
            run_len = j - i
            if 1 < run_len <= 64:
                for a in range(i, j):
                    ia = int(sorted_idx[a])
                    for b in range(a + 1, j):
                        ib = int(sorted_idx[b])
                        pair = (ia, ib) if ia < ib else (ib, ia)
                        candidate_pairs.add(pair)
            i = j

    verified_pairs: List[Tuple[int, int, int]] = []
    for ia, ib in candidate_pairs:
        dist = int((int(dhashes[ia]) ^ int(dhashes[ib])).bit_count())
        if dist <= max_dist:
            verified_pairs.append((ia, ib, dist))

    return {
        "candidate_pair_count": len(candidate_pairs),
        "verified_near_dup_pairs": verified_pairs,
    }


def run_audit() -> Dict[str, Any]:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "audit").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "manifests").mkdir(parents=True, exist_ok=True)

    with open(DATASET_INFO_PATH, "r", encoding="utf-8") as f:
        ds_info = json.load(f)

    raw_label_names = ds_info["features"]["label"]["names"]
    raw_to_canonical = {
        idx: (1 if "ai" in name.lower() else 0)
        for idx, name in enumerate(raw_label_names)
    }

    arrow_files = sorted(ARROW_DIR.glob("*.arrow"))
    if not arrow_files:
        raise FileNotFoundError(f"No .arrow files found in {ARROW_DIR}")

    print(f"Found {len(arrow_files)} Arrow shards in {ARROW_DIR}")
    print(f"Raw label names: {raw_label_names} -> canonical mapping (0=Real, 1=AI): {raw_to_canonical}")

    hf_cache_bytes = sum(
        p.stat().st_size for p in (DATA_ROOT / "hf_cache").rglob("*") if p.is_file()
    )
    ds_cache_bytes = sum(
        p.stat().st_size for p in (DATA_ROOT / "dataset_cache").rglob("*") if p.is_file()
    )

    records: List[Dict[str, Any]] = []
    raw_label_counter = Counter()
    canonical_label_counter = Counter()
    missing_label_count = 0
    corrupted_indices: List[Dict[str, Any]] = []
    format_counter = Counter()
    mode_counter = Counter()
    res_counter = Counter()
    bucket_counter = Counter()
    bucket_by_class: Dict[str, Counter] = {"real": Counter(), "fake": Counter()}
    aspect_ratios: List[float] = []
    widths: List[int] = []
    heights: List[int] = []
    path_nonempty = 0
    path_prefixes = Counter()
    exif_by_class = Counter()
    camera_hw_by_class = Counter()
    camera_makes = Counter()
    software_counter = Counter()
    generator_hint_counter = Counter()

    global_idx = 0
    for shard_id, shard_path in enumerate(arrow_files):
        with open(shard_path, "rb") as fp:
            table = ipc.open_stream(fp).read_all()

        n_rows = table.num_rows
        img_col = table["image"]
        lbl_col = table["label"]
        print(f"Scanning shard {shard_id}: {shard_path.name} ({n_rows:,} rows)...")

        for local_idx in range(n_rows):
            raw_lbl = lbl_col[local_idx].as_py()
            if raw_lbl is None or raw_lbl not in raw_to_canonical:
                missing_label_count += 1
                canonical_lbl = -1
                raw_lbl_name = "MISSING"
            else:
                canonical_lbl = raw_to_canonical[raw_lbl]
                raw_lbl_name = raw_label_names[raw_lbl]
                raw_label_counter[raw_lbl_name] += 1
                canonical_label_counter["REAL" if canonical_lbl == 0 else "FAKE"] += 1

            img_struct = img_col[local_idx].as_py()
            img_path_str = img_struct.get("path") or ""
            raw_bytes = img_struct.get("bytes")
            if img_path_str:
                path_nonempty += 1
                path_prefixes[img_path_str.split("/")[0].split("\\")[0][:40]] += 1

            if not raw_bytes:
                corrupted_indices.append({"global_idx": global_idx, "reason": "empty_bytes", "raw_label": raw_lbl_name})
                records.append({
                    "global_idx": global_idx,
                    "shard_id": shard_id,
                    "local_idx": local_idx,
                    "raw_label": raw_lbl if raw_lbl is not None else -1,
                    "raw_label_name": raw_lbl_name,
                    "label": canonical_lbl,
                    "valid": False,
                    "width": 0,
                    "height": 0,
                    "res_bucket": "corrupt",
                    "format": "NONE",
                    "mode": "NONE",
                    "byte_len": 0,
                    "sha256": "",
                    "dhash": 0,
                    "has_exif": False,
                    "has_camera_hw": False,
                    "orig_path": img_path_str,
                })
                global_idx += 1
                continue

            sha256 = hashlib.sha256(raw_bytes).hexdigest()
            byte_len = len(raw_bytes)

            try:
                with Image.open(BytesIO(raw_bytes)) as img:
                    img.load()
                    fmt = str(img.format or "UNKNOWN").upper()
                    mode = str(img.mode or "UNKNOWN").upper()
                    w, h = img.size
                    meta = extract_metadata_signals(img)
                    dhash_val = compute_dhash_uint64(img)

                format_counter[fmt] += 1
                mode_counter[mode] += 1
                res_counter[f"{w}x{h}"] += 1
                bkt = resolution_bucket(w, h)
                bucket_counter[bkt] += 1
                cls_key = "real" if canonical_lbl == 0 else "fake"
                bucket_by_class[cls_key][bkt] += 1
                widths.append(w)
                heights.append(h)
                aspect_ratios.append(w / max(1, h))

                if meta["has_exif"]:
                    exif_by_class[cls_key] += 1
                if meta["has_camera_hw"]:
                    camera_hw_by_class[cls_key] += 1
                if meta["camera_make"]:
                    camera_makes[f"{cls_key}:{meta['camera_make']}"] += 1
                if meta["software"]:
                    software_counter[f"{cls_key}:{meta['software']}"] += 1
                for gh in meta["generator_hints"]:
                    generator_hint_counter[f"{cls_key}:{gh}"] += 1

                records.append({
                    "global_idx": global_idx,
                    "shard_id": shard_id,
                    "local_idx": local_idx,
                    "raw_label": raw_lbl,
                    "raw_label_name": raw_lbl_name,
                    "label": canonical_lbl,
                    "valid": True,
                    "width": w,
                    "height": h,
                    "res_bucket": bkt,
                    "format": fmt,
                    "mode": mode,
                    "byte_len": byte_len,
                    "sha256": sha256,
                    "dhash": np.uint64(dhash_val),
                    "has_exif": meta["has_exif"],
                    "has_camera_hw": meta["has_camera_hw"],
                    "orig_path": img_path_str,
                })
            except Exception as exc:
                corrupted_indices.append({
                    "global_idx": global_idx,
                    "reason": str(exc)[:160],
                    "raw_label": raw_lbl_name,
                    "sha256": sha256,
                })
                records.append({
                    "global_idx": global_idx,
                    "shard_id": shard_id,
                    "local_idx": local_idx,
                    "raw_label": raw_lbl if raw_lbl is not None else -1,
                    "raw_label_name": raw_lbl_name,
                    "label": canonical_lbl,
                    "valid": False,
                    "width": 0,
                    "height": 0,
                    "res_bucket": "corrupt",
                    "format": "CORRUPT",
                    "mode": "CORRUPT",
                    "byte_len": byte_len,
                    "sha256": sha256,
                    "dhash": np.uint64(0),
                    "has_exif": False,
                    "has_camera_hw": False,
                    "orig_path": img_path_str,
                })

            global_idx += 1
            if global_idx % 25000 == 0:
                print(f"  Processed {global_idx:,} / 152,710 images ({time.time() - t0:.1f}s)...")

    df = pd.DataFrame(records)
    df["dhash"] = df["dhash"].astype(np.uint64)

    valid_df = df[df["valid"]].copy()
    sha_counts = valid_df["sha256"].value_counts()
    dup_shas = sha_counts[sha_counts > 1].index
    dup_df = valid_df[valid_df["sha256"].isin(dup_shas)]

    exact_unique_count = int(sha_counts.shape[0])
    exact_dup_excess_rows = int(len(valid_df) - exact_unique_count)
    exact_dup_total_rows = int(len(dup_df))

    sha_label_nunique = dup_df.groupby("sha256")["label"].nunique()
    cross_class_exact_shas = sha_label_nunique[sha_label_nunique > 1].index.tolist()
    intra_real_exact_shas = [
        s for s, grp in dup_df.groupby("sha256")
        if grp["label"].nunique() == 1 and grp["label"].iloc[0] == 0
    ]
    intra_fake_exact_shas = [
        s for s, grp in dup_df.groupby("sha256")
        if grp["label"].nunique() == 1 and grp["label"].iloc[0] == 1
    ]
    cross_class_exact_rows = int(dup_df[dup_df["sha256"].isin(cross_class_exact_shas)].shape[0])

    dhash_counts = valid_df["dhash"].value_counts()
    exact_dhash_dup_groups = int((dhash_counts > 1).sum())
    exact_dhash_excess_rows = int(len(valid_df) - dhash_counts.shape[0])

    dhash_arr = df["dhash"].to_numpy(dtype=np.uint64)
    valid_arr = df["valid"].to_numpy(dtype=bool)
    labels_arr = df["label"].to_numpy(dtype=np.int64)
    shas_arr = df["sha256"].to_numpy()

    print("Running near-duplicate perceptual hashing (5-band LSH, Hamming <= 4)...")
    near_dup_res = find_near_duplicates_bands(dhash_arr, valid_arr, max_dist=4)
    near_pairs = near_dup_res["verified_near_dup_pairs"]

    near_nonexact_pairs = [
        (ia, ib, d) for ia, ib, d in near_pairs if shas_arr[ia] != shas_arr[ib]
    ]
    near_cross_class_pairs = [
        (ia, ib, d) for ia, ib, d in near_nonexact_pairs if labels_arr[ia] != labels_arr[ib]
    ]
    near_intra_class_pairs = [
        (ia, ib, d) for ia, ib, d in near_nonexact_pairs if labels_arr[ia] == labels_arr[ib]
    ]

    parent = list(range(len(df)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    sha_first: Dict[str, int] = {}
    for idx, (v, s) in enumerate(zip(valid_arr, shas_arr)):
        if not v:
            continue
        if s in sha_first:
            union(sha_first[s], idx)
        else:
            sha_first[s] = idx

    for ia, ib, _ in near_pairs:
        union(ia, ib)

    cluster_ids = [find(i) for i in range(len(df))]
    df["dup_cluster_id"] = cluster_ids

    valid_clusters = df[df["valid"]].groupby("dup_cluster_id")["label"].nunique()
    conflicting_cluster_ids = set(valid_clusters[valid_clusters > 1].index.tolist())
    df["has_label_conflict"] = df["dup_cluster_id"].isin(conflicting_cluster_ids)

    MANIFEST_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(MANIFEST_PARQUET_PATH, index=False)

    df["is_32x32"] = (df["width"] == 32) & (df["height"] == 32)
    index_block_summary = []
    block_size = 10000
    for start in range(0, len(df), block_size):
        sub = df.iloc[start:start + block_size]
        index_block_summary.append({
            "range": f"{start}-{min(len(df)-1, start+block_size-1)}",
            "count": int(len(sub)),
            "real_count": int((sub["label"] == 0).sum()),
            "fake_count": int((sub["label"] == 1).sum()),
            "pct_32x32": round(float(100.0 * sub["is_32x32"].mean()), 2),
            "median_max_dim": int(np.median(np.maximum(sub["width"], sub["height"]))),
        })

    w_arr = np.array(widths)
    h_arr = np.array(heights)
    ar_arr = np.array(aspect_ratios)

    audit_summary = {
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "dataset_location": str(ARROW_DIR),
        "dataset_identifier": "Hemg/AI-Generated-vs-Real-Images-Datasets",
        "organizer_test_dir_untouched": True,
        "disk_footprint": {
            "hf_cache_bytes": int(hf_cache_bytes),
            "dataset_cache_bytes": int(ds_cache_bytes),
            "total_bytes": int(hf_cache_bytes + ds_cache_bytes),
            "total_gb": round((hf_cache_bytes + ds_cache_bytes) / (1024**3), 3),
            "dataset_info_reported_size_bytes": int(ds_info.get("size_in_bytes", 0)),
        },
        "preliminary_vs_actual": {
            "preliminary_reported_size_gb": 23.4,
            "actual_disk_size_gb": round((hf_cache_bytes + ds_cache_bytes) / (1024**3), 3),
            "preliminary_reported_count": 220000,
            "actual_row_count": int(len(df)),
            "preliminary_reported_resolution": "512x512 native",
            "actual_resolution_summary": f"{int((df['is_32x32']).sum()):,} images are 32x32 ({100*df['is_32x32'].mean():.2f}%); remaining {int((~df['is_32x32'] & df['valid']).sum()):,} span multi-resolution photography/art up to {int(w_arr.max())}x{int(h_arr.max())}",
        },
        "partitions_in_source": ds_info.get("splits", {}),
        "label_schema": {
            "raw_names": raw_label_names,
            "raw_counts": dict(raw_label_counter),
            "canonical_mapping_note": "CRITICAL INVERSION FIXED: Source label 0='AiArtData' mapped to canonical 1 (FAKE/AI); Source label 1='RealArt' mapped to canonical 0 (REAL).",
            "canonical_counts": dict(canonical_label_counter),
            "missing_or_invalid_labels": int(missing_label_count),
        },
        "integrity": {
            "total_rows": int(len(df)),
            "valid_readable_images": int(len(valid_df)),
            "corrupted_or_unreadable": int(len(corrupted_indices)),
            "corrupted_samples": corrupted_indices[:25],
        },
        "formats": dict(format_counter.most_common()),
        "color_modes": dict(mode_counter.most_common()),
        "resolutions": {
            "top_25_exact_resolutions": dict(res_counter.most_common(25)),
            "buckets_overall": dict(bucket_counter),
            "buckets_real": dict(bucket_by_class["real"]),
            "buckets_fake": dict(bucket_by_class["fake"]),
            "width_stats": {
                "min": int(w_arr.min()),
                "p25": int(np.percentile(w_arr, 25)),
                "median": int(np.median(w_arr)),
                "p75": int(np.percentile(w_arr, 75)),
                "p95": int(np.percentile(w_arr, 95)),
                "max": int(w_arr.max()),
            },
            "height_stats": {
                "min": int(h_arr.min()),
                "p25": int(np.percentile(h_arr, 25)),
                "median": int(np.median(h_arr)),
                "p75": int(np.percentile(h_arr, 75)),
                "p95": int(np.percentile(h_arr, 95)),
                "max": int(h_arr.max()),
            },
            "aspect_ratio_stats": {
                "min": round(float(ar_arr.min()), 3),
                "median": round(float(np.median(ar_arr)), 3),
                "max": round(float(ar_arr.max()), 3),
            },
        },
        "duplicates_and_leakage": {
            "exact_sha256": {
                "unique_hashes": exact_unique_count,
                "excess_duplicate_rows": exact_dup_excess_rows,
                "rows_in_duplicate_groups": exact_dup_total_rows,
                "duplicate_sha_groups_total": int(len(dup_shas)),
                "intra_real_dup_groups": len(intra_real_exact_shas),
                "intra_fake_dup_groups": len(intra_fake_exact_shas),
                "cross_class_conflict_sha_groups": len(cross_class_exact_shas),
                "cross_class_conflict_rows": cross_class_exact_rows,
            },
            "near_duplicate_dhash": {
                "unique_dhashes": int(dhash_counts.shape[0]),
                "exact_dhash_collision_groups": exact_dhash_dup_groups,
                "exact_dhash_excess_rows": exact_dhash_excess_rows,
                "lsh_candidate_pairs": near_dup_res["candidate_pair_count"],
                "verified_near_dup_nonexact_pairs_hamming_le_4": len(near_nonexact_pairs),
                "near_dup_intra_class_pairs": len(near_intra_class_pairs),
                "near_dup_cross_class_pairs": len(near_cross_class_pairs),
            },
            "unified_clusters": {
                "total_unique_clusters_among_valid": int(df[df["valid"]]["dup_cluster_id"].nunique()),
                "conflicting_label_clusters": len(conflicting_cluster_ids),
                "rows_in_conflicting_clusters": int(df["has_label_conflict"].sum()),
            },
        },
        "provenance_and_metadata": {
            "embedded_orig_path_nonempty": int(path_nonempty),
            "path_prefix_counts": dict(path_prefixes.most_common(20)),
            "exif_presence": dict(exif_by_class),
            "camera_hardware_presence": dict(camera_hw_by_class),
            "top_camera_makes": dict(camera_makes.most_common(20)),
            "top_software_hits": dict(software_counter.most_common(20)),
            "generator_metadata_hints": dict(generator_hint_counter.most_common(30)),
            "dataset_card_license": ds_info.get("license", "") or "Unspecified in dataset_info.json",
        },
        "index_block_structure": index_block_summary,
    }

    with open(AUDIT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    print(f"\nAudit complete in {audit_summary['elapsed_seconds']}s.")
    print(f"Saved JSON report: {AUDIT_JSON_PATH}")
    print(f"Saved Manifest Parquet: {MANIFEST_PARQUET_PATH}")
    return audit_summary


if __name__ == "__main__":
    run_audit()
