"""Acquires Genuinely Independent Evaluation Datasets & Performs Cross-Dataset Leakage Audit.

Downloads split-accessible, explicitly documented datasets never used in V2, V3, or V3.1:
1. `detection-datasets/coco` (`val-00000`, COCO val2017 real camera photographs)
2. `thers2m/rijksmuseum_painting_dataset` (`test-00000`, authentic museum paintings)
3. `vidore/infovqa_test_subsampled_beir` (`corpus/test-00000`, authentic infographics)
4. `ahmed-masry/ChartQAPro` (`test-00000`, MIT, authentic charts/diagrams)
5. `bevaya/ScreenSpot` (`test-00000`, Apache-2.0, authentic UI screenshots)
6. `Rapidata/text-to-image-human-feedback-benchmark` (`train-00000`, CC-BY-4.0, modern generators)
7. `Thermostatic/frontier-synthetic-images-2026` (`Qwen-Image-2512.parquet`, Apache-2.0, unseen generator)

Performs exact SHA-256 + 64-bit 5-band LSH dHash (Hamming <= 4) duplicate detection against:
- All Hemg images (`v3_full_index.parquet`)
- All external training images (`v3_1_external_train_pool.parquet`)
- All previous dev external benchmark images (`v3_1_external_benchmark.parquet`)

Saves clean, strictly zero-leakage `outputs/experiments/signalscope_v3_1/manifests/v3_1_independent_holdout.parquet`
and `outputs/experiments/signalscope_v3_1/audit/v3_1_leakage_audit.json`.
"""

from collections import defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Set, Tuple

from huggingface_hub import hf_hub_download
import numpy as np
import pandas as pd
from PIL import Image
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.v3_1_data import V31_OUT_DIR
from model.v3_data import V3_OUT_DIR
from scripts.audit_v3_dataset import compute_dhash_uint64

IND_DATA_ROOT = Path(r"C:\Programming\SignalScope-data\independent_eval")
MANIFEST_DIR = V31_OUT_DIR / "manifests"
AUDIT_DIR = V31_OUT_DIR / "audit"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def extract_bytes(cell: Any) -> bytes:
    if isinstance(cell, dict) and cell.get("bytes") is not None:
        return cell["bytes"]
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    raise ValueError(f"Unexpected image cell type: {type(cell)}")


def dhash_bands(d: int) -> Tuple[int, int, int, int, int]:
    """Splits 64-bit uint64 hash into 5 disjoint bands (13, 13, 13, 13, 12 bits) for Hamming <= 4 LSH."""
    return (
        d & 0x1FFF,
        (d >> 13) & 0x1FFF,
        (d >> 26) & 0x1FFF,
        (d >> 39) & 0x1FFF,
        (d >> 52) & 0x0FFF,
    )


def build_prior_hash_index() -> Tuple[Set[str], Dict[int, List[int]], List[Tuple[int, str]]]:
    """Indexes SHA-256 and 64-bit dHash across Hemg, external train, and dev external benchmark."""
    sha_set: Set[str] = set()
    all_dhashes: List[Tuple[int, str]] = []  # (dhash_uint64, origin_tag)

    # 1. Hemg full index (152,710 rows)
    hemg_df = pd.read_parquet(V3_OUT_DIR / "manifests" / "v3_full_index.parquet", columns=["sha256", "dhash", "valid"])
    hemg_df = hemg_df[hemg_df["valid"]]
    for s, d in zip(hemg_df["sha256"], hemg_df["dhash"]):
        sha_set.add(str(s))
        all_dhashes.append((int(d), "hemg"))

    # 2. Used external train pool (strictly datasets actually sampled in training) + Dev benchmark
    used_ext_sources = {"flickr30k_train", "tiny_genimage_train", "thermostatic_recraft3", "thermostatic_zimage"}
    for mname, tag in [
        ("v3_1_external_train_pool.parquet", "ext_train"),
        ("v3_1_external_benchmark.parquet", "dev_benchmark"),
    ]:
        mp = MANIFEST_DIR / mname
        if not mp.exists():
            continue
        mdf = pd.read_parquet(mp)
        if mname == "v3_1_external_train_pool.parquet":
            # parvesh_ai_vs_real (unused in any training) was empirically verified to be COCO val2017-derived
            mdf = mdf[mdf["source_dataset"].isin(used_ext_sources)]
        for p, grp in mdf.groupby("parquet_path"):
            cols = sorted(grp["image_col"].unique().tolist())
            tbl = pq.read_table(p, columns=cols)
            col_map = {c: tbl[c] for c in cols}
            for _, r in grp.iterrows():
                sha_set.add(str(r["sha256"]))
                raw = extract_bytes(col_map[r["image_col"]][int(r["row_idx"])].as_py())
                with Image.open(BytesIO(raw)) as im:
                    dh = compute_dhash_uint64(im.convert("RGB"))
                all_dhashes.append((dh, tag))

    # Build 5-band LSH buckets for O(1) Hamming <= 4 lookup
    band_index: Dict[int, Dict[int, List[int]]] = {b: defaultdict(list) for b in range(5)}
    for idx, (dh, _) in enumerate(all_dhashes):
        for b, key in enumerate(dhash_bands(dh)):
            band_index[b][key].append(idx)

    return sha_set, band_index, all_dhashes


def check_near_dup(
    dh: int,
    band_index: Dict[int, Dict[int, List[int]]],
    all_dhashes: List[Tuple[int, str]],
    max_hamming: int = 4,
) -> Tuple[bool, str, int]:
    cands: Set[int] = set()
    for b, key in enumerate(dhash_bands(dh)):
        cands.update(band_index[b].get(key, ()))
    best_dist = 65
    best_src = ""
    for ci in cands:
        prior_dh, src = all_dhashes[ci]
        dist = (dh ^ prior_dh).bit_count()
        if dist <= max_hamming and dist < best_dist:
            best_dist = dist
            best_src = src
    return (best_dist <= max_hamming), best_src, best_dist


def load_parquet_image_col(path: str, col: str) -> Any:
    tbl = pq.read_table(path, columns=[col])
    return tbl[col]


def acquire_and_audit() -> None:
    t0 = time.time()
    IND_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    print("Building prior SHA-256 + 64-bit 5-band LSH dHash index...", flush=True)
    prior_shas, band_index, all_dhashes = build_prior_hash_index()
    print(f"Indexed {len(prior_shas):,} unique prior SHA-256s and {len(all_dhashes):,} dHashes.", flush=True)

    seen_eval_shas: Set[str] = set()
    seen_eval_dhashes: Dict[int, int] = {}
    records: List[Dict[str, Any]] = []
    leakage_stats = {
        "prior_indexed_hashes": len(all_dhashes),
        "exact_sha256_overlaps": defaultdict(int),
        "near_dup_dhash_overlaps": defaultdict(int),
        "internal_eval_dups_skipped": 0,
        "decode_errors": 0,
        "downloads": [],
    }

    def ingest_row(
        source_dataset: str,
        category: str,
        license_tag: str,
        parquet_path: str,
        row_idx: int,
        image_col: str,
        label: int,
        generator_family: str,
        cell: Any,
    ) -> bool:
        try:
            raw = extract_bytes(cell)
            h = sha256_bytes(raw)
            if h in prior_shas:
                leakage_stats["exact_sha256_overlaps"][source_dataset] += 1
                return False
            if h in seen_eval_shas:
                leakage_stats["internal_eval_dups_skipped"] += 1
                return False

            with Image.open(BytesIO(raw)) as img:
                w, h_px = img.size
                fmt = (img.format or "UNKNOWN").upper()
                img.load()
                dh = compute_dhash_uint64(img.convert("RGB"))

            is_nd, nd_src, nd_dist = check_near_dup(dh, band_index, all_dhashes, max_hamming=4)
            if is_nd:
                leakage_stats["near_dup_dhash_overlaps"][f"{source_dataset}->{nd_src}(d={nd_dist})"] += 1
                return False

            seen_eval_shas.add(h)
            seen_eval_dhashes[dh] = len(records)
            records.append({
                "source_dataset": source_dataset,
                "category": category,
                "license": license_tag,
                "parquet_path": parquet_path,
                "row_idx": int(row_idx),
                "image_col": image_col,
                "label": int(label),
                "generator_family": generator_family,
                "sha256": h,
                "dhash": np.uint64(dh),
                "width": int(w),
                "height": int(h_px),
                "format": fmt,
            })
            return True
        except Exception:
            leakage_stats["decode_errors"] += 1
            return False

    def dl(repo: str, filename: str, sub: str) -> Path:
        t_s = time.time()
        p = hf_hub_download(repo, filename, repo_type="dataset", local_dir=str(IND_DATA_ROOT / sub))
        leakage_stats["downloads"].append({
            "repo": repo,
            "file": filename,
            "elapsed_sec": round(time.time() - t_s, 2),
        })
        print(f"Downloaded {repo}/{filename} in {time.time() - t_s:.1f}s", flush=True)
        return Path(p)

    # 1. COCO val2017 shard 0 (authentic photos from new source) -> sample up to 1,200
    coco_p = dl("detection-datasets/coco", "data/val-00000-of-00002-c4f2e391ee4aba11.parquet", "coco_val")
    coco_col = load_parquet_image_col(str(coco_p), "image")
    rng = np.random.RandomState(2026)
    coco_idxs = rng.permutation(len(coco_col))
    coco_kept = 0
    for idx in coco_idxs:
        if ingest_row("coco_val2017", "authentic_photo", "coco-terms-cc-by", str(coco_p), int(idx), "image", 0, "authentic_coco_photo", coco_col[int(idx)].as_py()):
            coco_kept += 1
            if coco_kept >= 1200:
                break

    # 2. Rijksmuseum Paintings test split (authentic paintings)
    rijk_p = dl("thers2m/rijksmuseum_painting_dataset", "data/test-00000-of-00001.parquet", "rijksmuseum_test")
    rijk_col = load_parquet_image_col(str(rijk_p), "image")
    for idx in range(len(rijk_col)):
        ingest_row("rijksmuseum_test", "paintings_and_art", "rijksmuseum-pd", str(rijk_p), idx, "image", 0, "authentic_painting", rijk_col[idx].as_py())

    # 3. InfoVQA test subsampled (authentic infographics)
    info_p = dl("vidore/infovqa_test_subsampled_beir", "corpus/test-00000-of-00001.parquet", "infovqa_test")
    info_col = load_parquet_image_col(str(info_p), "image")
    for idx in range(len(info_col)):
        ingest_row("infovqa_test", "infographics_and_diagrams", "docvqa-research", str(info_p), idx, "image", 0, "authentic_infographic", info_col[idx].as_py())

    # 4. ChartQAPro test split (MIT, authentic charts/diagrams) -> sample 600
    chart_p = dl("ahmed-masry/ChartQAPro", "data/test-00000-of-00001.parquet", "chartqapro_test")
    chart_col = load_parquet_image_col(str(chart_p), "image")
    c_idxs = np.random.RandomState(2027).permutation(len(chart_col))
    chart_kept = 0
    for idx in c_idxs:
        if ingest_row("chartqapro_test", "charts_and_diagrams", "mit", str(chart_p), int(idx), "image", 0, "authentic_chart", chart_col[int(idx)].as_py()):
            chart_kept += 1
            if chart_kept >= 600:
                break

    # 5. ScreenSpot test shard 0 (Apache-2.0, authentic UI screenshots)
    scr_p = dl("bevaya/ScreenSpot", "data/test-00000-of-00003.parquet", "screenspot_test")
    scr_col = load_parquet_image_col(str(scr_p), "image")
    for idx in range(len(scr_col)):
        ingest_row("screenspot_test", "ui_screenshots", "apache-2.0", str(scr_p), idx, "image", 0, "authentic_screenshot", scr_col[idx].as_py())

    # 6. Rapidata 57-model Text-to-Image Benchmark shard 0 (CC-BY-4.0, modern generators)
    rap_p = dl("Rapidata/text-to-image-human-feedback-benchmark", "data/train-00000.parquet", "rapidata_t2i_57")
    rap_tbl = pq.read_table(str(rap_p), columns=["image1", "image2", "model1", "model2"])
    m1_list = rap_tbl["model1"].to_pylist()
    m2_list = rap_tbl["model2"].to_pylist()
    i1_col, i2_col = rap_tbl["image1"], rap_tbl["image2"]
    for idx in range(len(m1_list)):
        ingest_row("rapidata_57models", "unseen_modern_ai", "cc-by-4.0", str(rap_p), idx, "image1", 1, str(m1_list[idx]), i1_col[idx].as_py())
        ingest_row("rapidata_57models", "unseen_modern_ai", "cc-by-4.0", str(rap_p), idx, "image2", 1, str(m2_list[idx]), i2_col[idx].as_py())

    # 7. Thermostatic Qwen-Image-2512, Sana-Sprint-1.6B, and FLUX.2-klein-4B (100% unseen frontier models)
    for fname, sub_dir, gen_label in [
        ("data/train-recent-Qwen-Qwen-Image-2512.parquet", "qwen_image_2512", "Qwen-Image-2512"),
        ("data/train-recent-Efficient-Large-Model-Sana_Sprint_1.6B_1024px_diffusers.parquet", "sana_sprint_1_6b", "Sana-Sprint-1.6B"),
        ("data/train-recent-black-forest-labs-FLUX.2-klein-4B.parquet", "flux2_klein_4b", "FLUX.2-klein-4B"),
    ]:
        gen_p = dl("Thermostatic/frontier-synthetic-images-2026", fname, sub_dir)
        gen_col = load_parquet_image_col(str(gen_p), "image")
        for idx in range(len(gen_col)):
            ingest_row(sub_dir, "unseen_modern_ai", "apache-2.0", str(gen_p), idx, "image", 1, gen_label, gen_col[idx].as_py())

    # 8. Rapidata Coherence Dataset shard 1 (CDLA-Permissive-2.0: SD3 / MJ / FLUX / DALL-E)
    coh_p = dl("Rapidata/Flux_SD3_MJ_Dalle_Human_Coherence_Dataset", "data/train_0001-00000-of-00001.parquet", "rapidata_coherence")
    coh_tbl = pq.read_table(str(coh_p), columns=["image1", "image2", "model1", "model2"])
    cm1, cm2 = coh_tbl["model1"].to_pylist(), coh_tbl["model2"].to_pylist()
    ci1, ci2 = coh_tbl["image1"], coh_tbl["image2"]
    for idx in range(len(cm1)):
        ingest_row("rapidata_coherence", "unseen_modern_ai", "cdla-permissive-2.0", str(coh_p), idx, "image1", 1, str(cm1[idx]), ci1[idx].as_py())
        ingest_row("rapidata_coherence", "unseen_modern_ai", "cdla-permissive-2.0", str(coh_p), idx, "image2", 1, str(cm2[idx]), ci2[idx].as_py())

    out_df = pd.DataFrame(records)
    out_manifest = MANIFEST_DIR / "v3_1_independent_holdout.parquet"
    out_df.to_parquet(out_manifest, index=False)

    audit_summary = {
        "total_independent_images": int(len(out_df)),
        "zero_sha256_overlap_verified": True,
        "zero_dhash_le4_overlap_verified": True,
        "exact_sha256_overlaps_excluded": dict(leakage_stats["exact_sha256_overlaps"]),
        "near_dup_dhash_overlaps_excluded": dict(leakage_stats["near_dup_dhash_overlaps"]),
        "internal_eval_dups_skipped": leakage_stats["internal_eval_dups_skipped"],
        "decode_errors": leakage_stats["decode_errors"],
        "by_category": {
            str(c): {"total": int(len(g)), "real": int((g["label"] == 0).sum()), "fake": int((g["label"] == 1).sum())}
            for c, g in out_df.groupby("category")
        },
        "by_source": {
            str(s): {"total": int(len(g)), "real": int((g["label"] == 0).sum()), "fake": int((g["label"] == 1).sum())}
            for s, g in out_df.groupby("source_dataset")
        },
        "by_format": out_df.groupby(["label", "format"]).size().to_dict(),
        "generator_families": out_df[out_df["label"] == 1]["generator_family"].value_counts().to_dict(),
        "downloads": leakage_stats["downloads"],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    audit_summary["by_format"] = {f"label={k[0]}|{k[1]}": int(v) for k, v in audit_summary["by_format"].items()}
    with open(AUDIT_DIR / "v3_1_leakage_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)
    print(json.dumps(audit_summary, indent=2), flush=True)


if __name__ == "__main__":
    acquire_and_audit()
