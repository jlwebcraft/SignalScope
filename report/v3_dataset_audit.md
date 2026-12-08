# SignalScope v3 — Complete Dataset Audit Report

**Date**: December 7, 2026  
**Branch**: `feat/model-v3-training`  
**Audited Dataset Root**: `C:\Programming\SignalScope-data\dataset_cache` (`Hemg/AI-Generated-vs-Real-Images-Datasets`)  
**Machine-Readable Audit JSON**: [`outputs/experiments/signalscope_v3/audit/v3_dataset_audit.json`](../outputs/experiments/signalscope_v3/audit/v3_dataset_audit.json)  
**Cohort Polarity & Baseline Check JSON**: [`outputs/experiments/signalscope_v3/audit/v3_cohort_polarity_check.json`](../outputs/experiments/signalscope_v3/audit/v3_cohort_polarity_check.json)  
**Full Indexed Manifest**: `outputs/experiments/signalscope_v3/manifests/v3_full_index.parquet`  
**Organizer Held-Out Test Safety Status**: **STRICTLY UNTOUCHED** (`C:\Programming\SignalScope-data\test` does not exist on disk and was never accessed, enumerated, or referenced).

---

## Executive Summary & Preliminary vs. Actual Reconciliation

Before running any training, we performed a full-row byte-level, pixel-level, metadata-level, and perceptual-hash audit of all cached Arrow shards in `C:\Programming\SignalScope-data`. Crucially, the audit revealed major discrepancies between preliminary reported expectations and actual dataset reality, plus a **critical label inversion** that would have corrupted training if left unchecked.

| Property | Preliminary Expectation | Verified Audit Finding | Engineering Impact |
| :--- | :--- | :--- | :--- |
| **Dataset Identity** | Generic 220k 512×512 pool | `Hemg/AI-Generated-vs-Real-Images-Datasets` (HuggingFace Parquet/Arrow) | Composite multi-source benchmark combining 4 distinct sub-datasets |
| **Total Disk Footprint** | ~23.4 GB | **5.172 GB** (`hf_cache`: 3.83 GiB + `dataset_cache`: 1.34 GiB; Arrow payload: 1.34 GiB) | Fits comfortably via memory-mapped Arrow reads without copying raw images |
| **Total Image Count** | ~220,000 images | **152,710 rows** (`0` corrupted, `0` missing labels) | `151,163` clean unique images after deduplication & conflict removal |
| **Native Resolutions** | ~512 × 512 native | **71.91% (109,815) are 32×32**; **25.82% (39,429) are 256×256**; **2.27% (3,466) are >256px** (up to 8495×7091; only 11 are exact 512×512) | A naive random split/training loop would be dominated 72% by 32×32 CIFAKE images; cohort-balanced sampling is mandatory |
| **Label Polarity** | Assumed `0=REAL, 1=FAKE` | **INVERTED IN SOURCE:** `0 = AiArtData (81,174)`, `1 = RealArt (71,536)` | Remapped strictly to SignalScope canonical `0 = REAL (71,536)`, `1 = FAKE (81,174)` |

---

## A–F. Directory, Class, Source Cohort, and Generator Breakdown

### A. Directory Structure
```text
C:\Programming\SignalScope-data\
├── temp.py                                       # Dataset inspection script referencing Hemg/AI-Generated-vs-Real-Images-Datasets
├── hf_cache\hub\datasets--Hemg--AI-Generated-vs-Real-Images-Datasets\
│   └── snapshots\...\data\train-00000..00005.parquet   # 6 Parquet shards (1.37 GB compressed)
└── dataset_cache\Hemg___ai-generated-vs-real-images-datasets\default\0.0.0\e270a0ad14b3b18a80a78d64e8ad5ec3eb6f798c\
    ├── dataset_info.json                         # Feature schema & label class names ['AiArtData', 'RealArt']
    ├── ai-generated-vs-real-images-datasets-train-00000-of-00003.arrow  (77,356 rows)
    ├── ai-generated-vs-real-images-datasets-train-00001-of-00003.arrow  (54,303 rows)
    └── ai-generated-vs-real-images-datasets-train-00002-of-00003.arrow  (21,051 rows)
```

### B–F. Quantitative Inventory by Class, Source Cohort & Integrity

The Parquet schema exposes only two columns (`image`, `label`) without an explicit generator metadata column. However, auditing `image["path"]` filenames, native dimensions, and EXIF/XMP headers cleanly decomposes the 152,710 rows into **four distinct underlying source cohorts**:

| Category / Source Cohort | REAL (`label=0`) | FAKE (`label=1`) | Raw Total | Clean Deduped Total | Filename / Resolution Provenance |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`cifake_32x32`** | 50,000 | 59,815 | 109,815 | 108,425 | `0000 (n).jpg` / `0 (n).jpg` (32×32 JPEGs; CIFAR-10 + SDv1.4, overlaps v1/v2 domain) |
| **`faces_256x256`** | 19,787 | 19,641 | 39,428 | 39,296 | `real_<id>.jpg` vs `fake_<id>.jpg` (256×256 JPEGs; portrait/GAN face benchmark) |
| **`composite_faces_600x600`** | 1,081 | 960 | 2,041 | 2,026 | `real_<00001>.jpg` vs `easy_*`/`mid_*`/`hard_*` (600×600 JPEGs; Yonsei-style face splices) |
| **`web_art_photos_hires`** | 668 | 758 | 1,426 | 1,416 | Descriptive web-scraped filenames (154px–8495px; artwork, camera photos, Midjourney/Lensa/DALL-E) |
| **Raw Dataset Total** | **71,536** | **81,174** | **152,710** | — | 100% decoded, 0 corrupt, 0 missing labels |
| **Corrupted / Unreadable** | 0 | 0 | **0** | — | Verified via full `PIL.Image.load()` across all 152,710 rows |
| **Exact SHA-256 Excess Duplicates** | 1 | 1,344 | **1,345** | — | 1,345 duplicate groups (`2,690` rows involved; mostly 32×32 Fake) |
| **Cross-Class Conflict Rows (dHash ≤ 4)** | 97 | 105 | **202** | — | 92 near-duplicate clusters appearing in both REAL and FAKE |
| **Total Clean Usable Dataset** | **71,438** | **79,725** | — | **151,163** | Exact-deduplicated & conflict-free canonical pool |

### E. Generator Indicators Discovered via Filenames & EXIF/XMP Metadata
- Explicit generator tags are absent from Parquet columns, and EXIF metadata is sparse (`exif_presence`: 220 REAL, 137 FAKE; `camera_hardware_presence`: 48 REAL [Canon, Nikon, Sony, Fujifilm, Kodak, Hasselblad, Xiaomi] vs. 6 FAKE).
- Inside `web_art_photos_hires`, filename inspection identifies: **Midjourney** (46 FAKE), **Lensa** (9 FAKE), **DALL-E** (2 FAKE), plus Stable Diffusion / AI-art web keywords and `stability.ai` / `c2pa` markers in EXIF/XMP (`fake:c2pa_ai=1`, `fake:gemini_gpt_ai=1`).
- Inside `composite_faces_600x600`, difficulty tags expose: `easy_*` (240), `mid_*` (480), and `hard_*` (240) face manipulations alongside `real_00001..` (1,081).

---

## G–H. Image Formats, Color Modes, and Native Resolution Distribution

| Format / Mode | Count | Percentage | Notes |
| :--- | ---: | ---: | :--- |
| **JPEG** | 152,553 | 99.90% | Primary encoding across all cohorts |
| **PNG** | 156 | 0.10% | Exclusively in `web_art_photos_hires` |
| **WEBP** | 1 | <0.01% | Single sample in `web_art_photos_hires` |
| **RGB / RGBA / P / L** | 152,627 / 52 / 24 / 7 | 99.95% RGB | 24 palette (`P`) and 52 `RGBA` images require safe RGBA→RGB conversion during loading |

**Native Resolution Summary:**
- `32×32`: **109,815** (71.91%) — 50,000 REAL / 59,815 FAKE
- `65–256px` (predominantly `256×256` = 39,429): **39,479** (25.85%) — 19,791 REAL / 19,688 FAKE
- `257–512px` (including 11 exact `512×512`): **198** (0.13%) — 65 REAL / 133 FAKE
- `513–1024px` (predominantly `600×600` = 2,047): **2,497** (1.64%) — 1,284 REAL / 1,213 FAKE
- `>1024px` (up to `8495×7091`): **721** (0.47%) — 396 REAL / 325 FAKE
- Width percentiles: min `32`, P25 `32`, median `32`, P75 `256`, P95 `256`, max `8,495`. Aspect ratio median `1.0` (range `0.472`–`2.998`).

---

## I–M. Integrity, Duplicates, Near-Duplicates, and Label Verification

1. **Exact Duplicates (SHA-256)**:
   - `151,365` unique raw byte hashes across `152,710` valid images (`1,345` excess duplicate rows).
   - Almost all exact duplicates (`2,672` of `2,690` involved rows) occur inside `cifake_32x32` Fake (`1,344` groups); `0` cross-class exact SHA-256 collisions.
2. **Perceptual Near-Duplicates (64-bit dHash, 5-Band LSH, Hamming Distance $\le 4$)**:
   - `2,060` non-exact near-duplicate pairs verified (`1,956` intra-class, `104` cross-class).
   - Pixel-level MAE check on the 57 cross-class `faces_256x256` dHash pairs revealed a median MAE of `41.70` (min `7.56`, max `140.22`), indicating tightly aligned portrait lighting collisions rather than identical pixels; nevertheless, to prevent any ambiguous boundary noise or split leakage, all **92 cross-class conflict clusters (202 rows)** are quarantined/excluded from clean splits, and all remaining exact/near-duplicate clusters share a single `dup_cluster_id` assigned atomically during group-aware splitting.
3. **Empirical Label Polarity & Baseline Check (`baseline-v1` & `signalscope-v2`)**:
   - Evaluating both production models on a stratified 11,467-sample slice confirms canonical polarity (`0=REAL, 1=FAKE`):
     - `cifake_32x32` (`n=4,000`): `v1` AUC **0.9997** (FPR 1.15%), `v2` AUC **0.9998** (FPR 2.45%). *(Confirms CIFAKE overlap with v1/v2 training).*
     - `faces_256x256` (`n=4,000`): `v1` AUC **0.4780** (FPR 75.45%), `v2` AUC **0.5118** (FPR 1.15%, `mean_p(Real)=0.028`, `mean_p(Fake)=0.033`). *(v2 recognizes real faces as real, but misses 256×256 GAN fake faces).*
     - `composite_faces_600x600` (`n=2,041`): `v1` AUC **0.4913** (FPR 97.22%), `v2` AUC **0.4893** (FPR 42.92%). *(Neither v1 nor v2 detects localized Photoshop face splices).*
     - `web_art_photos_hires` (`n=1,426`): `v1` AUC **0.5070** (FPR 90.72%), `v2` AUC **0.5864** (FPR 15.72%). *(Severe domain gap for v2 on web art/photography).*

---

## N–O. Provenance, Licensing, and Existing Partitions

- **Dataset Provenance & License**: `Hemg/AI-Generated-vs-Real-Images-Datasets` on HuggingFace Hub; `license` field in `dataset_info.json` is unspecified (`""`). Dataset card documents only the single `train` split of `152,710` examples (`['AiArtData', 'RealArt']`).
- **Existing Partitions**: Source contains **only a single `train` split** (no `validation` or `test` split).
- **Split & Leakage Strategy Derived from Audit**:
  1. **Deduplicate** all exact SHA-256 duplicates and **exclude** the 202 cross-class conflict rows $\rightarrow$ **151,163 clean images** (`149,320` unique `dup_cluster_id` groups).
  2. **Group-Aware Stratified Partitioning** by `(source_cohort, label)` keeping `dup_cluster_id` strictly atomic across splits:
     - **Locked Evaluation Holdout (`eval_locked`, 10% of clusters)**: Held strictly out of all training, checkpoint selection, and calibration. Evaluated both **overall** and **per cohort** + **Cohort-Balanced Macro**.
     - **Calibration Partition (`calib`, 5% of clusters)**: Reserved solely for post-hoc Temperature Scaling and threshold verification.
     - **Validation Partition (`val`, 10% of clusters)**: Used for epoch-by-epoch checkpoint selection & early stopping.
     - **Training Pool (`train_full`, 75% of clusters)**: Used to construct balanced multi-domain and source-disjoint training experiments (preventing 72%-dominant `cifake_32x32` from overwhelming higher-resolution cohorts).
  3. **True Source-Disjoint Generalization Protocol**: In addition to locked multi-cohort evaluation, we reserve `web_art_photos_hires` (or `composite_faces_600x600`) completely unseen in dedicated source-disjoint ablation runs (`Exp A / Exp B` vs `Exp C`) to honestly measure unseen-source transfer without over-claiming.
