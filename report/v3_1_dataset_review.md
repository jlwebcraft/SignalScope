# SignalScope v3.1 — Dataset Semantics, Hygiene & External Acquisition Report

**Date**: December 8, 2026  
**Branch**: `feat/model-v3-1-improvements`  
**Internal Audited Source**: `C:\Programming\SignalScope-data\dataset_cache` (`Hemg/AI-Generated-vs-Real-Images-Datasets`)  
**External Eval Manifest**: [`v3_1_external_benchmark.parquet`](../outputs/experiments/signalscope_v3_1/manifests/v3_1_external_benchmark.parquet) ([`v3_1_external_summary.json`](../outputs/experiments/signalscope_v3_1/manifests/v3_1_external_summary.json))  
**External Train Pool Manifest**: [`v3_1_external_train_pool.parquet`](../outputs/experiments/signalscope_v3_1/manifests/v3_1_external_train_pool.parquet) ([`v3_1_external_train_summary.json`](../outputs/experiments/signalscope_v3_1/manifests/v3_1_external_train_summary.json))

---

## 1. Task Definition & Semantic Hygiene Corrections

SignalScope's binary classifier solves **AUTHENTIC IMAGE (`label=0`) vs. AI-GENERATED IMAGE (`label=1`)**. Auditing the four cohorts inside `Hemg/AI-Generated-vs-Real-Images-Datasets` (`151,163` clean unique images across `149,320` atomic `dup_cluster_id` groups) exposed two critical semantic issues in v3 training:

1. **Photoshop Face-Splices (`composite_faces_600x600`, $N = 2,026$ clean)**:
   - Comprises Yonsei facial-component splices (`easy_*`, `mid_*`, `hard_*`, `real_*`), which are human Photoshop edits rather than generative AI synthesis.
   - **v3.1 Fix**: Removed `composite_faces_600x600` (`1,418` train samples) completely from binary AI-vs-Real training (`0` samples in every v3.1 training epoch) and preserved it strictly as a separate manipulated-image evaluation cohort (`eval_locked`, $N=304$).

2. **Web Subcategory Class Skew (`web_art_photos_hires`, $N = 985$ train)**:
   - Auditing filename and format provenance within `web_art_photos_hires` revealed stark imbalance across visual categories:
     - `general_photos_and_editorial`: `395` Real / `389` Fake
     - `landscapes_and_architecture`: `19` Real / `28` Fake
     - `paintings_and_illustration`: `31` Real / `20` Fake
     - `graphics_and_pngs`: **`20` Real / `83` Fake** (**4.15:1 FAKE skew**)
   - Uniformly repeating `web_art_photos_hires` in v3 caused ConvNeXt to learn a spurious shortcut (`PNG / flat graphic -> AI`), driving a `25.00%` false-positive rate on authentic PNG infographics and `44.44%` on real paintings.
   - **v3.1 Fix**: Implemented `build_v3_1_epoch_train_df()` ([`model/v3_1_data.py`](../model/v3_1_data.py)) enforcing exact **50/50 REAL/FAKE sampling inside every web subcategory** alongside deterministic cyclic rotation over `cifake_32x32` and `faces_256x256`.

---

## 2. External Dataset Recovery & Leakage-Free Benchmark Suite

### A. Previously Missing v2 Benchmarks (Exact Blockers)

| Benchmark | License / Provenance | Status | Verified Exact Blocker |
| :--- | :--- | :---: | :--- |
| **`pthan12/AIGenImages2026`** (19 modern generators) | CC-BY-4.0 (`WildFC` paper) | **BLOCKED** | Single monolithic `11.14 GB` `aigenimages2026.tar.gz` with no split-level file access (~339 KB/s unauthenticated HF HTTP throughput $\rightarrow$ >9 hours). |
| **`pthan12/WildFC`** (paired in-the-wild dataset) | CC-BY-4.0 (gated) | **BLOCKED** | Gated HuggingFace repository returning `401 Unauthorized` without explicit user HF token and license-form approval. |
| **`version-2/REAL`** (132,528 Kaggle GUIE real photos) | Kaggle Competition | **BLOCKED** | Requires user Kaggle API credentials (`~/.kaggle/kaggle.json` absent on host). |

### B. Acquired Split-Accessible, Explicitly Licensed External Evaluation Benchmark ($N = 7,036$)

All external evaluation shards were downloaded into `C:\Programming\SignalScope-data\external`, verified via PIL decode, and checked for **zero SHA-256 overlap** against every image in `v3_splits.parquet` (`Hemg`):

| Source Dataset | Split / Shards Used | Verified License | Real (`0`) | Fake (`1`) | Subtypes / Generators | Usage Rule |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| **`hezarai/flickr30k-fa`** | `test-00000-of-00001.parquet` (`380 MB`) | **Apache-2.0** | `3,236` | `0` | Pre-2014 authentic Flickr camera photos (`JPEG`) | **Evaluation Only (Untouched)** |
| **`Rapidata/700k_Human_Preference_Dataset_FLUX_SD3_MJ_DALLE3`** | `train_0001..0004` (`~282 MB` total) | **CDLA-Permissive-2.0** | `0` | `2,050` | **`dalle-3`** (`1,014` `JPEG`), **`flux`** (`1,036` `WEBP`) | **Zero-Shot Unseen Evaluation Only** |
| **`TheKernel01/Tiny-GenImage`** | `validation-00000-of-00004.parquet` (`433 MB`) | **CC-BY-NC-SA-4.0** | `875` | `875` | `Real` (`JPEG`) + `ADM`, `BigGAN`, `GLIDE`, `Midjourney`, `SD15`, `VQDM`, `Wukong` (`125` each, `PNG`) | **Disjoint Validation Benchmark Only** |
| **Total External Benchmark** | — | Explicitly Licensed | **`4,111`** | **`2,925`** | **`9` generator families + `2` authentic photo domains** | **100% excluded from training** |

### C. Disjoint External Train-Only Pool (For `exp31E` & `exp31F`)

To address cross-generator generalization gaps while keeping `FLUX`, `DALL-E 3`, `flickr30k_test`, and `tiny_genimage_val` **100% unseen**, a strictly disjoint train pool was assembled via [`scripts/acquire_v3_1_train_pool.py`](../scripts/acquire_v3_1_train_pool.py) with SHA-256 filtering against ALL `Hemg` and `v3_1_external_benchmark` hashes (`1` overlapping image detected and excluded):

| Source Dataset | Shard / Split | License | Used in `exp31E`/`exp31F` | Role per Epoch |
| :--- | :--- | :--- | ---: | :--- |
| **`hezarai/flickr30k-fa`** | `train-00000-of-00007.parquet` (`493 MB`) | Apache-2.0 | `4,163` Real | `1,800` Real/epoch |
| **`TheKernel01/Tiny-GenImage`** | `train-00000-of-00014.parquet` (`477 MB`) | CC-BY-NC-SA-4.0 | `1,000` Real + `1,000` Fake (7 gens) | `800` Real + `1,600` Fake/epoch |
| **`Thermostatic/frontier-synthetic-images-2026`** | `recraft3-00000..00014` (`35 MB`) | CDLA-Permissive-2.0 | `108` `recraft3` (`WEBP`) | `300` Fake/epoch |
| **`Thermostatic/frontier-synthetic-images-2026`** | `Tongyi-MAI-Z-Image-Turbo.parquet` (`328 MB`) | Apache-2.0 | `250` `z-image-turbo` | `700` Fake/epoch |

*(Note: `Parveshiiii/AI-vs-Real` shard 0 [`4,000` Real, MIT] was downloaded and indexed cleanly, then omitted from training so all external training photos trace strictly to pre-AI Flickr30k or ImageNet Real.)*

**Format Debiasing Requirement**: Because `Tiny-GenImage` real images are JPEG and generated images are lossless PNG (while `Recraft-3` and `FLUX` are WEBP), `exp31E` and `exp31F` apply `JPEGCompressionSim(p=0.55, quality=(60, 96))` so encoding headers and container signatures cannot serve as classification shortcuts.
