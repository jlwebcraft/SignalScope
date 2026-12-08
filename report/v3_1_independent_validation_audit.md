# SignalScope v3.1 — Independent Validation & Audit Report

**Audit Date**: December 8, 2026  
**Audit Branch**: `feat/v3-1-independent-validation` (branched cleanly from verified `origin/main` merge commit `a0555e0`)  
**Frozen Candidate**: `exp31F_diverse_refined_288` (`signalscope-v3.1-candidate`, `288×288`, `T=0.974612`, `111,358,260` bytes, SHA-256: `bfc66c52e527bec8a26d30d6d14d17350bbb6944a8f678b52574a66aa7e43736`)  
**Production Baseline**: `signalscope-v2` (`224×224`, `T=0.9986`, SHA-256: `47f6b2a19d6113d25028b1434d5c830a4521830621a44f76af43acd6be55178d`) — **LIVE & UNCHANGED**  
**Leakage & Evaluation Artifacts**: [`v3_1_leakage_audit.json`](../outputs/experiments/signalscope_v3_1/audit/v3_1_leakage_audit.json) | [`v3_1_independent_evaluation.json`](../outputs/experiments/signalscope_v3_1/comparisons/v3_1_independent_evaluation.json)

---

## 1. Benchmark Classification & Reclassification (Phase 2)

| Prior Artifact / Dataset | Audit Reclassification | Overlap / Independence Status |
| :--- | :--- | :--- |
| `eval_locked` (`Hemg`, `22,663`) | **DEVELOPMENT / VALIDATION BENCHMARK** | Repeatedly evaluated across v3 & v3.1 development. Same source corpus (`Hemg`) as training. |
| `flickr30k_test` (`3,236` real) | **DEVELOPMENT BENCHMARK (Image-Disjoint Only)** | Disjoint test split of `hezarai/flickr30k-fa`, **not source-disjoint**: `exp31E`/`exp31F` trained on `flickr30k_train` (`4,163` images from the same Flickr30k pool). |
| `tiny_genimage_val` (`875` Real / `875` AI) | **DEVELOPMENT BENCHMARK (Image-Disjoint Only)** | Disjoint val shard of `TheKernel01/Tiny-GenImage`, **not source/generator-disjoint**: `exp31E`/`exp31F` trained on `tiny_genimage_train` (ImageNet Real + the same 7 generator families: `ADM`, `BigGAN`, `GLIDE`, `Midjourney`, `SD15`, `VQDM`, `Wukong`). |
| `rapidata_modern_gen` (`1,014` `dalle-3`, `1,036` `flux`) | **DEVELOPMENT BENCHMARK (Zero-Shot Generator Families)** | Zero-shot generator families (`flux` unused in train; `dalle-3` unused externally aside from 2 web filenames in `Hemg`), evaluated multiple times during dev; `label=1` only (`no` matched real photos inside Rapidata). |
| **`v3_1_independent_holdout.parquet` (`3,676`)** | **GENUINELY INDEPENDENT HOLDOUT** | Newly acquired untouched sources; verified zero SHA-256 and zero dHash ($\le 4$) overlap against `164,922` unique SHA-256 / `166,267` dHashes across `Hemg`, trained external data, and dev benchmark. |

---

## 2. Independent Holdout Composition & Cross-Dataset Leakage Audit (`3,676` Images)

- **Prior Index Audited**: `164,922` unique SHA-256 hashes & `166,267` 64-bit dHashes across `Hemg` (`v3_full_index.parquet`), used `external_train` (`flickr30k_train`, `tiny_genimage_train`, `thermostatic_recraft3`, `thermostatic_zimage`), and `dev_benchmark`.
- **Critical Leakage Finding**: An initial check indexing unused `parvesh_ai_vs_real` revealed `414 / 500` exact `dHash=0` collisions against `COCO val2017` (demonstrating `Parveshiiii/AI-vs-Real` was derived from COCO `val2017`). Verified `0 / 500` exact matches against every dataset actually used to train `exp31F`. `parvesh_ai_vs_real` was never sampled during `v1`, `v2`, `v3`, or `v3.1` training.
- **Exclusions Applied (`scripts/acquire_v3_1_independent_eval.py`)**: Excluded `2,000` exact SHA-256 overlaps (`rapidata_coherence` matching dev `rapidata_modern_gen`), `1,211` internal prompt-pair duplicates, and every candidate with 64-bit dHash distance $\le 4$ to any prior image.

| Holdout Category / Source | `N` | Label | Source License / Origin |
| :--- | ---: | :---: | :--- |
| `authentic_photo` (`detection-datasets/coco`, `val2017`) | 1,200 | Real (`0`) | Pre-2014 COCO camera photos |
| `paintings_and_art` (`thers2m/rijksmuseum_painting_dataset` test) | 396 | Real (`0`) | Authentic museum paintings |
| `infographics_and_diagrams` (`vidore/infovqa_test_subsampled_beir`) | 498 | Real (`0`) | Authentic web infographics |
| `charts_and_diagrams` (`ahmed-masry/ChartQAPro` test) | 600 | Real (`0`) | MIT wrapper; authentic charts & plots |
| `ui_screenshots` (`bevaya/ScreenSpot` test-0) | 205 | Real (`0`) | Apache-2.0 wrapper; real GUI screenshots |
| `unseen_modern_ai` (`Qwen-Image-2512`, `FLUX.2-klein-4B`, `Sana-Sprint-1.6B`, `Rapidata 57-model`) | 777 | Fake (`1`) | `Apache-2.0` (`715`) + `CC-BY-4.0` (`62`: Imagen-4, GPT-Image-2.x, Seedream 5.x, Ideogram 4.x, SD 3.5 Large, etc.) |

---

## 3. Predefined Independent Evaluation Results (`threshold = 0.50`, Frozen Calibrated Models)

### A. Overall & Pure Photo-vs-AI Performance (`95%` Bootstrap CIs)

| Evaluation Slice | Metric | `signalscope_v2` (`224`, `T=0.9986`) | `v3 ExpB` (`288`, `T=1.6171`) | **`v3.1 exp31F` (`288`, `T=0.9746`)** |
| :--- | :--- | :---: | :---: | :---: |
| **Full Independent Holdout** ($N=3,676$: `2,899R / 777F`) | **ROC-AUC** `[95% CI]` | **0.6947** `[0.6709, 0.7187]` | 0.5086 `[0.4847, 0.5314]` | 0.6509 `[0.6317, 0.6686]` |
| | PR-AUC / Macro-F1 / Acc | **0.5000 / 0.6742 / 80.66%** | 0.2273 / 0.4682 / 53.84% | 0.2909 / 0.5315 / 58.90% |
| | FPR / Specificity | **8.45%** / **91.55%** | 42.84% / 57.16% | 40.46% / 59.54% |
| | Recall / Precision | 40.03% / **55.94%** | 41.44% / 20.59% | **56.50%** / 27.23% |
| | ECE / Brier Score | **0.1177 / 0.1616** | 0.3104 / 0.3539 | 0.3085 / 0.3275 |
| **Native JPEG Photos (`COCO`) vs Non-PNG/All Unseen** ($1,506$) | ROC-AUC / PR-AUC | 0.4257 / 0.1845 | 0.7482 / 0.5010 | **0.9049** / **0.7566** |
| **Matched `JPEG Q=90` `COCO` vs ALL `777` Unseen AI** ($1,577$) | **ROC-AUC** `[95% CI]` | 0.7019 `[0.6740, 0.7274]` | 0.7424 `[0.7171, 0.7656]` | **0.9193** `[0.9052, 0.9336]` |
| | Macro-F1 / Acc | 0.6144 / 64.55% | 0.6446 / 66.90% | **0.7518 / 76.41%** |
| | FPR / Precision / Recall | 8.38% / 80.97% / 36.68% | 8.25% / 82.95% / 41.31% | **2.75% / 95.10% / 54.95%** |

### B. Category-by-Category Breakdown (`threshold = 0.50`)

| Authentic / Generative Category ($N$) | `signalscope_v2` | `v3 ExpB` | **`v3.1 exp31F`** | Diagnostic Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **`authentic_photo` (`COCO`, `1,200`)** FPR | 11.58% (`mean_p=0.1499`) | 7.25% (`0.1419`) | **2.58%** `[1.75%, 3.50%]` (`0.0535`) | **Strong**: 4.5× lower photo FP rate than `v2` |
| **`coco_val2017` Heavy `JPEG Q=60` (`1,200`)** FPR | 6.42% (`0.0918`) | 8.92% (`0.1631`) | **2.67%** `[1.75%, 3.58%]` (`0.0526`) | Stable under heavy JPEG lossy compression |
| **`paintings_and_art` (`Rijksmuseum`, `396`)** FPR | 21.97% (`0.2584`) | 29.04% (`0.3247`) | **8.59%** `[5.81%, 11.36%]` (`0.1361`) | **Strong gain**: 2.6×–3.4× lower painting FP rate |
| **`infographics_and_diagrams` (`InfoVQA`, `498`)** FPR | **3.61%** (`0.0874`) | 66.67% (`0.6383`) | **84.14%** `[80.92%, 87.35%]` (`0.7651`) | **CATASTROPHIC REGRESSION** (`419/498` FPs) |
| **`charts_and_diagrams` (`ChartQAPro`, `600`)** FPR | **0.17%** (`0.0312`) | 86.83% (`0.7872`) | **82.33%** `[79.17%, 85.17%]` (`0.7692`) | **CATASTROPHIC REGRESSION** (`494/600` FPs) |
| **`ui_screenshots` (`ScreenSpot`, `205`)** FPR | **0.00%** (`0.0275`) | 91.22% (`0.8412`) | **95.12%** `[92.20%, 97.56%]` (`0.9069`) | **CATASTROPHIC REGRESSION** (`195/205` FPs) |
| **`unseen_modern_ai` (`777`)** Recall @ 0.50 | 40.03% (`0.4059`) | 41.44% (`0.4327`) | **56.50%** `[53.02%, 59.97%]` (`0.5642`) | Improved vs `v2`/`v3`, yet 43.5% FN miss rate |

### C. Per-Unseen Generator Performance (vs. `COCO val2017` Real Photos)

| Unseen Generator ($N$) | `signalscope_v2` AUC / Rec | `v3 ExpB` AUC / Rec | **`v3.1 exp31F` AUC / Rec / `mean_p`** |
| :--- | :---: | :---: | :---: |
| `FLUX.2-klein-4B` (`239`) | 0.7741 / 46.03% | 0.7153 / 34.31% | **0.9432 / 66.53% / `0.6464`** |
| `Sana-Sprint-1.6B` (`232`) | 0.9101 / **74.14%** | 0.7856 / 45.26% | **0.9310 / 58.62% / `0.5791`** |
| `Qwen-Image-2512` (`244`) | 0.3415 / 2.87% | 0.6948 / 33.20% | **0.8817 / 33.61% / `0.3768`** |
| **Unseen 3-Generator Mean** | 0.6752 / 41.01% | 0.7319 / 37.59% | **0.9186 / 52.92%** |

---

## 4. Operating-Point Tradeoff Audit (Phase 9, Measured Strictly on Dev Benchmark)

Keeping `v3_1_independent_holdout` untouched at fixed `0.50` (`T=0.974612`), sweeping thresholds on the `7,036`-image dev benchmark demonstrates that `0.50` sits in a conservative precision-heavy region:
- `th = 0.50`: `Acc = 87.11%`, `F1 = 0.8605`, `Precision = 96.37%`, `Recall = 71.69%`, `FPR = 1.92%` (`Flickr 0.71%`, `TinyReal 6.40%`), `mean 9-gen recall = 72.71%`.
- `th = 0.40`: `Acc = 88.29%`, `F1 = 0.8745`, `Precision = 95.89%`, `Recall = 75.04%`, `FPR = 2.29%` (`Flickr 0.90%`, `TinyReal 7.43%`), `mean 9-gen recall = 75.49%`.
- `th = 0.30`: `Acc = 89.20%`, `F1 = 0.8853`, `Precision = 94.90%`, `Recall = 78.22%`, `FPR = 2.99%` (`Flickr 1.11%`, `TinyReal 9.94%`), `mean 9-gen recall = 78.44%`.

While `0.35–0.40` offers slight dev recall gains (`+3–5%`) at minimal photo-FPR cost, recalibrating thresholds cannot solve the `82%–95%` (`mean_p = 0.77–0.91`) non-photographic graphic/UI failure mode—which is a **training data domain gap** requiring authentic charts, infographics, and UI screenshots during training.

---

## 5. Production & Inference Check (Phase 10)

- **Production Active (`signalscope-v2`)**: Verified untouched live `https://signalscope-backend-780176122274.asia-south1.run.app/api/v1/info` (`model_version="signalscope-v2"`, `weights_sha256="47f6b2a19d6113d25028b1434d5c830a4521830621a44f76af43acd6be55178d"`) and `https://sih.deskcraft.online` (`HTTP/1.1 200 OK`).
- **Inference Compatibility & Regressions**: Dynamic `288×288` loading, `Grad-CAM`, `2D FFT`, `Stability`, `Metadata`, `tests/test_v3_1_pipeline.py`, `tests/test_inference.py`, and `tests/test_api.py` all pass.
