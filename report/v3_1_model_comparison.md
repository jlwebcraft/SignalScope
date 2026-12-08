# SignalScope v3.1 — Multi-Model Evaluation & Cross-Generator Comparison Report

**Date**: December 8, 2026  
**Branch**: `feat/model-v3-1-improvements`  
**Evaluation Suite**: [`scripts/evaluate_v3_1_candidates.py`](../scripts/evaluate_v3_1_candidates.py)  
**Machine-Readable Results**: [`v3_1_full_evaluation.json`](../outputs/experiments/signalscope_v3_1/comparisons/v3_1_full_evaluation.json)  
**Comparison Chart**: [`v3_1_comparison_chart.png`](../outputs/experiments/signalscope_v3_1/comparisons/v3_1_comparison_chart.png)

---

## 1. Master Comparison (`v1` vs. `v2` vs. `v3 ExpB` vs. `v3.1 exp31F`)

*(All metrics at calibrated operating threshold `0.50`.)*

### A. In-Scope 3-Cohort Historical Benchmark (`eval_locked`, Balanced $N = 4,213$ & Full $N = 22,359$)

| Metric | `baseline_v1` (`224`) | `signalscope_v2` (`224`) | `v3 ExpB` (`288`) | **`v3.1 exp31F` (`288`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Calibration Temp ($T$)** | `0.9995` | `0.9986` | `1.6171` | **`0.9746`** |
| **Full In-Scope ROC-AUC** ($N=22,359$) | 0.9503 | 0.9421 | 0.9957 | **0.9969** |
| **Full In-Scope Macro-F1 / Acc** | 0.8548 / 85.69% | 0.8596 / 86.03% | 0.9722 / 97.23% | **0.9754 / 97.55%** |
| **Full In-Scope FPR / Spec** | 21.91% / 78.09% | **1.32% / 98.68%** | 2.74% / 97.26% | **2.20% / 97.80%** |
| **Full In-Scope ECE / Brier** | 0.1255 / 0.1306 | 0.1298 / 0.1333 | 0.0123 / 0.0222 | **0.0075 / 0.0183** |
| **Balanced In-Scope ROC-AUC** ($N=4,213$) | 0.8468 | 0.8434 | 0.9940 | **0.9955** |
| **Balanced In-Scope Macro-F1 / Acc** | 0.7265 / 73.08% | 0.7216 / 73.75% | 0.9682 / 96.82% | **0.9699 / 96.99%** |
| **Balanced In-Scope FPR / Spec** | 39.38% / 60.62% | **2.10% / 97.90%** | 2.62% / 97.38% | **2.24% / 97.76%** |
| **Balanced In-Scope ECE / Brier** | 0.2361 / 0.2449 | 0.2451 / 0.2486 | **0.0071** / 0.0250 | 0.0089 / **0.0228** |
| **Equal-Weight 3-Cohort Macro AUC** | — | — | 0.9837 | **0.9862** |

### B. Genuinely Independent External Benchmark ($N = 7,036$, Zero Overlap with `Hemg` or Training)

| Metric | `baseline_v1` | `signalscope_v2` | `v3 ExpB` | `exp31A` | `exp31C` | `exp31E` | **`v3.1 exp31F`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **External Real FPR** (`4,111` real photos) | 89.03% | 14.30% | 9.32% | 6.13% | 10.29% | 2.31% | **1.92%** |
| **External Real Specificity** (`4,111`) | 10.97% | 85.70% | 90.68% | 93.87% | 89.71% | 97.69% | **98.08%** |
| **`flickr30k_test` Real FPR** (`3,236` photos) | 90.05% | 15.57% | 9.05% | 6.03% | 10.26% | **0.56%** | **0.71%** |
| **`tiny_genimage/Real` FPR** (`875` photos) | 85.26% | 9.60% | 10.29% | 6.51% | 10.40% | 8.80% | **6.40%** |
| **Mean 9-Generator External AUC** | 0.7334 | 0.6544 | 0.7179 | 0.6899 | 0.6906 | **0.9626** | **0.9621** |
| **Mean 9-Generator Recall @ 0.50** | **93.86%** *(89% FPR)* | 39.77% | 33.40% | 26.33% | 35.75% | 69.29% | **73.93%** |
| **`tiny_genimage_val` Bal AUC / Acc** (`1,750`) | 0.7534 / 53.77% | 0.6635 / 60.06% | 0.6430 / 57.37% | 0.6448 / — | 0.6488 / 58.17% | 0.9049 / 80.29% | **0.9137 / 83.60%** |
| **Full External Combined AUC** (`7,036`) | — | — | — | — | — | — | **0.9650** |

---

## 2. Per-Cohort, Web Subcategory & Resolution Breakdown (`eval_locked`)

| Slice ($N$) | Metric | `signalscope_v2` | `v3 ExpB` | `exp31B` | **`v3.1 exp31F`** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`cifake_32x32`** ($16,258$) | AUC / FPR / Rec | **0.9998** / **1.27%** / **99.78%** | 0.9954 / 3.38% / 97.31% | 0.9971 / 5.01% / 99.03% | **0.9972 / 2.64% / 97.96%** |
| **`faces_256x256`** ($5,888$) | AUC / FPR / Rec | 0.5010 / 0.98% / 1.54% | **0.9979 / 0.91% / 97.20%** | 0.9972 / 1.15% / 95.73% | **0.9973 / 0.98% / 96.11%** |
| **`web_art_photos_hires`** ($213$) | AUC / FPR / Rec | 0.6052 / 15.00% / 27.43% | 0.9577 / 9.00% / 88.50% | **0.9756** / 6.00% / **93.81%** | **0.9642 / 5.00%** / 79.65% |
| `web / general_photos_editorial` ($166$) | AUC / FPR / Rec | 0.6280 / 13.75% / 30.23% | 0.9675 / 3.75% / 87.21% | **0.9907 / 2.50%** / 94.19% | **0.9756 / 2.50%** / 80.23% |
| `web / graphics_and_pngs` ($27$) | AUC / FPR / Rec | 0.5329 / 12.50% / 21.05% | **1.0000** / 25.00% / 100.0% | 0.9539 / 12.50% / 94.74% | 0.9342 / **12.50%** / 84.21% |
| `web / paintings_illustration` ($14$) | AUC / FPR / Rec | 0.5333 / 33.33% / 0.00% | **0.8444** / 44.44% / 80.00% | 0.8222 / 33.33% / 80.00% | 0.7556 / **22.22%** / 60.00% |
| *`composite_faces_600` (Manip Cohort, $304$)* | AUC / FPR / Rec | 0.4734 / 39.75% / 37.76% | 0.9081 *(trained)* / 17.39% | 0.5532 / **9.94%** / 10.49% | 0.5125 *(untrained)* / **13.66%** / 16.08% |

**Resolution Buckets (`in_scope`, `exp31F`)**:
- `<=32px` ($16,258$): AUC `0.9972`, FPR `2.64%`, Recall `97.96%` (vs `v2`: `0.9998`, `1.27%`)
- `33–256px` ($5,895$): AUC `0.9973`, FPR `0.98%`, Recall `96.12%` (vs `v2`: `0.5017`, `0.98%`, `1.63%`)
- `257–600px` ($35$): AUC `0.9891`, FPR `0.00%`, Recall `82.61%` (vs `v2`: `0.6739`, `25.00%`)
- `>600px` ($171$): AUC `0.9561`, FPR `5.68%`, Recall `77.11%` (vs `v2`: `0.5749`, `13.64%`; vs `v3`: `0.9526`, `10.23%`)

---

## 3. External Cross-Generator Breakdown (`v2` vs. `v3 ExpB` vs. `v3.1 exp31F`)

| Generator Family ($N$ Fake) | Training Exposure (`exp31F`) | `signalscope_v2` AUC / Rec | `v3 ExpB` AUC / Rec | **`v3.1 exp31F` AUC / Rec** |
| :--- | :---: | :---: | :---: | :---: |
| **`DALL-E 3`** (`1,014` JPEG) | **0% Zero-Shot Unseen** | 0.8787 / 74.26% | 0.9256 / 79.49% | **0.9793 / 82.25%** |
| **`FLUX`** (`1,036` WEBP) | **0% Zero-Shot Unseen** | 0.8844 / 75.68% | 0.7785 / 45.95% | **0.9546 / 67.95%** |
| **`BigGAN`** (`125` PNG) | Disjoint train shard | 0.4074 / 8.80% | 0.7994 / 28.80% | **0.9925 / 92.80%** |
| **`GLIDE`** (`125` PNG) | Disjoint train shard | 0.5499 / 26.40% | 0.8133 / 40.00% | **0.9875 / 89.60%** |
| **`Wukong`** (`125` PNG) | Disjoint train shard | 0.7193 / 41.60% | 0.7048 / 26.40% | **0.9735 / 84.80%** |
| **`VQDM`** (`125` PNG) | Disjoint train shard | 0.3813 / 7.20% | 0.6441 / 23.20% | **0.9711 / 64.80%** |
| **`SD15`** (`125` PNG) | Disjoint train shard | 0.7233 / 39.20% | 0.6768 / 27.20% | **0.9691 / 80.00%** |
| **`Midjourney`** (`125` PNG) | Disjoint train shard | 0.8386 / 68.00% | 0.5698 / 16.80% | **0.9579 / 63.20%** |
| **`ADM`** (`125` PNG) | Disjoint train shard | 0.5065 / 16.80% | 0.5485 / 12.80% | **0.8738 / 40.00%** |
| **9-Generator Mean** | — | **0.6544 / 39.77%** | **0.7179 / 33.40%** | **0.9621 / 73.93%** |
