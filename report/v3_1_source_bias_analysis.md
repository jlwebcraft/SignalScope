# SignalScope v3.1 — Format, Resolution & Source Bias Analysis Report

**Audit Date**: December 8, 2026  
**Audit Branch**: `feat/v3-1-independent-validation`  
**Control Suite Script**: [`scripts/audit_v3_1_source_bias.py`](../scripts/audit_v3_1_source_bias.py)  
**Machine-Readable Results**: [`v3_1_source_bias_audit.json`](../outputs/experiments/signalscope_v3_1/audit/v3_1_source_bias_audit.json) | [`v3_1_independent_evaluation.json`](../outputs/experiments/signalscope_v3_1/comparisons/v3_1_independent_evaluation.json)

---

## 1. Identified Confounding Variables Across Datasets

Auditing container formats, resolutions, and origins across both the dev external benchmark (`7,036`) and independent holdout (`3,676`) confirmed clear acquisition differences:
1. **`Tiny-GenImage`**: `100%` of ImageNet real images are `JPEG`, whereas `100%` of generated images are lossless `PNG`.
2. **`Flickr30k` vs. `Rapidata` (`FLUX`/`DALL-E 3`)**: `Flickr30k` images are `JPEG` $\le 500\text{px}$; `dalle-3` images are `1024×1024` `JPEG`; `flux` images are `1024×1024` `WEBP`.
3. **Independent Holdout (`v3_1_independent_holdout`)**: Authentic `COCO val2017`, `Rijksmuseum`, `InfoVQA`, and `ChartQAPro` are `100% JPEG`; `ScreenSpot` screenshots are `100% PNG`; `Qwen-Image-2512`, `FLUX.2-klein-4B`, and `Sana-Sprint-1.6B` are `PNG`; `Rapidata 57-model` spans `WEBP` (`50`), `JPEG` (`7`), and `PNG` (`5`).

---

## 2. Format & Resolution Intervention Controls (Identical Image Pixels)

To verify whether models cheat on format headers, compression artifacts, or image dimensions rather than generative visual features, every image inside `Tiny-GenImage` (`400` Real / `400` AI), `Flickr vs Rapidata` (`500` Real / `250` FLUX / `250` DALL-E 3), and `COCO vs Unseen AI` (`800` Real / `777` AI) was re-encoded identically prior to model transforms:

### A. Dev Benchmark Format & Resolution Controls (`exp31F_diverse_refined_288`)

| Subset & Intervention | `signalscope_v2` AUC / FPR / Rec | `v3 ExpB` AUC / FPR / Rec | **`v3.1 exp31F` AUC / FPR / Rec** | `exp31F` $|\Delta p|$ vs Native |
| :--- | :---: | :---: | :---: | :---: |
| **`Tiny-GenImage` Native (`JPEG` vs `PNG`)** | 0.6740 / 9.25% / 31.00% | 0.6529 / 9.50% / 26.50% | **0.9182 / 5.75% / 73.50%** | `0.0000` |
| `Matched JPEG Q=90` *(all `JPEG`)* | 0.6867 / 6.50% / 27.00% | 0.6724 / 10.75% / 26.75% | **0.9084 / 6.25% / 70.50%** | `0.0236` |
| `Matched JPEG Q=75` | 0.6981 / 5.50% / 26.00% | 0.6830 / 11.75% / 28.75% | **0.9076 / 5.75% / 71.25%** | `0.0334` |
| `Matched PNG Lossless` | 0.6740 / 9.25% / 31.00% | 0.6529 / 9.50% / 26.50% | **0.9182 / 5.75% / 73.50%** | `0.0000` |
| `Matched WEBP Q=90` | 0.6899 / 5.75% / 26.75% | 0.6648 / 11.00% / 26.75% | **0.9111 / 6.25% / 71.50%** | `0.0211` |
| `Matched 384px + JPEG Q=90` | 0.7003 / 5.50% / 26.25% | 0.6359 / 11.00% / 24.00% | **0.8980 / 7.00% / 70.25%** | `0.0372` |
| **`Flickr vs Rapidata` Native** | 0.8692 / 16.40% / 73.80% | 0.8437 / 10.00% / 57.20% | **0.9730 / 0.60% / 69.20%** | `0.0000` |
| `Matched JPEG Q=90` | 0.8865 / 12.40% / 72.00% | 0.8340 / 11.40% / 57.00% | **0.9700 / 0.60% / 68.60%** | `0.0067` |
| `Matched 512px + JPEG Q=90` | 0.8825 / 11.00% / 69.40% | 0.8394 / 10.80% / 58.00% | **0.9649 / 1.00% / 68.40%** | `0.0133` |

### B. Independent Holdout Matched-Format Controls (`COCO 800` vs `Unseen Modern AI 777`)

| Control Condition (`N=1,577`) | `signalscope_v2` AUC / FPR / Rec | `v3 ExpB` AUC / FPR / Rec | **`v3.1 exp31F` AUC / FPR / Rec** |
| :--- | :---: | :---: | :---: |
| **Matched `JPEG Q=90`** | 0.7019 / 8.38% / 36.68% | 0.7424 / 8.25% / 41.31% | **0.9193 / 2.75% / 54.95%** |
| **Matched `PNG Lossless`** | 0.6835 / 11.00% / 40.03% | — | **0.9249 / 2.38% / 56.50%** |
| **Matched `512px + JPEG Q=90`** | 0.6984 / 7.62% / 32.30% | — | **0.9078 / 4.25% / 56.50%** |

---

## 3. Resolution & Native Format Breakdown on Full Independent Holdout (`3,676`)

- **`JPEG` (`2,701` rows: COCO + Rijksmuseum + InfoVQA + ChartQAPro real, `7` AI)**: `exp31F` AUC = `0.8916`, overall JPEG FPR = `36.30%` (driven specifically by InfoVQA `84.14%` and ChartQAPro `82.33%`, NOT COCO `2.58%`!).
- **`PNG` (`924` rows: `205` ScreenSpot real UI + `719` unseen PNG AI)**: `exp31F` `PNG` AUC collapses to **`0.1907`** because `ScreenSpot` real UI screenshots suffer **`95.12%` FPR** (`mean_p = 0.9069`) vs `52.99%` recall on unseen AI PNGs! (For `signalscope_v2`, `ScreenSpot` FPR is **`0.00%`**, giving `PNG` AUC `0.7810`).
- **Resolution Buckets (`exp31F` on full holdout)**:
  - `<=512px` (`235` real): FPR `11.91%`
  - `513–1024px` (`1,808`): AUC `0.7760`, FPR `25.27%`, Recall `61.46%`
  - `>1024px` (`1,633`): AUC `0.4335`, FPR **`69.75%`** (contains high-res `ChartQAPro`, `InfoVQA`, and `ScreenSpot` documents/UI!).

---

## 4. Key Conclusions

1. **No Format/Container Shortcut on Photographs vs. AI**: Thanks to `JPEGCompressionSim(p=0.55)` during `exp31F` training, unifying `Tiny-GenImage`, `Flickr vs Rapidata`, and `COCO vs Unseen AI` to identical `JPEG Q=90` or `512px + JPEG Q=90` changes `ROC-AUC` by only **`0.003–0.020`** and probability by **`0.0067–0.0236`**.
2. **Severe Content-Domain Shortcut (`Synthetic-Looking Graphics != AI`)**: Both `v3 ExpB` and `v3.1 exp31F` conflate **clean non-photographic digital rendering** (flat fills, vector lines, crisp fonts, computer UI widgets) with generative AI imagery (`82%–95%` FPR on authentic charts, infographics, and UI screenshots). This is a **visual domain bias**, not a PNG header bias, proven by InfoVQA and ChartQAPro still failing at `82%–84%` FPR even when encoded as `JPEG`.
