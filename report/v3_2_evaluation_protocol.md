# SignalScope v3.2 — Independent Evaluation Protocol & Promotion Gates

**Phase**: V3.2 Verification, Calibration & Release Readiness Protocol  
**Date**: December 8, 2026  
**Branch**: `feat/v3-2-domain-balanced-training`  

---

## 1. Three-Tier Evaluation Hierarchy (Zero Leakage Architecture)

To guarantee that V3.2 cannot overfit to validation benchmarks, evaluation splits are separated into **three strictly isolated tiers**:

| Tier | Partition & Storage Path | Sample Scope | Role During V3.2 | Access Rules |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1** | **V3.2 Internal Validation** (`outputs/experiments/signalscope_v3_2/manifests/v3_2_internal_val.parquet`) | Disjoint prompt-grouped validation split (~`4,000` samples, balanced `50/50` across Categories 1–10) | Early stopping, LR scheduling, epoch selection, **post-hoc temperature scaling calibration ($T$)** | Tunable only during training & calibration |
| **Tier 2** | **Frozen V3.1 Independent Holdout Anchor** (`outputs/experiments/signalscope_v3_1/manifests/v3_1_independent_holdout.parquet`, **`3,676` images**) | `COCO val2017` (`1,200` R), `Rijksmuseum` (`396` R), `InfoVQA` (`498` R), `ChartQAPro` (`600` R), `ScreenSpot` (`205` R), `Qwen-Image-2512` (`244` F), `FLUX.2-klein-4B` (`239` F), `Sana-Sprint-1.6B` (`232` F), `Rapidata 57-model` (`62` F) | **Head-to-head longitudinal regression check** against `signalscope-v2` and `exp31F` | **STRICTLY READ-ONLY**: Zero training images from these sources (`Qwen-Image-2512`, `FLUX.2-klein-4B`, `Sana-Sprint-1.6B`, `COCO val2017`, `ChartQAPro`, `InfoVQA`, `ScreenSpot`, `Rijksmuseum`) may enter V3.2 training |
| **Tier 3** | **New V3.2 10-Category Independent Holdout** (`v3_2_domain_holdout.parquet`, **`~4,800` images**) | Newly acquired unseen real & AI sources covering **all 10 taxonomy categories** (including `Maps` [Cat 8], `Digital Logos/Graphics` [Cat 10], unseen AI Charts/UI/Infographics/Diagrams/Maps, plus unseen camera/art photos) | **Final blind release-readiness gate** executed **once** on the frozen winning candidate + baselines (`v2`, `exp31F`) | Evaluated once post-freeze at fixed threshold `0.50`; threshold is **never tuned on Tier 2 or Tier 3** |

### Anti-Leakage Enforcement (`SHA-256` + `dHash <= 4`)
Before freezing Tier 3 or launching any V3.2 training run:
1. Build a global hash ledger combining `Hemg`, `v3_1_external_train_pool`, `v3_1_external_benchmark`, `v3_1_independent_holdout`, `SignalScope-data/version-2`, and all `v3_2` curated shards.
2. Assert exact `SHA-256` intersection `== 0` and 5-band 64-bit `dHash` (`Hamming <= 4`) intersection `== 0` between `v3_2_train` and `(Tier 1 ∪ Tier 2 ∪ Tier 3)`.
3. Enforce prompt-hash grouping (`prompt_sha256` / `group_id`) for every multi-render prompt dataset so no prompt ever straddles train and Tier 1/3.

---

## 2. Design of the New Tier 3 10-Category Holdout (~`4,800` Images)

A critical blind spot in `v3_1_independent_holdout` (`3,676`) was that **all `1,303` Charts/Infographics/UI examples were `label = 0` (Real)** and Categories 8 (`Maps`) and 10 (`Logos/Graphics`) were absent, allowing a model to theoretically game non-photo benchmarks by always predicting `Real` for graphics. Tier 3 eliminates that loophole by pairing **both Authentic (`250–300`) and AI-Generated (`180–250`) samples inside every category**:

| Cat | Domain (`~480`/cat target) | Disjoint Unseen Authentic Source (`label = 0`) | Disjoint Unseen AI Source (`label = 1`) |
| :-: | :--- | :--- | :--- |
| **1** | `natural_photography` | Disjoint Wikimedia PD/CC0 camera upload subset (hashed vs OpenImages/pxhere/COCO) + unseen `NASA` mission photography (`300`) | Held-out `Sana-Sprint` / `FLUX.2-klein` / unseen `SD-3.5-Large` / `Imagen` frontier probes (`200`) |
| **2** | `portraits_and_faces` | Disjoint verified human portraits (`OpenImages` test shard `CC-BY-2.0` unseen splits) (`250`) | Unseen frontier AI portraits (`FLUX.2-klein`, `Qwen-Image-2512`, `Rapidata` non-train gens) (`200`) |
| **3** | `paintings_and_traditional_art` | Unseen `NGA Open Data CC0` / disjoint `Rijksmuseum` paintings (`250`) | Unseen AI painting prompts (`Sana`, `FLUX.2`, `SD3.5`) (`200`) |
| **4** | `digital_illustrations_and_concept_art` | Unseen `OpenGameArt-CC0` pre-2022 archive split (held-out author/date slice) (`250`) | Unseen AI concept art & illustrations (`200`) |
| **5** | `infographics_and_posters` | Held-out unseen `InfoVQA` / `CoSyn` unseen validation documents (`250`) | Unseen AI infographics/posters (`Qwen-Image-2512`, `FLUX.2`) (`200`) |
| **6** | `charts_and_statistical_graphs` | Held-out `ChartQAPro` unseen slice + novel external R/`ggplot2` rendered benchmarks (`250`) | Unseen AI charts/plots generated via held-out generators/prompts (`200`) |
| **7** | `diagrams_and_technical_schemas` | Held-out `pixmo-docs` validation + disjoint `TikZ`/engineering schemas (`250`) | Unseen AI technical diagrams/circuits (`200`) |
| **8** | `maps_and_geospatial_visuals` | Unseen `USGS National Map` topo sheets / unseen `Sentinel-2` scenes / unseen `Natural Earth` projections (`250`) | Unseen AI generated cartography/aerial maps (`200`) |
| **9** | `ui_screenshots` | Held-out real UI benchmarks (`OS-Copilot/ScreenSpot-v2` verified non-overlapping with `ScreenSpot-v1`) (`250`) | Unseen AI UI/UX/app mockups (`FLUX.2`, `Qwen-Image-2512`) (`200`) |
| **10** | `digital_graphics_logos_typography` | Real FOSS SVG/logo packs rendered cleanly (`Simple Icons CC0` / `Wikidata` PD crests) (`250`) | Unseen AI logo & flat-vector graphics (`200`) |

---

## 3. Format, Resolution & Confounder Control Protocol

Adapted directly from [`scripts/audit_v3_1_source_bias.py`](file:///C:/Programming/SignalScope/scripts/audit_v3_1_source_bias.py), every candidate must pass **invariance controls** on identical decoded pixels before promotion:

1. **Matched `JPEG Q=90` Control** (all categories converted identically to JPEG Q=90 before inference).
2. **Matched `JPEG Q=60` Heavy Compression Control** (verifying social-media resilience across both photos and screenshots/charts).
3. **Matched `PNG Lossless` Control** (verifying natural photos encoded as lossless PNG do not spike AI FPR).
4. **Matched `WEBP Q=85` Control** (modern web delivery parity).
5. **Matched `512px JPEG Q=90` Resolution-Normalized Control** (verifying no resolution-magnitude shortcut).
6. **Degradation Robustness Suite (`6` transforms)**: Evaluating stability score, mean $|\Delta p|$, and prediction flip rate across `JPEG Q95`, `JPEG Q85`, `JPEG Q70`, `Resize 0.7× Down/Up`, `Screenshot Simulation`, and `90% Center Crop`.

---

## 4. Mandatory Evaluation Metrics & Uncertainty Accounting

All primary metrics are computed with **frozen calibrated temperature ($T$)** fitted exclusively on **Tier 1 (`v3_2_internal_val`)**, using SignalScope's fixed production decision boundaries:
- **Decision Threshold**: `p >= 0.50` (`likely_ai_generated`)
- **Uncertainty Corridor**: `0.40 <= p <= 0.60` (`uncertain`, `uncertainty_band = 0.10`)

Reported per-model metrics with **95% Stratified Bootstrap Confidence Intervals ($B = 1,000$ replicates)**:
1. **Overall ROC-AUC** & **Macro-Category ROC-AUC** (mean of within-category ROC-AUCs across Categories 1–10 on Tier 3 so abundant photo splits cannot mask UI/chart collapse).
2. **PR-AUC (Average Precision)**.
3. **Macro-F1**, **Balanced Accuracy**, and **Overall Accuracy** at `threshold = 0.50`.
4. **Overall FPR** AND **Worst-Case (Max) Per-Category FPR** across Categories 1–10.
5. **Within-Category Authentic Specificity & Recall (`Cat 1–10`)**.
6. **Per-Unseen-Generator Recall & AUC vs Natural Real** (`Qwen-Image-2512`, `FLUX.2-klein-4B`, `Sana-Sprint-1.6B`, pooled `Rapidata 57-model`).
7. **Expected Calibration Error (ECE, 15 bins)** & **Brier Score**.
8. **Uncertainty Corridor Coverage %** and **Selective Accuracy Excluding `uncertain`**.
9. **Max $|\Delta\text{AUC}|$ & Max $|\Delta p|$ Under Matched-Format Controls**.
10. **Degradation Stability Score & Flip Rate**.

---

## 5. Predefined Acceptance & Promotion Criteria (Release Gates)

To qualify for replacing `signalscope-v2` in future commercial deployment, a V3.2 candidate **MUST outperform BOTH `signalscope-v2` AND `exp31F` simultaneously** and satisfy every hard threshold below on **Tier 2 (`v3_1_independent_holdout`)** and **Tier 3 (`v3_2_domain_holdout`)** at `threshold = 0.50`:

| Gate ID | Evaluation Slice | Metric | `v2` Baseline | `exp31F` Baseline | Mandatory V3.2 Pass Threshold |
| :-: | :--- | :--- | :---: | :---: | :--- |
| **G1** | **Tier 2 Overall (`3,676`)** | **ROC-AUC** | `0.6947` | `0.6509` | **`>= 0.8500`** |
| **G2** | **Tier 2 Overall (`3,676`)** | **Overall FPR @ 0.50** | `8.45%` | `40.46%` | **`<= 6.00%`** *(strictly better than V2!)* |
| **G3** | **Tier 2 `ScreenSpot` (`205`)** | **UI Screenshot FPR** | `0.00%` | `95.12%` | **`<= 5.00%`** |
| **G4** | **Tier 2 `ChartQAPro` (`600`)** | **Chart FPR** | `0.17%` | `82.33%` | **`<= 5.00%`** |
| **G5** | **Tier 2 `InfoVQA` (`498`)** | **Infographic FPR** | `3.61%` | `84.14%` | **`<= 7.00%`** |
| **G6** | **Tier 2 `COCO val2017` (`1,200`)** | **Natural Photo FPR** | `11.58%` | `2.58%` | **`<= 4.00%`** *(retains V3.1 photo precision!)* |
| **G7** | **Tier 2 `Rijksmuseum` (`396`)** | **Paintings FPR** | `21.97%` | `8.59%` | **`<= 8.00%`** |
| **G8** | **Tier 2 `COCO` vs `Unseen AI`** | **Photo-vs-AI ROC-AUC** | `0.7019` *(JPEG90)* | `0.9193` *(JPEG90)* | **`>= 0.9100`** *(no photo discrimination regression!)* |
| **G9** | **Tier 2 `unseen_modern_ai` (`777`)** | **Recall @ 0.50** | `40.03%` | `56.50%` | **`>= 62.00%`** *(specifically improving `Qwen-Image-2512` `>= 45%`!)* |
| **G10** | **Tier 2 Overall (`3,676`)** | **Calibrated ECE** | `0.1177` | `0.3085` | **`<= 0.0800`** |
| **G11** | **Tier 3 Macro-Category (All 10)** | **Macro-Category ROC-AUC & Max-Category FPR** | *N/A* | *N/A* | **Macro AUC `>= 0.8800`** & **No category > `8.0%` FPR** |
| **G12** | **Format Intervention Controls** | **$|\text{AUC}_{\text{native}} - \text{AUC}_{\text{JPEG90}}|$** | `—` | `0.0144` *(Holdout vs JPEG90)* | **`<= 0.0250`** across all categories |
| **G13** | **Production Compatibility** | **Engine, XAI, CPU API, Tests** | Pass | Pass | Full pass on `tests/test_inference.py`, `tests/test_api.py`, `Grad-CAM`, `2D FFT`, CPU latency check |

> **Governance Rule**: If any candidate fails G2–G5 (false positives on UI/Charts/Infographics) OR G6–G9 (regression on Natural Photos / Unseen AI Recall), **do not promote**; inspect per-category failure attribution first.
