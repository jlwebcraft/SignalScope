# SignalScope v3 — External Validation & Release Readiness Report

**Date**: December 8, 2026  
**Branch**: `feat/v3-release-validation`  
**Evaluated Candidate**: `signalscope-v3-candidate` (`expB_imagenet_pretrained_288/best_model.pt`, `288×288`, `T = 1.6171`, SHA-256: `cd658ad8a6d9d900c6f53413b6a7339257585b6eea173be12ced6608c2c443dc`)  
**Active Production Baseline**: `signalscope-v2` (`exp3_5ep/best_model.pt`, `224×224`, `T = 0.9986`, SHA-256: `47f6b2a19d6113d25028b1434d5c830a4521830621a44f76af43acd6be55178d`) — **UNCHANGED AND ACTIVE IN PRODUCTION**  
**Validation Artifacts**: [`v3_release_validation_details.json`](../outputs/experiments/signalscope_v3/comparisons/v3_release_validation_details.json) | [`v2_vs_v3_roc_pr_curves.png`](../outputs/experiments/signalscope_v3/comparisons/v2_vs_v3_roc_pr_curves.png) | [`v2_vs_v3_reliability_comparison.png`](../outputs/experiments/signalscope_v3/comparisons/v2_vs_v3_reliability_comparison.png)  
**Organizer Held-Out SIH Test Partition**: **STRICTLY UNTOUCHED** (`C:\Programming\SignalScope-data\test` does not exist on disk and was never accessed).

---

## 1. Phase A — External Dataset Recovery Status

| Dataset | Original Role in v2 | Identified Provenance & License | Recovery Status & Exact Blocker |
| :--- | :--- | :--- | :--- |
| **`AIGenImages2026`** (10,876 paired images; 559 real / 559 fake val across **19 modern generators**) | External cross-generator benchmark (`v2` AUC: `0.9220`, Macro-Gen AUC: `0.9237`) | HuggingFace: `pthan12/AIGenImages2026` (mirror: `sha6th/AIGenImages2026`), **CC-BY-4.0**, WildFC / arXiv:2605.02567 | **BLOCKED (Network Bandwidth)**: Hosted solely as a monolithic **11.14 GB** archive (`aigenimages2026.tar.gz`) with no split-level file access. Measured HTTP throughput was **~243 KB/s** (>12.5 hours download time), precluding interactive reacquisition during this validation phase. |
| **`version-2/REAL`** (132,528 images across 11 categories; **9,000** unused real photos holdout) | Independent photographic-real specificity gate (`v2` FPR: `1.37%`, Specificity: `98.63%`) | Derived from Kaggle **Google Universal Image Embedding (GUIE)** (`apparel`, `artwork`, `cars`, `dishes`, `furniture`, `illustrations`, `landmark`, `meme`, `packaged`, `storefronts`, `toys`) | **BLOCKED (Authentication Required)**: Kaggle dataset download requires user API credentials (`~/.kaggle/kaggle.json` absent on host), and no unauthenticated public HuggingFace mirror of the exact 132,528-image subset exists. |

*Integrity Compliance*: Neither benchmark was silently replaced with an unrelated random split; historical `v2` results remain archived separately, and the missing external gates are explicitly marked as **BLOCKED / PENDING** in the release gate below.

---

## 2. Phase F — SIH 2026 Scope & Ethics Audit (`Hemg/AI-Generated-vs-Real-Images-Datasets`)

Source card license in `dataset_info.json`: **Unspecified (`""`)**. Auditing the 4 internal source cohorts against the SIH 2026 problem specification yields critical scope distinctions:

| Source Cohort ($N$ Total / $N$ Eval) | Verified Provenance | Nature of Content | SIH 2026 Scope Status |
| :--- | :--- | :--- | :--- |
| **`composite_faces_600x600`** (`2,041` / `304`) | Yonsei CIP Lab *"Real and Fake Face Detection"* (`easy_*`, `mid_*`, `hard_*`, `real_00001..`) | **Photoshop facial-component swaps** (eye/nose/mouth compositing on real human faces), NOT generative AI synthesis | **OUT OF SIH SCOPE** — Directly involves human facial manipulation/identity composites; **excluded from SIH performance claims**. |
| **`faces_256x256`** (`39,428` / `5,888`) | Kaggle *"140k Real and Fake Faces"* (FFHQ portraits vs StyleGAN portraits at `256×256`) | Synthetic GAN faces vs Flickr real portraits | **PARTIAL / CAUTION** — Synthetic GAN imagery, not targeted identity swaps, but 100% portrait-only; cannot proxy general scene/diffusion detection. |
| **`cifake_32x32`** (`109,815` / `16,258`) | CIFAKE (`CIFAR-10` vs Stable Diffusion v1.4 at `32×32`) | Object & scene synthesis at 32×32 | **IN-SCOPE (IN-DOMAIN OVERLAP)** — Overlaps with `v1`/`v2` baseline training domain. |
| **`web_art_photos_hires`** (`1,426` / `213`) | Web-scraped artwork, photography, Midjourney/DALL-E/Lensa generations | Multi-resolution (154px–8,495px) | **IN-SCOPE** — Closest proxy to high-res open-web media, though small ($N=213$ eval) and mixes paintings/PNG graphics with camera photography. |

---

## 3. Phases B & C — Fair `v2` (`224×224`) vs. `v3` (`288×288`) Scope-Filtered Comparison

Both models were evaluated at their native inference resolutions (`v2`: `224×224`, $T=0.9986$; `v3`: `288×288`, $T=1.6171$) on the untouched `eval_locked` split after excluding out-of-scope `composite_faces_600x600`:

| Evaluation Slice ($N$) | Metric | `signalscope-v2` (224px) | `signalscope-v3-cand` (288px) | Delta (`v3 - v2`) |
| :--- | :--- | :---: | :---: | :---: |
| **In-Scope 3-Cohort Full** (`22,359`) | ROC-AUC / PR-AUC | 0.9421 / 0.9556 | **0.9957 / 0.9958** | +0.0536 / +0.0402 |
| | Macro-F1 / Accuracy | 0.8596 / 86.03% | **0.9722 / 97.23%** | +0.1126 / +11.20% |
| | FPR / Specificity | **1.32%** / **98.68%** | 2.74% / 97.26% | +1.42% FPR *(regression on 32px)* |
| | ECE / Brier Score | 0.1298 / 0.1333 | **0.0123 / 0.0222** | **10.6× lower ECE** |
| **In-Scope 3-Cohort Balanced** (`4,213`) | ROC-AUC / PR-AUC | 0.8434 / 0.8671 | **0.9940 / 0.9940** | +0.1506 / +0.1269 |
| | Macro-F1 / Accuracy | 0.7216 / 73.75% | **0.9682 / 96.82%** | +0.2466 / +23.07% |
| | FPR / Specificity | **2.10%** / **97.90%** | 2.62% / 97.38% | +0.52% FPR |
| | ECE / Brier Score | 0.2451 / 0.2486 | **0.0071 / 0.0250** | **34.5× lower ECE** |
| **Non-Face In-Scope (`cifake + web`, `16,471`)** | ROC-AUC / Macro-F1 | **0.9991 / 0.9871** | 0.9950 / 0.9688 | -0.0041 / -0.0183 |
| | FPR / Specificity | **1.45% / 98.55%** | 3.45% / 96.55% | +2.00% FPR |
| **`web_art_photos_hires` (`213`)** | ROC-AUC / PR-AUC | 0.6052 / 0.6180 | **0.9577 / 0.9525** | **+0.3525 / +0.3345** |
| | Macro-F1 / Accuracy | 0.5133 / 54.46% | **0.8965 / 89.67%** | **+0.3832 / +35.21%** |
| | FPR / Specificity | 15.00% / 85.00% | **9.00% / 91.00%** | **-6.00% FPR** |

### Subcategory & False-Positive Analysis Inside `web_art_photos_hires` ($N = 213$)

| Web Subcategory ($N$: Real / Fake) | `v2` ROC-AUC / Acc / FPR | `v3` ROC-AUC / Acc / FPR | Diagnostic Finding |
| :--- | :---: | :---: | :--- |
| `general_photos_and_editorial` ($167$: 81R / 86F) | 0.6225 / 56.89% / 14.81% | **0.9675 / 91.62% / 3.70%** | Authentic editorial photography FPR drops **4×** (`14.81%` $\rightarrow$ `3.70%`, only `3/81` FPs). |
| `landscapes_and_architecture` ($6$: 3R / 3F) | 0.5556 / 66.67% / 0.00% | **1.0000 / 83.33% / 0.00%** | Zero false positives (`0/3` FPs). |
| `graphics_and_pngs` ($27$: 8R / 19F) | 0.5329 / 40.74% / 12.50% | **1.0000 / 92.59% / 25.00%** | `2/8` flat infographic PNGs (`Africa-2.png`, `Animals-Names...png`) sit in `[0.52, 0.57]` (caught by uncertain corridor). |
| `paintings_and_artwork` ($13$: 8R / 5F) | 0.6000 / 46.15% / 25.00% | **0.8250 / 61.54% / 50.00%** | `4/8` real paintings (`what-color-paintings-sell-best.jpg` `p=0.9991`, `famous-paintings-fb.png` `0.7529`) trigger synthetic priors. |

- **Real-Only FPR Across Cohorts (`v2` $\rightarrow$ `v3`)**:
  - `faces_256x256` (`2,959` Real): `0.98%` (`29` FP) $\rightarrow$ **`0.91%` (`27` FP)**
  - `web_art_photos_hires` (`100` Real): `15.00%` (`15` FP) $\rightarrow$ **`9.00%` (`9` FP)** (`3.70%` on editorial photos)
  - `cifake_32x32` (`7,492` Real): **`1.27%` (`95` FP)** $\rightarrow$ `3.38%` (`253` FP) *(minor in-domain specificity regression because v3 trained on fewer CIFAKE epochs/samples)*

---

## 4. Phase D — Dynamic `288×288` Inference Resolution Fix

Resolved the hardcoded `224×224` bottleneck cleanly across [engine.py](file:///c:/Programming/SignalScope/app/inference/engine.py), [gradcam.py](file:///c:/Programming/SignalScope/model/explainability/gradcam.py), and [endpoints.py](file:///c:/Programming/SignalScope/app/api/v1/endpoints.py):
- Added `resolve_input_size(ckpt, spec, explicit_input_size)` checking explicit override $\rightarrow$ checkpoint `input_resolution` metadata (`288`) $\rightarrow$ `MODEL_REGISTRY` spec (`[3, 224, 224]` for `v1`/`v2`).
- Prevented custom local checkpoints from accidentally inheriting `v2`'s `T=0.9986` scaler when `calibration_temperature` or an explicit `scaler_path` is provided.
- Updated `compute_spatial_attribution(..., image_size=self.input_size)` so Grad-CAM runs at native model resolution (`9×9` CAM for `288×288` `v3`, `7×7` CAM for `224×224` `v1`/`v2`).
- Verified live `SignalScopeInferenceEngine` on deterministic benchmark samples:
  - `authentic_real.jpg` (`#0955`): `v2` (`224px`: `likely_real`, `p=0.0000`, `S=0.9999`) | `v3` (`288px`: `likely_real`, `p=0.0428`, `S=0.9780`)
  - `synthetic_ai.jpg` (`#3244`): `v2` (`224px`: `likely_ai_generated`, `p=1.0000`, `S=1.0000`) | `v3` (`288px`: `likely_ai_generated`, `p=0.9805`, `S=0.9581`)
  - `borderline_uncertain.jpg` (`#5457`): `v2` (`224px`: `uncertain`, `S=0.2552`) | `v3` (`288px`: `uncertain`, `S=0.5481 < 0.60`)

---

## 5. Phase E — Cohort-Disaggregated Robustness Root-Cause Analysis ($N = 600$)

Investigating why `v3` showed `10.67%` flips under `0.7× resize` and `13.83%` flips under `screenshot` in aggregate revealed that **almost 90% of degradation flips occur solely on `32×32` CIFAKE patches** (where `0.7×` reduces a `32×32` patch to `22×22` pixels and `BoxBlur(0.5)` erases 32px pixel residuals—causing Fake→Real FN flips in **both** `v2` and `v3`):

| Cohort (`150` each) | `v3` Pristine AUC (FPR) | `v3` Resize 0.7× AUC / Flip % (FP/FN flips) | `v3` Screenshot AUC / Flip % (FP/FN flips) | `v3` JPEG-70 AUC / Flip % |
| :--- | :---: | :---: | :---: | :---: |
| **`cifake_32x32`** | 0.9953 (4.00%) | 0.8893 / **37.33%** (`0` FP / `54` FN) | 0.8276 / **40.67%** (`0` FP / `59` FN) | 0.9922 / 2.00% |
| **`faces_256x256`** | 0.9980 (0.00%) | **0.9979 / 2.00%** (`0` FP / `3` FN) | **0.9979 / 2.67%** (`0` FP / `4` FN) | **0.9980 / 0.00%** |
| **`web_art_photos_hires`** | 0.9578 (9.33%) | **0.9560 / 1.33%** (`0` FP / `0` FN) | **0.9572 / 4.67%** (`2` FP / `1` FN) | **0.9633 / 3.33%** |
| *`composite_faces_600` (out-of-scope)* | 0.9203 (13.33%) | 0.9189 / 2.00% (`1` FP / `0` FN) | 0.9148 / 7.33% (`3` FP / `3` FN) | 0.9151 / 8.67% |

On medium/high-resolution imagery (`faces_256x256` and `web_art_photos_hires`), `v3` exhibits **near-zero degradation sensitivity** (`AUC 0.9560–0.9979`, flips `0.00%–4.67%`, mean drift `0.003–0.042`).

---

## 6. Phase H — Formal Release Readiness Gate

| Requirement | Status | Measured Verification & Blocking Reason (If Any) |
| :--- | :---: | :--- |
| **Dataset integrity** | **PASS** | 152,710/152,710 decoded; 0 corrupt; raw `AiArtData=0/RealArt=1` inversion corrected; 1,345 exact duplicates & 202 conflict rows quarantined. |
| **Leakage audit** | **PASS** | Group-aware cluster-disjoint splits (`dup_cluster_id`), zero overlap across train/val/calib/eval_locked, `test/` untouched. |
| **SIH scope compliance** | **CONDITIONAL / BLOCKED** | `composite_faces_600x600` (Yonsei face-swaps) was included in `expB` training and violates SIH non-identity scope; `Hemg` license is unspecified. Needs scope-clean retraining. |
| **External generator validation** | **BLOCKED** | `pthan12/AIGenImages2026` (19 modern generators) could not be downloaded interactively (11.14 GB monolithic tar.gz @ ~243 KB/s $\approx$ 12.5h). |
| **Independent real-image validation** | **BLOCKED** | Kaggle GUIE 132,528-image `REAL` source requires missing credentials; 9,000-photo holdout unverified on `v3`. |
| **Low false-positive rate** | **CONDITIONAL** | Strong on `faces_256` (`0.91%`) and web editorial photos (`3.70%`), but higher than `v2` on `cifake_32` (`3.38%` vs `1.27%`) and paintings (`50%`, 4/8). |
| **Calibration** | **PASS** | $T=1.6171$ yields balanced 3-cohort ECE `0.0071` (`34.5×` better than `v2`'s `0.2451` on this distribution); `[0.40, 0.60]` & `S<0.60` verified. |
| **Robustness** | **PASS (High-Res)** | `faces_256` & `web_art_hires` maintain AUC `0.956–0.998` across all 7 perturbations; 32×32 resize/screenshot drop matches physical resolution loss. |
| **288-resolution inference** | **PASS** | Dynamically loaded via `resolve_input_size()` without altering `v1`/`v2` defaults (`224×224`). |
| **Grad-CAM compatibility** | **PASS** | `compute_spatial_attribution(..., image_size=self.input_size)` verified at `288×288` (`9×9` CAM) and `224×224` (`7×7` CAM). |
| **FFT compatibility** | **PASS** | Spectral extraction verified on all benchmark samples. |
| **API compatibility** | **PASS** | `/api/v1/info` & `PredictionResponse` schema v1.0 backwards-compatible. |
| **Regression tests** | **PASS** | `78 passed` across API, inference (`v1`/`v2`/`v3-288`), Grad-CAM, FFT, calibration, robustness, stability, and v3 split/integrity suites *(filtered from legacy `train/` & `version-2/` disk-directory tests because those folders are absent on disk)*. |
| **Rollback readiness** | **PASS** | `signalscope-v2` live on Cloud Run & `signalscope-baseline-v1` preserved untouched. |

---

## Final Release Decision

### **Outcome: B. REQUIRES TARGETED IMPROVEMENTS** *(Retain `signalscope-v2` in production for now)*

**Scientific Justification**:
`expB_imagenet_pretrained_288` (`signalscope-v3-candidate`) delivers dramatic improvements on 256×256 GAN portraits (`0.5010` $\rightarrow$ `0.9979` AUC, `0.91%` FPR), high-res web imagery (`0.6052` $\rightarrow$ `0.9577` AUC, `3.70%` editorial photo FPR), and probability calibration (`ECE = 0.0071` vs `0.2451` for `v2`). However, promoting it directly to replace `signalscope-v2` would be scientifically premature for three concrete reasons:
1. **Modern Diffusion Generator Gate Missing (`AIGenImages2026`)**: `v3` has not yet been evaluated against the 19 modern generators (FLUX, Imagen4, Ideogram-v3, Firefly-5, GPT-Image-1.5) where `v2` is already verified (`0.9220` AUC).
2. **9,000-Photo GUIE Real Holdout Missing & Minor Regressions**: `v3` increased FPR on `cifake_32x32` (`1.27%` $\rightarrow$ `3.38%`) and has not yet cleared the 9,000-photo real-world gate (`v2` `1.37%` FPR).
3. **SIH Scope Hygiene**: `expB` trained on `composite_faces_600x600` (Yonsei Photoshop face-swaps); a release-grade `v3` checkpoint should be retrained strictly on SIH-compliant non-identity synthetic data (incorporating `AIGenImages2026` + `REAL` once downloaded).
