# SignalScope v3.1 — External Validation, Inference Compatibility & Release Readiness Report

**Date**: December 8, 2026  
**Branch**: `feat/model-v3-1-improvements`  
**Candidate**: `signalscope-v3.1-candidate` (`outputs/experiments/signalscope_v3_1/checkpoints/exp31F_diverse_refined_288/best_model.pt`)  
**SHA-256**: `bfc66c52e527bec8a26d30d6d14d17350bbb6944a8f678b52574a66aa7e43736` (`111,358,260` bytes)  
**Input Resolution / Scaler**: `288 × 288` | `T = 0.974612` ([`v3_1_experiments_config.json`](../outputs/experiments/signalscope_v3_1/configs/v3_1_experiments_config.json))  
**Active Production Service**: **`signalscope-v2`** (`47f6b2a19d6113d25028b1434d5c830a4521830621a44f76af43acd6be55178d`, `T=0.9986`, `224×224`) — **LIVE & UNCHANGED**  
**Compatibility Artifact**: [`v3_1_compatibility_check.json`](../outputs/experiments/signalscope_v3_1/explainability/v3_1_compatibility_check.json)

---

## 1. Live Production Status & Zero-Downtime Verification

Verified directly during final QA:
- `GET https://signalscope-backend-780176122274.asia-south1.run.app/api/v1/info` $\rightarrow$ `model_version="signalscope-v2"`, `weights_sha256="47f6b2a19d6113d25028b1434d5c830a4521830621a44f76af43acd6be55178d"`, `calibration_temperature=0.9986`, `has_trained_weights=true`.
- `HEAD https://sih.deskcraft.online` $\rightarrow$ `HTTP/1.1 200 OK`.
- No Cloud Run revisions, Vercel settings, environment variables, or v2 checkpoints were altered.

---

## 2. Inference Engine & Regression Verification (`288×288` Dynamic Resolution)

Verified via [`scripts/analyze_v3_1_failures_and_compat.py`](../scripts/analyze_v3_1_failures_and_compat.py) and `pytest`:
- **Dynamic Resolution Loading**: `SignalScopeInferenceEngine` reads `ckpt["input_resolution"] = 288` cleanly while `signalscope-v2` stays fixed at `224×224`.
- **Evidence Modules (`Grad-CAM`, `2D FFT`, `Stability`, `EXIF/C2PA`)**: `all_modules_ok = true` across all tested samples.
- **Automated Regression Suites**:
  - Core + API + Explainability + Robustness + Calibration + v3 pipeline: **`58 passed`** (`tests/test_api.py`, `test_inference.py`, `test_explainability.py`, `test_robustness.py`, `test_calibration.py`, `test_v3_pipeline.py`, `test_stability.py`, `test_image_utils.py`, `test_config.py`, `test_evaluate.py`, `test_frequency_branch.py`).
  - SignalScope v3.1 pipeline, leakage, and inference compatibility suite: **`5 passed`** ([`tests/test_v3_1_pipeline.py`](../tests/test_v3_1_pipeline.py)).
  - Production `v2` smoke test (`scripts/production_smoke_test.py`): **PASSED** (`/health`, `/ready`, `/api/v1/info`, `/api/v1/predict` contract & latency checks).

---

## 3. Acceptance Gate Checklist (Phase 17)

| # | Acceptance Criterion | Status | Verified Evidence |
|---:| :--- | :---: | :--- |
| 1 | Dataset labels verified | **PASS** | `Hemg` canonical `0=REAL / 1=FAKE` preserved; `composite_faces_600x600` excluded from AI training; external licenses & labels audited. |
| 2 | Leakage checks pass | **PASS** | Zero SHA-256 & cluster overlap verified across `v3_splits.parquet`, `v3_1_external_benchmark.parquet` (`7,036`), and `v3_1_external_train_pool.parquet` (`1` overlap excluded); `FLUX` & `DALL-E 3` 100% unseen. |
| 3 | Independent evaluation available | **PASS** | Evaluated on `7,036` strictly unseen external images (`flickr30k_test` 3,236, `FLUX` 1,036, `DALL-E 3` 1,014, `tiny_genimage_val` 1,750). |
| 4 | Cross-generator generalisation measured | **PASS** | Mean 9-generator external ROC-AUC improved **`0.6544` (`v2`) / `0.7179` (`v3`) $\rightarrow$ `0.9621` (`v3.1`)**; zero-shot `DALL-E 3` `0.9793`, zero-shot `FLUX` `0.9546`. |
| 5 | Authentic-image FPR acceptable | **PASS** | Combined external real FPR cut **`7.4×`** vs `v2` (`14.30% -> 1.92%`, `98.08%` specificity); `flickr30k_test` **`0.71%`**; `web_art_photos_hires` **`5.00%`**; `faces_256` **`0.98%`**. |
| 6 | Weak categories documented | **PASS** | Paintings (`22.22%` FPR), PNG graphics (`12.50%`), `ADM` recall (`40.0%`), and Photoshop face splices explicitly documented in [`v3_1_failure_analysis.md`](v3_1_failure_analysis.md). |
| 7 | Calibration verified | **PASS** | $T=0.974612$; In-Scope Full ECE `0.0075` (Brier `0.0183`); Balanced ECE `0.0089` (Brier `0.0228`). |
| 8 | Robustness tested | **PASS** | 7-condition internal mean degraded AUC **`0.9850`**, stability **`S=0.9436`**; external high-res mean AUC **`0.9712`**, stability **`S=0.9362`** (`resize/screenshot` flips `< 3%`). |
| 9 | Inference resolution compatible | **PASS** | Dynamic `288×288` verified; `v2` `224×224` intact. |
| 10 | Grad-CAM works | **PASS** | Verified `spatial.available = True` at `288×288`. |
| 11 | FFT works | **PASS** | Verified `spectral.available = True`. |
| 12 | API compatibility preserved | **PASS** | Schema v1.0 unchanged; FastAPI tests pass. |
| 13 | Regression tests pass | **PASS** | `58` + `5` pytest specs + production smoke test pass. |
| 14 | Checkpoint integrity verified | **PASS** | Full SHA-256 recorded and reload-tested (`bfc66c52...`). |
| 15 | Production rollback ready | **PASS** | `signalscope-v2` & `signalscope-baseline-v1` untouched and live; Cloud Run revision traffic unaffected. |

---

## 4. Final Staging Recommendation

**Decision: A. `signalscope-v3.1-candidate` (`exp31F_diverse_refined_288`) is substantially superior to both `signalscope-v2` and `v3 ExpB` across internal, external cross-generator, authentic specificity, calibration, and robustness gates, and is ready for non-traffic-routed release staging.**

**Staging Caveats Before Future Traffic Cutover (Pending Explicit User Approval)**:
1. Package/upload `exp31F_diverse_refined_288/best_model.pt` (`bfc66c52e527bec8a26d30d6d14d17350bbb6944a8f678b52574a66aa7e43736`) and `temperature_scaler_v3_1.json` (`T=0.974612`) cleanly as a versioned release asset alongside `signalscope-v2`, register `signalscope-v3.1` in `app/inference/artifacts.py`, deploy a zero-traffic Cloud Run canary revision first, verify live `/api/v1/info` and `/api/v1/predict` latency on Cloud Run CPU, and monitor before shifting production traffic from `signalscope-v2`.
2. Note minor license tracking: `exp31E` and `exp31F` included a disjoint train shard from `TheKernel01/Tiny-GenImage` (`cc-by-nc-sa-4.0`, non-commercial research). If SignalScope plans purely commercial redistribution without NC terms later, re-run the `exp31F` recipe substituting commercial-permissive multi-generator shards (`Apache-2.0` / `CDLA-Permissive-2.0` / `MIT`)—an audit item already enabled by our dataset provenance manifest.

---

## 5. Independent Validation Audit Addendum (December 8, 2026 — `feat/v3-1-independent-validation`)

> [!WARNING]
> **REVISED GATE DECISION — `C. MATERIAL WEAKNESSES DETECTED; DO NOT STAGE OR DEPLOY exp31F`**  
> Active production remains **`signalscope-v2`** (`47f6b2a19d6113d25028b1434d5c830a4521830621a44f76af43acd6be55178d`). Full details: [`v3_1_independent_validation_audit.md`](v3_1_independent_validation_audit.md), [`v3_1_licensing_audit.md`](v3_1_licensing_audit.md), [`v3_1_source_bias_analysis.md`](v3_1_source_bias_analysis.md).

Subsequent independent validation on **`3,676` newly acquired zero-overlap images** (`v3_1_independent_holdout.parquet`, verified zero SHA-256 and zero dHash $\le 4$ overlap with `164,922` prior hashes) and a formal commercial licensing audit invalidated the earlier staging recommendation:

1. **Catastrophic Non-Photographic Authentic False Positives (`82%–95%` FPR)**:
   - While `exp31F` excels on camera photos (`COCO val2017`: `2.58%` FPR; `Matched JPEG Q=90 Photo-vs-AI`: `0.9193` AUC) and museum paintings (`Rijksmuseum`: `8.59%` FPR), it flags **`82.33%` (`494/600`) of authentic charts (`ChartQAPro`)**, **`84.14%` (`419/498`) of authentic infographics (`InfoVQA`)**, and **`95.12%` (`195/205`) of authentic UI screenshots (`ScreenSpot`)** as AI-generated—compared with `0.17%`, `3.61%`, and `0.00%` for production `signalscope-v2`.
   - Full `3,676`-image independent holdout `ROC-AUC` drops to **`0.6509`** (below `signalscope-v2`'s `0.6947`), with overall `FPR = 40.46%`.
2. **Unseen Modern Generator Recall Gap (`56.50%`)**:
   - Across `777` completely unseen frontier renders (`Qwen-Image-2512`, `FLUX.2-klein-4B`, `Sana-Sprint-1.6B`, `Rapidata 57-model`), `exp31F` reaches `0.9186` 3-generator mean AUC vs COCO but only **`56.50%` recall at `0.50`** (`33.61%` on `Qwen-Image-2512`, `58.62%` on `Sana-Sprint-1.6B`, `66.53%` on `FLUX.2-klein-4B`).
3. **Commercial Licensing Blocker (`CC-BY-NC-SA-4.0`)**:
   - `exp31F` trained on `TheKernel01/Tiny-GenImage` (`CC-BY-NC-SA-4.0`), `Hemg` (unspecified), and `Flickr30k` (research-only photo corpus), blocking commercial product deployment without clean retraining.

