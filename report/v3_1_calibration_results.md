# SignalScope v3.1 — Calibration & Uncertainty Verification Report

**Date**: December 8, 2026  
**Branch**: `feat/model-v3-1-improvements`  
**Winning Candidate**: `exp31F_diverse_refined_288` (`signalscope-v3.1-candidate`)  
**Calibration Scaler JSON**: [`temperature_scaler_v3_1.json`](../outputs/experiments/signalscope_v3_1/calibration/temperature_scaler_v3_1.json)  
**Reliability Diagram**: [`reliability_diagram_v3_1.png`](../outputs/experiments/signalscope_v3_1/calibration/reliability_diagram_v3_1.png)

---

## 1. Disjoint Calibration Partition Protocol

Post-hoc Temperature Scaling fits $T > 0$ via L-BFGS minimizing binary negative log-likelihood on strictly disjoint `calib` split logits (`3` in-scope cohorts balanced, `max_per_cohort_class=600`, completely isolated from training, early stopping, `eval_locked`, and external benchmarks).

---

## 2. Calibration Metrics Across Models (`eval_locked` In-Scope Balanced $N=4,213$ & Full $N=22,359$)

| Model | Fitted $T$ | `calib` Raw -> Scaled ECE | Bal Raw -> Scaled ECE | Bal Raw -> Scaled Brier | Full ECE / Brier | `[0.40, 0.60]` Corridor % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline_v1`** *(fixed)* | `0.9995` | `0.2471 -> 0.2471` | `0.2361 -> 0.2361` | `0.2449 -> 0.2449` | `0.1255 / 0.1306` | `2.09%` |
| **`signalscope_v2`** *(fixed)* | `0.9986` | `0.2463 -> 0.2463` | `0.2450 -> 0.2451` | `0.2485 -> 0.2486` | `0.1298 / 0.1333` | `0.71%` |
| **`v3_expB`** | `1.6171` | `0.0165 -> 0.0106` | `0.0151 -> 0.0071` | `0.0255 -> 0.0250` | `0.0123 / 0.0222` | `1.47%` |
| **`exp31A`** | `1.5965` | `0.0171 -> 0.0057` | `— -> 0.0078` | `— -> 0.0244` | `—` | `1.64%` |
| **`exp31B`** | `1.3495` | `0.0151 -> 0.0115` | `— -> 0.0071` | `— -> 0.0248` | `0.0040 / 0.0218` | `—` |
| **`exp31C`** | `1.2808` | `0.0121 -> 0.0065` | `— -> 0.0079` | `— -> 0.0248` | `0.0043 / 0.0221` | `—` |
| **`exp31D`** | `0.7796` | `0.0269 -> 0.0196` | `— -> 0.0101` | `— -> 0.0260` | `0.0070 / 0.0226` | `—` |
| **`exp31E`** | `0.8247` | `0.0198 -> 0.0071` | `— -> 0.0077` | `— -> 0.0502` | `0.0071 / 0.0453` | `—` |
| **`exp31F` (v3.1 Best)** | **`0.9746`** | `0.0118 -> 0.0115` | `0.0090 -> 0.0089` | `0.0228 -> 0.0228` | **`0.0075 / 0.0183`** | `0.93%` |

### Per-Cohort Calibrated ECE & Brier (`exp31F`, $T = 0.974612$)
- `cifake_32x32` ($16,258$): ECE = `0.0078`, Brier = `0.0172` (vs `v3_expB`: `0.0161 / 0.0240`)
- `faces_256x256` ($5,888$): ECE = `0.0075`, Brier = `0.0189`
- `web_art_photos_hires` ($213$): ECE = `0.0524`, Brier = `0.0915`
- External Combined ($7,036$): ECE = `0.0603`, Brier = `0.0912` (`2.91%` inside `[0.40, 0.60]`), reflecting expected conservative probability calibration under cross-generator shift (`mean_p = 0.0185` on `flickr30k_test` and `0.67–0.90` on unseen/diverse AI).

---

## 3. Uncertainty Policy Validation (`[0.40, 0.60]` Corridor & `S < 0.60`)

Retaining SignalScope's existing policy (`probability in [0.40, 0.60]` or `S < 0.60` $\rightarrow$ `uncertain`):
- On external authentic `flickr30k_test` (`3,236` images), only `23` exceed `0.50` (`0.71%` FPR), and `4 / 23` sit inside `[0.40, 0.60]`. On `79` total external FPs across `4,111` real photos, `11` (`13.9%`) fall inside `[0.40, 0.60]`.
- On deterministic sample checks (`SignalScopeInferenceEngine` at `288×288`, `T=0.9746`):
  - `authentic_real.jpg` (`#0955`): `verdict="likely_real"`, `p=0.0078`, `S=0.7871`
  - `synthetic_ai.jpg` (`#3244`): `verdict="likely_ai_generated"`, `p=0.9916`, `S=0.9994`
  - `borderline_uncertain.jpg` (`#5457`, ground-truth `FAKE` sample that flipped under `v2`/`v3` blur): `verdict="likely_ai_generated"`, `p=0.9834`, `S=0.9917` *(now accurately & stably classified rather than collapsing under perturbation)*.
