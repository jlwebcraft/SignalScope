# SignalScope v3 — Calibration & Uncertainty Analysis Report

**Date**: December 7, 2026  
**Branch**: `feat/model-v3-training`  
**Winning Candidate Evaluated**: `expB_imagenet_pretrained_288` (`signalscope-v3-candidate`)  
**Calibration Artifact**: [`outputs/experiments/signalscope_v3/calibration/temperature_scaler_v3.json`](../outputs/experiments/signalscope_v3/calibration/temperature_scaler_v3.json)  
**Reliability Diagram**: [`outputs/experiments/signalscope_v3/calibration/reliability_diagram_v3.png`](../outputs/experiments/signalscope_v3/calibration/reliability_diagram_v3.png)

---

## 1. Disjoint Calibration Partition Protocol

Post-hoc Temperature Scaling fits a single scalar $T > 0$ via L-BFGS minimizing negative log-likelihood (BCE) on logits from a strictly disjoint calibration partition:
$$\hat{p}_{\text{cal}}(x) = \sigma\left(\frac{z(x)}{T}\right)$$

- **Calibration Fitting Split (`calib` balanced slice)**: `1,375` cohort-balanced samples (`600` per class for large cohorts, all `102` `composite_faces_600x600`, all `73` `web_art_photos_hires`) drawn exclusively from the disjoint 5% `calib` split—never touching `train`, `val`, or `eval_locked`.
- **Calibration Evaluation Split (`eval_locked` cohort-balanced slice)**: `4,517` samples drawn from the untouched `eval_locked` holdout so calibration error is not dominated by 72%-frequent `cifake_32x32`.

---

## 2. Fitted Temperature & Before/After Calibration Comparison

| Model | Fitted $T$ | Raw ECE | Calibrated ECE | Raw Brier | Calibrated Brier | Uncertainty Corridor $[0.40, 0.60]$ Share |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline_v1`** (fixed $T$) | 0.9995 | 0.2559 | 0.2559 | 0.2642 | 0.2642 | 1.99% |
| **`signalscope_v2`** (fixed $T$) | 0.9986 | 0.2505 | 0.2505 | 0.2580 | 0.2580 | 1.20% |
| `expA_v2_finetune_288` | 2.3583 | 0.0379 | 0.0117 | 0.0425 | 0.0383 | 1.77% |
| `expC_source_disjoint_288` | 1.7068 | 0.0471 | 0.0189 | 0.0677 | 0.0647 | 3.52% |
| **`expB_imagenet_pretrained_288` (v3)** | **1.6171** | **0.0234** | **0.0072** | **0.0339** | **0.0325** | **1.64%** |

### Key Calibration Findings
1. **3.25× Reduction in ECE for v3 Candidate**: Temperature scaling ($T = 1.6171$) softened slightly overconfident training logits, reducing balanced `eval_locked` ECE from **`0.0234`** down to **`0.0072`** (and Brier Score from `0.0339` to **`0.0325`**).
2. **35× Calibration Improvement Over `v1`/`v2` on Multi-Domain Eval**: On `eval_locked`, `v1` and `v2` exhibited severe overconfidence/miscalibration (`ECE = 0.2559` and `0.2505`) due to domain blind spots on `faces_256x256` and `composite_faces_600x600`, whereas calibrated `expB` achieved **`ECE = 0.0072`**.
3. **Per-Cohort Calibrated ECE (`expB`, $T = 1.6171$, Full `eval_locked` $N=22,663$ | Balanced $N=4,517$)**:
   - `cifake_32x32`: Full ECE = `0.0161` (Bal `0.0159`), Full Brier = `0.0240` (Bal `0.0253`)
   - `faces_256x256`: Full ECE = `0.0049` (Bal `0.0085`), Full Brier = `0.0154` (Bal `0.0194`)
   - `web_art_photos_hires`: ECE = `0.0556`, Brier = `0.0737`
   - `composite_faces_600x600`: ECE = `0.1119`, Brier = `0.1377`

---

## 3. Uncertainty Policy Validation (`[0.40, 0.60]` Corridor & Stability Gate `S < 0.60`)

SignalScope triggers `verdict = "uncertain"` whenever calibrated probability falls in $[0.40, 0.60]$ **or** Authenticity Stability Score $S < 0.60$.
- For `expB` (`T = 1.6171`), only **1.64%** of clean cohort-balanced evaluation samples sit inside `[0.40, 0.60]`, meaning high-confidence predictions remain decisive while borderline errors are disproportionately captured for human review.
- On the 600-sample controlled degradation benchmark, `expB` achieved a mean Authenticity Stability Score of **`0.8676`** (vs `0.8610` for `v2`) while correctly triggering `verdict = "uncertain"` (`S = 0.5481 < 0.60`) on deterministic benchmark sample `#5457` (`borderline_uncertain.jpg`) at native `288×288` inference.
- **Note on Existing Parameters**: Old `signalscope-v2` temperature ($T = 0.9986$) MUST NOT be retained if `v3` is later deployed; `T = 1.6171` (coupled with `input_resolution = 288`) is required to maintain calibrated uncertainty and `S < 0.60` stability sensitivity.
