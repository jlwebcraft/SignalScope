# SignalScope v3 — Multi-Model Evaluation & Comparison Report (`v1` vs. `v2` vs. `v3`)

**Date**: December 7, 2026  
**Branch**: `feat/model-v3-training`  
**Evaluation Dataset**: Locked Group-Disjoint Holdout (`eval_locked`, $N = 22,663$; Cohort-Balanced slice $N = 4,517$)  
**Machine-Readable Results**: [`outputs/experiments/signalscope_v3/comparisons/v1_v2_v3_full_evaluation.json`](../outputs/experiments/signalscope_v3/comparisons/v1_v2_v3_full_evaluation.json)  
**Comparison Figure**: [`outputs/experiments/signalscope_v3/comparisons/v1_v2_v3_comparison_chart.png`](../outputs/experiments/signalscope_v3/comparisons/v1_v2_v3_comparison_chart.png)  
**Organizer Held-Out SIH Test Partition**: **STRICTLY UNTOUCHED** (`C:\Programming\SignalScope-data\test` never accessed).

---

## 1. Master Comparison Table on Locked Holdout (`eval_locked`)

*(Operating threshold $0.50$, post-hoc calibrated probabilities)*

| Metric | `baseline_v1` | `signalscope_v2` | `v3 ExpA` (v2-FT) | `v3 ExpC` (Disjoint) | **`v3 ExpB` (Pretrained, Best)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Input Resolution** | `224×224` | `224×224` | `288×288` | `288×288` | **`288×288`** |
| **Calibration Temp ($T$)** | `0.9995` | `0.9986` | `2.3583` | `1.7068` | **`1.6171`** |
| **Full Eval ROC-AUC** ($N=22,663$) | 0.9459 | 0.9395 | **0.9971** | 0.9899 | **0.9950** |
| **Full Eval PR-AUC** ($N=22,663$) | 0.9520 | 0.9535 | **0.9974** | 0.9898 | **0.9951** |
| **Full Eval Macro-F1** | 0.8493 | 0.8546 | **0.9792** | 0.9585 | **0.9701** |
| **Full Eval Accuracy** | 85.16% | 85.54% | **97.93%** | 95.86% | **97.02%** |
| **Full Eval FPR** | 23.05% | **1.90%** | 2.97% | 3.29% | **2.96%** |
| **Full Eval Specificity** | 76.95% | **98.10%** | 97.03% | 96.71% | **97.04%** |
| **Cohort-Balanced Macro AUC** *(4 cohorts equal)* | **0.6281** | **0.6449** | **0.9255** | **0.7426** | **0.9648** |
| **Cohort-Balanced Macro-F1** *(4 cohorts equal)* | 0.5560 | 0.5854 | 0.8612 | 0.7311 | **0.9157** |
| **Cohort-Balanced Mean FPR** *(4 cohorts equal)* | 65.27% | 14.25% | 17.47% | 27.00% | **7.67%** |
| **Cohort-Balanced Mean Specificity** | 34.73% | 85.75% | 82.53% | 73.00% | **92.33%** |
| **Balanced Eval ECE** ($N=4,517$) | 0.2559 | 0.2505 | 0.0117 | 0.0189 | **0.0072** |
| **Balanced Eval Brier Score** ($N=4,517$) | 0.2642 | 0.2580 | 0.0383 | 0.0647 | **0.0325** |

*Why Cohort-Balanced Macro AUC matters*: Because `cifake_32x32` comprises `71.7%` of `eval_locked` ($16,258$ of $22,663$), unbalanced metrics hide catastrophic failures on portraits and web photography (`v2` scores `0.9395` full AUC while failing at `0.5010` on 256×256 faces and `0.4734` on 600×600 face splices). Under equal cohort weighting, **`v3 ExpB` jumps `+0.3199` Macro AUC (`0.6449` $\rightarrow$ `0.9648`)** while cutting mean FPR nearly in half (`14.25%` $\rightarrow$ `7.67%`) and improving ECE **35×** (`0.2505` $\rightarrow$ `0.0072`).

---

## 2. Per-Cohort Locked Evaluation Breakdown

| Cohort ($N$) | Metric | `baseline_v1` | `signalscope_v2` | `v3 ExpA` | `v3 ExpC` (Disjoint) | **`v3 ExpB` (Candidate)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`cifake_32x32`** ($16,258$) | ROC-AUC | **0.9998** | **0.9998** | 0.9996 | 0.9953 | **0.9954** |
| | Macro-F1 / Acc | 0.9969 / 99.69% | 0.9929 / 99.30% | 0.9902 / 99.03% | 0.9672 / 96.73% | 0.9697 / 96.99% |
| | FPR / Spec | 0.37% / 99.63% | 1.27% / 98.73% | 1.92% / 98.08% | 2.35% / 97.65% | 3.38% / 96.62% |
| **`faces_256x256`** ($5,888$) | ROC-AUC | 0.4810 | 0.5010 | 0.9956 | 0.9977 | **0.9979** |
| | Macro-F1 / Acc | 0.4546 / 48.15% | 0.3490 / 50.53% | 0.9706 / 97.06% | 0.9757 / 97.57% | **0.9815 / 98.15%** |
| | FPR / Spec | 74.18% / 25.82% | 0.98% / 99.02% | 2.64% / 97.36% | 1.15% / 98.85% | **0.91% / 99.09%** |
| **`composite_faces_600x600`** ($304$) | ROC-AUC | 0.4833 | 0.4734 | 0.8010 | 0.4087 *(unseen)* | **0.9081** |
| | Macro-F1 / Acc | 0.3352 / 46.05% | 0.4864 / 49.67% | 0.6579 / 66.45% | 0.4652 / 46.71% | **0.8151 / 81.58%** |
| | FPR / Spec | 97.52% / 2.48% | 39.75% / 60.25% | 50.31% / 49.69% | 61.49% / 38.51% | **17.39% / 82.61%** |
| **`web_art_photos_hires`** ($213$) | ROC-AUC | 0.5485 | 0.6052 | 0.9058 | 0.5686 *(unseen)* | **0.9577** |
| | Macro-F1 / Acc | 0.4374 / 54.93% | 0.5133 / 54.46% | 0.8262 / 82.63% | 0.5163 / 51.64% | **0.8965 / 89.67%** |
| | FPR / Spec | 89.00% / 11.00% | 15.00% / 85.00% | 15.00% / 85.00% | 43.00% / 57.00% | **9.00% / 91.00%** |

### Subgroup Breakdown (`composite_faces_600x600` & `web_art_photos_hires`)
- `composite_easy` ($n=40$): `v1` AUC `0.5797` $\rightarrow$ `v2` AUC `0.5179` $\rightarrow$ **`v3 ExpB` AUC `0.9248`** (`85.0%` recall @ 0.50)
- `composite_mid` ($n=67$): `v1` AUC `0.4533` $\rightarrow$ `v2` AUC `0.4426` $\rightarrow$ **`v3 ExpB` AUC `0.9107`** (`79.1%` recall @ 0.50)
- `composite_hard` ($n=36$): `v1` AUC `0.4322` $\rightarrow$ `v2` AUC `0.4811` $\rightarrow$ **`v3 ExpB` AUC `0.8848`** (`77.8%` recall @ 0.50)
- `web_midjourney` ($n=4$): `v1` AUC `0.3400` $\rightarrow$ `v2` AUC `0.5025` $\rightarrow$ **`v3 ExpB` AUC `0.9400`**

---

## 3. Confusion Matrices (`eval_locked`, Threshold = 0.50)

- **`baseline_v1` Full ($22,663$)**: `TN = 8,243 | FP = 2,469 | FN = 894 | TP = 11,057` *(Balanced $4,517$: TN=1,276, FP=985, FN=1,168, TP=1,088)*
- **`signalscope_v2` Full ($22,663$)**: `TN = 10,509 | FP = 203 | FN = 3,074 | TP = 8,877` *(Balanced $4,517$: TN=2,153, FP=108, FN=1,150, TP=1,106)*
- **`v3 ExpB` Full ($22,663$)**: **`TN = 10,395 | FP = 317 | FN = 359 | TP = 11,592`** *(Balanced $4,517$: `TN = 2,178 | FP = 83 | FN = 107 | TP = 2,149`)*
  - Per-cohort (`v3 ExpB`): `cifake_32x32` (`7,239 / 253 / 236 / 8,530`), `faces_256x256` (`2,932 / 27 / 82 / 2,847`), `composite_600` (`133 / 28 / 28 / 115`), `web_hires` (`91 / 9 / 13 / 100`).

---

## 4. Controlled Degradation Robustness (`v2` vs. `v3 ExpB`, $N = 600$ Balanced `eval_locked`)

| Condition | `v2` ROC-AUC | `v2` Acc / FPR | `v2` Flip / Drift | **`v3 ExpB` ROC-AUC** | **`v3 ExpB` Acc / FPR** | **`v3 ExpB` Flip / Drift** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pristine Native | 0.7220 | 62.83% / 16.00% | 0.0% / 0.000 | **0.9731** | **92.50% / 6.67%** | 0.0% / 0.000 |
| JPEG Q=95 | 0.7224 | 63.50% / 14.00% | 1.33% / 0.011 | **0.9734** | **92.67% / 6.67%** | **0.50% / 0.008** |
| JPEG Q=85 | 0.7174 | 62.50% / 14.00% | 2.33% / 0.023 | **0.9738** | **92.50% / 6.67%** | **1.00% / 0.015** |
| JPEG Q=70 | 0.7197 | 63.17% / 11.00% | 4.67% / 0.045 | **0.9724** | **92.00% / 9.33%** | **3.50% / 0.028** |
| Resize 0.7× | 0.6489 | 55.83% / 14.33% | 8.67% / 0.087 | **0.9437** | **83.83% / 5.67%** | 10.67% / 0.100 |
| Screenshot Sim | 0.6213 | 53.33% / 12.00% | 13.83% / 0.135 | **0.9301** | **82.33% / 6.33%** | 13.83% / 0.124 |
| Light Edit (90% Crop) | 0.7049 | 60.33% / 16.00% | 5.83% / 0.061 | **0.9623** | **88.83% / 4.33%** | 6.67% / 0.076 |
| **Mean Degraded** | **0.6891** | — | **6.11% / 0.060** | **0.9593** | — | **6.03% / 0.059** |

- **Mean Authenticity Stability Score ($S$)**: `0.8676` (`v3 ExpB`) vs. `0.8610` (`v2`).

---

## 5. SignalScope Inference Engine & Evidence Module Compatibility

Verified via `SignalScopeInferenceEngine` on `frontend/public/samples/` (`#0955` authentic real, `#3244` synthetic AI, `#5457` borderline uncertain):
- **Architecture & Grad-CAM**: Checkpoint loads cleanly with zero architecture changes; `GradCAM` hooks `ConvNeXtStage[3].ConvNeXtBlock[2]` cleanly (`9×9` feature space at `288×288`, `available=True`).
- **2D FFT, Stability, EXIF/C2PA**: All evidence branches (`spectral`, `robustness`, `metadata`) verified active.
- **Native `288×288` + `T=1.6171` Judge Sample Behavior**:
  - `authentic_real.jpg`: `verdict="likely_real"`, `p_cal=0.0428`, `confidence="high"`, `S=0.9780`
  - `synthetic_ai.jpg`: `verdict="likely_ai_generated"`, `p_cal=0.9805`, `confidence="medium"`, `S=0.9581`
  - `borderline_uncertain.jpg`: `verdict="uncertain"`, `p_cal=0.9984`, `confidence="low"`, `S=0.5481 < 0.60` *(uncertainty guardrail triggers cleanly)*
- **CRITICAL RELEASE COMPATIBILITY REQUIREMENT**: Because `SignalScopeInferenceEngine` currently hardcodes `image_size=224` (`app/inference/engine.py:118`), running the `288×288` v3 checkpoint at `224×224` degrades sample `#0955` (`p=0.3477`) and causes `#5457` to lose volatility (`S=0.9247`). Before promoting v3 to production in a future release phase, the inference engine must honor `ckpt["input_resolution"] = 288`.
