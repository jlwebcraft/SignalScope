# SignalScope v3 — Error, Failure-Mode & Limitation Analysis Report

**Date**: December 7, 2026  
**Branch**: `feat/model-v3-training`  
**Evaluated Candidate**: `expB_imagenet_pretrained_288` (`signalscope-v3-candidate`, $T = 1.6171$)  
**Failure Data Artifact**: [`outputs/experiments/signalscope_v3/comparisons/v3_failure_analysis.json`](../outputs/experiments/signalscope_v3/comparisons/v3_failure_analysis.json)

---

## 1. Error Distribution Across Locked Holdout (`eval_locked`, $N = 22,663$)

At default threshold `0.50`, `expB_imagenet_pretrained_288` produces **317 False Positives (2.96% FPR)** and **359 False Negatives (3.00% FNR)** across `22,663` locked samples. Crucially, **21.8% of errors (`148 / 676`) fall inside the `[0.40, 0.60]` Responsible Uncertainty Corridor**, automatically flagging them for human review rather than emitting hard wrong verdicts.

| Source Cohort ($N$) | FP Count | FP Rate | FP Inside `[0.40, 0.60]` | FN Count | FN Rate | FN Inside `[0.40, 0.60]` |
| :--- | ---: | :---: | ---: | ---: | :---: | ---: |
| `cifake_32x32` ($16,258$) | 253 | 3.38% | 57 (22.5%) | 236 | 2.69% | 64 (27.1%) |
| `faces_256x256` ($5,888$) | 27 | **0.91%** | 7 (25.9%) | 82 | 2.80% | 10 (12.2%) |
| `composite_faces_600x600` ($304$) | 28 | **17.39%** | 3 (10.7%) | 28 | **19.58%** | 3 (10.7%) |
| `web_art_photos_hires` ($213$) | 9 | 9.00% | 3 (33.3%) | 13 | 11.50% | 1 (7.7%) |
| **Total (`22,663`)** | **317** | **2.96%** | **70 (22.1%)** | **359** | **3.00%** | **78 (21.7%)** |

---

## 2. Weakest Generative / Manipulation Subgroups

1. **Localized Photoshop Face Splices (`composite_faces_600x600`) — Weakest Overall Cohort (`AUC = 0.9081`, `FPR = 17.39%`)**:
   - Sub-difficulty false-negative gradient:
     - `easy_` splices ($n=40$): **15.00% FN rate** (`AUC = 0.9248`)
     - `mid_` splices ($n=67$): **20.90% FN rate** (`AUC = 0.9107`)
     - `hard_` splices ($n=36$): **22.22% FN rate** (`AUC = 0.8848`)
   - *Root Cause*: Unlike full-image diffusion/GAN synthesis, `composite_faces_600x600` alters only localized facial sub-regions (eyes/nose/mouth pasted from real faces), leaving 80%+ of pixels genuinely photographic. Global pooled `288×288` spatial classification therefore finds weaker global signal than full-frame synthetic images.
2. **High-Resolution AI Landscapes & Editorial Art (`web_art_photos_hires`, `13` FNs)**:
   - Inspected high-res missed synthetic samples include downscaled/recompressed web editorial images (`avery_hero_1-800x450.jpg`, `midjourney_v5_hero_2-800x450.jpg`, `HD-wallpaper-artwork-midjourney-ai...`, `SC-AI-Woman-Off-Plat2-copy-1.jpg`). Aggressive web JPEG recompression and wide landscape aspect ratios (`16:9` / `2:1`) cropped or downscaled to `288×288` attenuate subtle diffusion residuals.
3. **Zero-Shot Unseen Domain Shift (Demonstrated by `expC_source_disjoint_288`)**:
   - When `composite_600` and `web_art_hires` are omitted from training, `expC` drops to **`0.4087` AUC** on `composite_600` (`61.49%` FPR) and **`0.5686` AUC** on `web_art_hires` (`43.00%` FPR), proving cross-cohort transfer remains brittle for completely unrepresented manipulation mechanisms.

---

## 3. Major Sources of False Positives on Authentic Media

Inspecting **all 9 False Positives** in `web_art_photos_hires` exposes a sharp, actionable pattern:
- **Paintings & Non-Photographic Art**:
  - `what-color-paintings-sell-best.jpg` (`p_cal = 0.9991`, `1534×949`)
  - `famous-paintings-fb.png` (`p_cal = 0.7529`, `1200×630`)
  - `arash-zia-artw3.jpg` (`p_cal = 0.6574`, `1920×2549`)
  - `bear-painting-abstract-animal-art-kent-paulette.jpg` (`p_cal = 0.5793` — captured inside `[0.40, 0.60]` uncertain corridor)
- **Web Graphics & Infographics (PNG)**:
  - `Africa-2.png` (`p_cal = 0.5727`), `Animals-Names-Explore-List-of-100-Names-in-English.png` (`p_cal = 0.5234`) — both captured inside `[0.40, 0.60]` uncertain corridor.
- *Diagnostic Insight*: Authentic camera portraits (`faces_256x256`) achieved **99.09% specificity (`0.91%` FPR)**, whereas human-made brush paintings, digital illustrations, and flat PNG infographics trigger synthetic-like smooth gradients or brushstroke textures (`"AiArtData"` vs `"RealArt"` domain ambiguity).

---

## 4. Most Problematic Degradations (`600`-Sample Stress Benchmark)

- **Screenshot Simulation (`r=0.5` box blur + JPEG Q=80)**: Largest single degradation drop (`ROC-AUC: 0.9731 -> 0.9301`, `Accuracy: 92.50% -> 82.33%`, `Flip Rate: 13.83%`, `Mean Drift: 0.1244`).
- **Resolution Down/Up-Scaling (`0.7×` Bilinear/Bicubic)**: Second largest drop (`ROC-AUC: 0.9731 -> 0.9437`, `Accuracy: 92.50% -> 83.83%`, `Flip Rate: 10.67%`, `Mean Drift: 0.1001`).
- **JPEG Recompression (`Q=95, 85, 70`)**: Highly resilient (`ROC-AUC: 0.9734 / 0.9738 / 0.9724`, flip rates $\le 3.5\%$).

---

## 5. Remaining Limitations & Release Caveats

1. **Resolution Contract Mismatch**: `expB` was trained at `288×288`. Running it drop-in with `engine.py`'s current hardcoded `224×224` transform degrades judge sample `#0955` (`p=0.3477`) and suppresses `#5457` stability sensitivity (`S=0.9247`). Future v3 deployment **must** pass `input_resolution=288` dynamically from checkpoint metadata.
2. **Untested Against Disclosed `v2` Benchmark (`AIGenImages2026` / `REAL` 9k)**: Because `SignalScope-data/version-2` and `SignalScope-data/train` are no longer present on local disk, `v3 ExpB` has **not yet been directly regression-tested on the `1,118` `AIGenImages2026` (19 modern generators) or `9,000` `version-2/REAL` holdouts** where `signalscope-v2` was previously gated (`1.37%` FPR, `0.9220` AUC).
3. **Organizer Held-Out Test Partition**: `C:\Programming\SignalScope-data\test` remains untouched; official competition scores are pending organizer evaluation.
4. **No Generator-Specific Classifier**: `v3` provides calibrated binary authenticity + multimodal evidence, not generator family attribution or biometric identification.
