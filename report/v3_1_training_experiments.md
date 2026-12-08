# SignalScope v3.1 — Controlled Training Experiments Report

**Date**: December 8, 2026  
**Branch**: `feat/model-v3-1-improvements`  
**Runner**: [`model/train_v3_1_experiments.py`](../model/train_v3_1_experiments.py) | Data Pipeline: [`model/v3_1_data.py`](../model/v3_1_data.py)  
**Hardware**: NVIDIA GeForce RTX 3050 6GB Laptop GPU (`4,322–4,440 MB` peak reserved VRAM), AMD Ryzen 5 8645HS, 16 GB RAM, Windows 11 (`signalscope` Conda environment, PyTorch `2.6.0+cu124`, `timm 1.0.29`).  
**Baseline Anchor**: `expB_imagenet_pretrained_288` (`signalscope-v3-candidate`, SHA-256: `cd658ad8a6d9d900c6f53413b6a7339257585b6eea173be12ced6608c2c443dc`). Production `signalscope-v2` remained untouched throughout.

---

## 1. Shared Experimental Protocol

- **Architecture & Input Resolution**: `ConvNeXtTinyDetector` (`convnext_tiny.in12k_ft_in1k`), `288 × 288`.
- **Precision & Optimization**: AMP FP16, `micro_batch_size=32`, `grad_accum_steps=2` (effective batch `64`), `AdamW` (`weight_decay=1e-2`), `CosineAnnealingLR(eta_min=1e-6)`, `clip_grad_norm_(1.0)`, `num_workers=0`, deterministic `seed=42`.
- **Strict Clean Cohort Isolation**: `composite_faces_600x600` excluded `100%` from binary AI-vs-Real training in all runs (`0` samples). Validation early stopping uses strictly in-scope `val` (`n=4,145`); `eval_locked` and all `7,036` external benchmark images were never accessed during training or checkpoint selection.
- **Per-Epoch Sampling**:
  - `exp31A`–`exp31D` (`16,800` samples/epoch = `8,400` Real / `8,400` Fake): `cifake_32x32` (`3,600`R/`3,600`F), `faces_256x256` (`3,200`R/`3,200`F), `web_art_photos_hires` (`1,600`R/`1,600`F balanced 50/50 within `general_photos` `800/800`, `paintings` `300/300`, `graphics_and_pngs` `300/300`, `landscapes` `200/200`).
  - `exp31E` & `exp31F` (`17,200` samples/epoch = `8,600` Real / `8,600` Fake): clean `Hemg` (`12,000`/epoch: `2,600/2,600` CIFAKE, `2,200/2,200` faces, `1,200/1,200` subcategory-balanced web) + disjoint external train pool (`5,200`/epoch: `1,800` `flickr30k_train` Real, `800` `tiny_genimage_train` Real, `1,600` `tiny_genimage_train` 7-generator Fake, `300` `recraft3`, `700` `z-image-turbo`).

---

## 2. Experiment Matrix & Outcomes

| Exp ID | Init Checkpoint | Augmentation | Loss / Weights | LR / Max Ep | Best Ep | Dur (s) | Peak VRAM | Val Macro AUC | Val Mean FPR | Best Checkpoint SHA-256 (prefix) |
| :--- | :--- | :--- | :--- | :---: | :---: | ---: | ---: | :---: | :---: | :--- |
| **`exp31A`** | `v3 ExpB` warm-start | `standard` | `BCE` / uniform | `1.5e-5` / 4 | 2 | 1,586.75 | 4,440 MB | 0.9711 | 0.0668 | `768f2d20ac5a` |
| **`exp31B`** | `ImageNet-12k->1k` | `standard` | `BCE` / uniform | `3.0e-5` / 5 | 5 | 2,005.35 | 4,322 MB | 0.9718 | 0.0723 | `b887281a0b7d` |
| **`exp31C`** | `ImageNet-12k->1k` | `photo_resilient` | `BCE` / uniform | `3.0e-5` / 5 | 5 | 2,229.57 | 4,322 MB | **0.9777** | 0.0696 | `41c42eb4a60b` |
| **`exp31D`** | `ImageNet-12k->1k` | `standard` | Smooth `0.04` + `fp_aware` | `3.0e-5` / 5 | 5 | 2,085.17 | 4,322 MB | 0.9751 | 0.0932 | `98736e68f010` |
| **`exp31E`** | `ImageNet-12k->1k` | `format_debiased_resilient` | Smooth `0.03` + `fp_aware` | `3.0e-5` / 5 | 2 *(early)* | 1,846.39 | 4,322 MB | 0.9676 | **0.0374** | `eb66fcb48f71` |
| **`exp31F`** | **`exp31C` warm-start** | `format_debiased_resilient` | Smooth `0.02` + `fp_aware` | `2.0e-5` / 4 | **4** | 1,878.21 | 4,440 MB | **0.9757** | **0.0479** | **`bfc66c52e527`** |

*(Exact SHA-256 of winning candidate `exp31F_diverse_refined_288`: `bfc66c52e527bec8a26d30d6d14d17350bbb6944a8f678b52574a66aa7e43736`, `111,358,260` bytes.)*

---

## 3. Epoch Histories & Key Experimental Insights

### A. Why `exp31A`–`exp31D` Improved Internal Precision Yet Missed Unseen Generators
- `exp31A` (`ep2`): `TrLoss 0.0650 | ValLoss 0.1018 | MacroAUC 0.9711 | cifake 0.9973 (fpr=0.018), faces 0.9977 (0.006), web 0.9184 (0.176)`. Cut internal FPR cleanly, but stayed bounded by `Hemg`'s narrow generator variety.
- `exp31B` (`ep1->5`): Monotonically improved `MacroAUC` (`0.9516 -> 0.9718`) and lifted internal `eval_locked` `web_art_photos_hires` AUC to `0.9756` (`general_photos 0.9907`), proving removing Photoshop face splices and balancing web subcategories cleans up high-res priors.
- `exp31C` (`ep1->5`): Adding controlled `ResizeDownUpSim(0.68-0.90)` and `ScreenshotSimTransform(BoxBlur+JPEG)` pushed `MacroAUC` to **`0.9777`** (`ValLoss 0.0844`, `web_art val AUC 0.9368`, `cifake 0.9984`).
- `exp31D` (`ep1->5`): `label_smoothing=0.04` + `fp_aware` loss weighting achieved strong ranking (`MacroAUC 0.9751`), though smoothed logits caused a `<1.0` calibration temperature (`T=0.7796`) on uncalibrated raw logits.

### B. Solving Early Stopping & Combining Representation (`exp31E` -> `exp31F`)
- In **`exp31E`**, early stopping used `MacroAUC - 0.10 * MeanFPR` at raw threshold `0.50`. Small-sample `web_art` validation jitter (`n=68` reals: `fpr` moved `0.044 -> 0.250` while `ValLoss` kept falling `0.1714 -> 0.1148`) froze `exp31E` at Epoch 2—already achieving `0.9626` external cross-generator AUC and `0.56%` Flickr30k FPR, but slightly under-trained on internal `cifake`/`faces`.
- **`exp31F`** resolved both constraints simultaneously: warm-starting from `exp31C`'s clean `photo_resilient` representation with threshold-invariant checkpoint selection (`MacroAUC - 0.15 * ValLoss`) over the generator-diverse + authentic-photo pool:
  - Ep 1 (`468.9s`): `TrLoss=0.2097 | ValLoss=0.1154 | MacroAUC=0.9727 | MeanFPR=0.0776`
  - Ep 2 (`468.8s`): `TrLoss=0.1449 | ValLoss=0.1109 | MacroAUC=0.9719 | MeanFPR=0.0901`
  - Ep 3 (`472.3s`): `TrLoss=0.1218 | ValLoss=0.1137 | MacroAUC=0.9753 | MeanFPR=0.0926`
  - **Ep 4 (`467.1s`): `TrLoss=0.1033 | ValLoss=0.0779 | MacroAUC=0.9757 | MeanFPR=0.0479`** (`cifake 0.9984 [fpr=0.020]`, `faces 0.9948 [fpr=0.006]`, `web_art 0.9339 [fpr=0.118]`)
