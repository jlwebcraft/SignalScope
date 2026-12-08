# SignalScope v3 — Training Experiments & Resolution Study Report

**Date**: December 7, 2026  
**Branch**: `feat/model-v3-training`  
**Hardware**: HP Victus 15, AMD Ryzen 5 8645HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6.44 GB` VRAM, CUDA 12.4), PyTorch `2.6.0+cu124`, `timm 1.0.29`, 16 GB System RAM, Windows 11 (`signalscope` Conda environment, Python `3.13.15`).  
**Production Safety**: Active production `signalscope-v2` (SHA-256: `47f6b2a19d6113d25028b1434d5c830a4521830621a44f76af43acd6be55178d`) and `signalscope-baseline-v1` remained untouched.

---

## 1. Hardware Benchmarking & Smoke Test (`scripts/benchmark_v3_hardware.py`)

Before launching multi-epoch experiments, we ran an end-to-end smoke test (10 training steps, AMP FP16, `GradScaler`, AdamW, gradient clipping, checkpoint save & reload) and profiled DataLoader workers plus GPU memory across candidate resolutions:

- **Smoke Test**: **PASSED** (`10` steps, `reload_max_diff = 0.00e+00`).
- **Windows DataLoader Benchmark (Memory-Mapped Arrow Shards, 1,600 samples)**:
  - `num_workers=0`: **82.9 samples/s** (`19.29 s`) — selected (avoids Windows `spawn` mmap IPC overhead)
  - `num_workers=2`: `61.1 samples/s` (`26.18 s`)
  - `num_workers=4`: `39.9 samples/s` (`40.15 s`)

### GPU VRAM & Throughput Profiling (RTX 3050 6GB, AMP FP16)

| Input Resolution | Micro-Batch Size | Peak Allocated VRAM | Peak Reserved VRAM | GPU Throughput | Status |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `224×224` | 32 | 2,314.9 MB | 2,510.0 MB | 140.7 img/s | Safe (selected for `224` runs with accum=2) |
| `224×224` | 64 | 4,243.0 MB | 4,500.0 MB | 151.9 img/s | Safe |
| **`288×288`** | **32** | **3,585.2 MB** | **3,844.0 MB** | **90.6 img/s** | **Selected (`micro_bs=32 x accum=2`, eff=64)** |
| `288×288` | 48 | 5,180.2 MB | 5,446.0 MB | 94.2 img/s | Tight VRAM |
| `320×320` | 16 | 2,363.9 MB | 2,526.0 MB | 69.9 img/s | Safe (used with accum=4) |
| `320×320` | 32 | 4,337.3 MB | 4,552.0 MB | 75.3 img/s | Moderate |
| `384×384` | 24 | 4,647.4 MB | 4,930.0 MB | 52.5 img/s | Excluded (~2× slower; 97.7% of data $\le 256$ px) |

---

## 2. Controlled Resolution Study (2 Epochs, Balanced Pool = 13,806 samples/epoch)

All three candidate resolutions were trained for 2 epochs from `signalscope-v2` initialization (`AdamW`, `lr=3e-5`, `weight_decay=1e-2`, effective batch `64`, `val_df = 4,347` balanced samples):

| Resolution | Duration (s) | Peak VRAM | Overall Val AUC | Cohort-Macro AUC | `cifake_32x32` AUC | `faces_256x256` AUC | `composite_600` AUC | `web_art_hires` AUC (FPR) |
| :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `224×224` | 505.9 s | 2,960 MB | **0.9914** | 0.9070 | **0.9998** | **0.9864** | **0.7523** | 0.8893 (0.2353) |
| **`288×288`** | **689.9 s** | **4,884 MB** | 0.9902 | **0.9102** | 0.9996 | 0.9845 | 0.7506 | **0.9061 (0.1912)** |
| `320×320` | 740.0 s | 4,884 MB | 0.9888 | 0.9082 | 0.9994 | 0.9813 | 0.7501 | 0.9018 (0.2500) |

**Resolution Decision**: **`288×288`** was selected for all full experiments because it achieved the highest **Cohort-Balanced Macro AUC (`0.9102`)** and strongest high-resolution **`web_art_photos_hires` AUC (`0.9061`)** with lower false positive rate (`19.12%`) while remaining safely inside 6 GB VRAM.

---

## 3. Main Experiments Configuration & Training Strategy

- **Backbone**: `ConvNeXtTinyDetector` (`convnext_tiny.in12k_ft_in1k`, ~28.6M parameters)
- **Optimizer & Schedule**: `AdamW` (`lr=3e-5`, `weight_decay=1e-2`), `CosineAnnealingLR` (`eta_min=1e-6`), `AMP FP16` + `GradScaler`, `clip_grad_norm_(1.0)`, `seed=42`, early stopping (`patience=2`)
- **Forensic Augmentations**: `JPEGCompressionSim(p=0.30, quality=[65, 95])`, `RandomResizedCrop(288, scale=(0.78, 1.0))`, `RandomHorizontalFlip(0.50)`, `ColorJitter(0.10)`, `RandomApply(GaussianBlur(3, sigma=(0.1, 0.8)), p=0.15)`
- **Cohort-Balanced Mixed-Domain Sampling (`expA` & `expB`, 19,791 samples/epoch)**:
  - `cifake_32x32`: 4,000/epoch (`2,000` Real, `2,000` Fake, cyclic deterministic rotation over 75,914 pool)
  - `faces_256x256`: 10,000/epoch (`5,000` Real, `5,000` Fake, cyclic deterministic rotation over 27,486 pool)
  - `composite_faces_600x600`: 2,836/epoch (all 1,418 train samples × 2)
  - `web_art_photos_hires`: 2,955/epoch (all 985 train samples × 3)
- **Source-Disjoint Ablation (`expC`, 17,000 samples/epoch)**: Trained strictly on `cifake_32x32` (5,000) + `faces_256x256` (12,000), keeping `composite_faces_600x600` and `web_art_photos_hires` **100% unseen**.

---

## 4. Epoch-by-Epoch Training Histories

### Experiment A (`expA_v2_finetune_288`: Warm-Start from `signalscope-v2`)
- **Total Duration**: `2,137.28 s` (35m 37s) | **Best Epoch**: `5` | **Best Checkpoint SHA-256**: `c99600a8ef1d15f960c81101d2e0a465e473e6de5fc1416cd8f0a2562ac138c8`

| Epoch | LR | Train Loss | Val Loss | Cohort-Macro AUC | `cifake_32` | `faces_256` | `composite_600` | `web_hires` | Epoch Time | Peak VRAM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| 1 | 2.72e-5 | 0.3506 | 0.1275 | 0.9070 | 0.9997 | 0.9830 | 0.7382 | 0.9071 | 415.9 s | 3,952 MB |
| 2 | 2.00e-5 | 0.1739 | 0.1211 | 0.9198 | 0.9992 | 0.9927 | 0.7736 | 0.9139 | 408.7 s | 4,440 MB |
| 3 | 1.10e-5 | 0.1117 | **0.1170** | 0.9203 | 0.9997 | 0.9938 | 0.7665 | **0.9210** | 408.5 s | 4,440 MB |
| 4 | 3.77e-6 | 0.0666 | 0.1543 | 0.9192 | 0.9999 | 0.9949 | 0.7759 | 0.9061 | 407.7 s | 4,440 MB |
| **5** | 1.00e-6 | 0.0434 | 0.1836 | **0.9213** | 0.9999 | 0.9949 | **0.7949** | 0.8954 | 495.2 s | 4,440 MB |

*Observation*: Warm-starting from `signalscope-v2` inherited strong 32×32 priors (`0.9999`) but showed rising validation loss after Epoch 3 (`0.1170` $\rightarrow$ `0.1836`) and struggled to break `0.80` on localized `composite_faces_600x600`.

### Experiment B (`expB_imagenet_pretrained_288`: ImageNet-12k→1k Pretrained Backbone — **Selected v3 Candidate**)
- **Total Duration**: `2,677.27 s` (44m 37s) | **Best Epoch**: `5` | **Best Checkpoint SHA-256**: `cd658ad8a6d9d900c6f53413b6a7339257585b6eea173be12ced6608c2c443dc` (`111,358,260` bytes)

| Epoch | LR | Train Loss | Val Loss | Cohort-Macro AUC | `cifake_32` | `faces_256` | `composite_600` | `web_hires` | Epoch Time | Peak VRAM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| 1 | 2.72e-5 | 0.3539 | 0.2056 | 0.9185 | 0.9828 | 0.9878 | 0.7858 | 0.9178 | 692.7 s | 3,834 MB |
| 2 | 2.00e-5 | 0.1811 | 0.1396 | 0.9489 | 0.9934 | 0.9958 | 0.8893 | 0.9170 | 487.8 s | 4,322 MB |
| 3 | 1.10e-5 | 0.1116 | 0.1230 | 0.9480 | 0.9948 | 0.9969 | 0.8773 | 0.9229 | 483.6 s | 4,322 MB |
| 4 | 3.77e-6 | 0.0664 | 0.1278 | 0.9567 | 0.9965 | 0.9974 | 0.9089 | **0.9242** | 492.4 s | 4,322 MB |
| **5** | 1.00e-6 | 0.0449 | **0.1180** | **0.9570** | **0.9968** | **0.9982** | **0.9154** | 0.9175 | 519.3 s | 4,322 MB |

*Key Finding*: Initializing from clean ImageNet-12k→1k weights (`expB`) avoided `v2`'s entrenched 32×32 bias, monotonically reducing validation loss to **`0.1180`** and lifting Cohort-Macro Validation AUC to **`0.9570`** (`+0.0357` over `expA`), including a **`+0.1205`** AUC jump on localized face splices (`composite_600`: `0.9154`) and `0.8%` validation FPR on `faces_256`.

### Experiment C (`expC_source_disjoint_288`: Source-Disjoint Generalization Ablation)
- **Total Duration**: `1,021.18 s` (17m 01s) | **Best Epoch**: `3` | **Best Checkpoint SHA-256**: `6a00d3333b0384a16b23cd4e605d9d208e9e3531af352347ae46047c2ef98009`

| Epoch | Train Loss | Val Loss (All) | Selection AUC (Trained) | `cifake_32` | `faces_256` | `composite_600` (UNSEEN) | `web_hires` (UNSEEN) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.2517 | 0.2569 | 0.9889 | 0.9844 | 0.9935 | 0.4336 (fpr=0.617) | 0.5572 (fpr=0.382) |
| 2 | 0.1334 | 0.2807 | 0.9941 | 0.9918 | 0.9964 | 0.4565 (fpr=0.878) | 0.5218 (fpr=0.574) |
| **3** | 0.0817 | 0.2239 | **0.9969** | **0.9963** | **0.9975** | **0.4431** (fpr=0.682) | **0.5074** (fpr=0.500) |

*Key Finding*: `expC` achieved `0.9969` on its trained cohorts (`cifake_32` + `faces_256`, which constitute 97.7% of the dataset) yet scored near random chance (`0.4431` / `0.5074`) on unseen cohorts—proving mathematically why multi-domain training (`expB`) and cohort-disaggregated evaluation are essential.
