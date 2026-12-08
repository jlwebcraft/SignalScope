# SignalScope v3.2 — Domain-Balanced Architecture, Sampling & Development Plan

**Phase**: V3.2 Research, Architecture Planning & Hardware Readiness Blueprint  
**Date**: December 8, 2026  
**Branch**: `feat/v3-2-domain-balanced-training` (base `origin/main` `493b77d`)  
**Status**: **Planning Complete — Ready for Data Curation & Controlled Experimentation (No Training Executed)**  

---

## 1. Phase 0 — Preserved Baseline & Production Infrastructure

All legacy checkpoints, Git history, and live production deployments remain completely untouched:

| Artifact / Deployment | Exact Version / Location | Verified Integrity & State |
| :--- | :--- | :--- |
| **Live Cloud Run Backend** | `https://signalscope-backend-780176122274.asia-south1.run.app/api/v1/info` | `model_version="signalscope-v2"`, `T=0.9986`, SHA-256 `47f6b2a19d6113d25028b1434d5c830a4521830621a44f76af43acd6be55178d` |
| **Live Frontend** | `https://sih.deskcraft.online` | `HTTP/1.1 200 OK` |
| **Production Checkpoint (`v2`)** | `checkpoints/additional_training/exp3_5ep/best_model.pt` | `111,359,988` bytes, SHA-256 `47f6b2a19d6113d25028b1434d5c830a4521830621a44f76af43acd6be55178d` |
| **V3 Candidate (`expB`)** | `outputs/experiments/signalscope_v3/checkpoints/expB_imagenet_pretrained_288/best_model.pt` | `111,358,260` bytes, SHA-256 `cd658ad8a6d9d900c6f53413b6a7339257585b6eea173be12ced6608c2c443dc` |
| **V3.1 Candidate (`exp31F`)** | `outputs/experiments/signalscope_v3_1/checkpoints/exp31F_diverse_refined_288/best_model.pt` | `111,358,260` bytes, SHA-256 `bfc66c52e527bec8a26d30d6d14d17350bbb6944a8f678b52574a66aa7e43736` |
| **Frozen Independent Holdout** | `outputs/experiments/signalscope_v3_1/manifests/v3_1_independent_holdout.parquet` | `3,676` samples — strictly read-only |
| **Historical Branches** | `main` (`493b77d`), `feat/model-v3-training` (`d189b74`), `feat/v3-release-validation` (`e7e10cc`), `feat/model-v3-1-improvements` (`980e30f`), `feat/v3-1-independent-validation` (`4217646`) | All preserved intact on local & `origin` |

---

## 2. Phase 6 — Architecture & Modeling Strategy Analysis

### 2.1 Production Compatibility Requirements
Inspecting [`app/inference/engine.py`](file:///C:/Programming/SignalScope/app/inference/engine.py#L34-L290), [`app/inference/artifacts.py`](file:///C:/Programming/SignalScope/app/inference/artifacts.py#L18-L51), [`model/architectures/convnext.py`](file:///C:/Programming/SignalScope/model/architectures/convnext.py#L14-L82), [`model/explainability/gradcam.py`](file:///C:/Programming/SignalScope/model/explainability/gradcam.py#L37-L98), [`app/api/schemas.py`](file:///C:/Programming/SignalScope/app/api/schemas.py#L8-L90), and [`Dockerfile`](file:///C:/Programming/SignalScope/Dockerfile#L5-L45), any V3.2 model must cleanly preserve:
- CPU execution inside Cloud Run (`DEVICE=cpu`, `python:3.13-slim`), single-pass + 5-transform stability latency viable under Cloud Run request timeouts.
- Native `resolve_input_size()` checkpoint resolution (`224×224`, `288×288`, `320×320`) and `ConvNeXtTinyDetector.backbone.stages[-1].blocks[-1]` Grad-CAM hook compatibility.
- Canonical binary output `logits -> sigmoid(logit / T)` mapping to [`PredictionResponse`](file:///C:/Programming/SignalScope/app/api/schemas.py) (`likely_real`, `likely_ai_generated`, `uncertain` within `0.50 ± 0.10`), plus `2D FFT` spectral cues & `StabilityTransformResult`.

### 2.2 Candidate Architecture Options Evaluated

| Option | Design Description | Strengths | Risks & Overhead | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Opt A: Single-Head `ConvNeXt-Tiny` (`288×288`)** | Existing [`ConvNeXtTinyDetector`](file:///C:/Programming/SignalScope/model/architectures/convnext.py) trained on domain-balanced, format-equalized 10-category pool (`~111.3 MB`). | **Zero API/engine risk**; drops seamlessly into `SignalScopeInferenceEngine`; verified `90.6 GPU samples/sec` (`3,844 MB` VRAM) & proven Grad-CAM hook. | Single binary bottleneck may mildly trade subtle chart-vs-AI cues for photo-vs-AI capacity without domain regularization. | **Baseline Candidate (`Exp32A` / `Exp32B`)** |
| **Opt B: Dual-Head Domain-Aware `ConvNeXt-Tiny` (`288×288`)** | Same `convnext_tiny` backbone + binary authenticity head `Linear(768, 1)` + **auxiliary 10-domain head** `Linear(768, 10)` trained via $\mathcal{L} = \mathcal{L}_{\text{auth}} + \lambda_{\text{dom}}\mathcal{L}_{\text{domain}}$ ($\lambda_{\text{dom}} \approx 0.15$). *Option*: **Domain-Conditioned Authenticity Calibration** (learned per-domain temperature / bias shift or GRL/disentanglement). | Forces penultimate features to explicitly represent domain identity (`photo` vs `chart` vs `UI`) separately from generative forensic signal; adds only **`+7,690` params (`+0.03 MB`)**; `forward(x)` still returns `(B, 1)` binary logits so `engine.py` & `Grad-CAM` stay 100% intact! | Adds minimal checkpoint metadata or thin subclass; domain head must not over-dominate $\mathcal{L}_{\text{auth}}$. | **Primary Architectural Experiment (`Exp32C`)** |
| **Opt C: Spatial + High-Pass Noise Residual Dual-Branch (`288×288`)** | Revisit `DualBranchFusionDetector` by replacing the failed `32×32` downsampled FFT branch ([`report/additional_training_experiment.md`](file:///C:/Programming/SignalScope/report/additional_training_experiment.md#L214-L221)) with **native-crop SRM high-pass residual / JPEG-artifact CNN** (`288×288` center/multi-crop) fused with `ConvNeXt-Tiny`. | Directly captures local diffusion denoising smoothness / flat digital graphic exact pixel steps without downsampling aliasing. | Increases Cloud Run CPU latency, doubles checkpoint/Grad-CAM complexity, risks re-introducing high-frequency sharpness bias on clean UI screenshots unless carefully normalized. | **Focused Ablation (`Exp32D` — adopt only if `>= +0.025` Tier 3 AUC over `Exp32C`)** |
| **Opt D: Resolution Scaling (`320×320` or `384×384`) / Patch-Tiling** | Increase spatial input to `320×320` (`bs=24`, `3,654 MB` VRAM) or `384×384` (`bs=16`, `3,428 MB` VRAM). | Preserves finer micro-typography & anti-aliasing on dense `1920×1080` UI screenshots & multi-series charts. | Observe in [`v3_hardware_benchmark.json`](file:///C:/Programming/SignalScope/outputs/experiments/signalscope_v3/audit/v3_hardware_benchmark.json): `384×384` slows GPU throughput **1.79×** (`50.6` vs `90.6` GPU samples/sec) AND multiplies Cloud Run CPU latency **~1.78×** across all 6 stability passes! **`320×320`** (`73.2`/s) is a viable mild step-up. | **Keep `288×288` default; test `320×320` or multi-scale 2-crop TTA (`global + native detail crop`) if charts/UI micro-text needs sharpness** |
| **Opt E: Multi-Modal `2D FFT` Feature Integration vs Separate Reporting** | Keep `2D FFT` + `Grad-CAM` + `Stability` as orthogonal evidence signals in [`SignalScopeInferenceEngine.analyze()`](file:///C:/Programming/SignalScope/app/inference/engine.py#L239-L310) rather than hard-gating verdicts on heuristics. | Clean modularity, interpretable UI evidence panels, zero heuristic hard-coding fragile to social compression. | None. | **Recommended Practice** |

---

## 3. Phase 7 — Sampling, Loss Weighting & Anti-Shortcut Augmentations

### 3.1 Category- & Source-Balanced Sampling (`24,000` Samples/Epoch)
Unlike V3.1 (which trained on `17,200` images/epoch with `0` charts/UI/maps and `70%` legacy `Hemg`), V3.2 draws **`24,000` images per epoch** (`12,000` Authentic / `12,000` AI) strictly from commercially cleared sources, maintaining **`50% / 50%` Real vs AI balance INSIDE EVERY SINGLE CATEGORY**:

| Cat | Domain | Real / Epoch | AI / Epoch | Total / Epoch | Share |
| :-: | :--- | :---: | :---: | :---: | :---: |
| **1** | `natural_photography` | `2,640` | `2,640` | `5,280` | `22%` |
| **2** | `portraits_and_faces` | `1,680` | `1,680` | `3,360` | `14%` |
| **3** | `paintings_and_traditional_art` | `960` | `960` | `1,920` | `8%` |
| **4** | `digital_illustrations_and_concept_art` | `960` | `960` | `1,920` | `8%` |
| **5** | `infographics_and_posters` | `960` | `960` | `1,920` | `8%` |
| **6** | `charts_and_statistical_graphs` | `1,200` | `1,200` | `2,400` | `10%` |
| **7** | `diagrams_and_technical_schemas` | `840` | `840` | `1,680` | `7%` |
| **8** | `maps_and_geospatial_visuals` | `720` | `720` | `1,440` | `6%` |
| **9** | `ui_screenshots` | `1,200` | `1,200` | `2,400` | `10%` |
| **10** | `digital_graphics_logos_typography` | `840` | `840` | `1,680` | `7%` |
| | **Total per Epoch** | **`12,000`** | **`12,000`** | **`24,000`** | **`100%`** |

Within each cell, use **deterministic cyclic shard rotation** (`_cyclic_slice_ext()` pattern from [`model/v3_1_data.py`](file:///C:/Programming/SignalScope/model/v3_1_data.py#L354-L364)) across sub-sources/generators so every epoch exposes novel combinations while keeping total epoch cost bounded.

### 3.2 Domain-Aware Augmentations & Anti-Shortcut Controls
1. **Symmetric Cross-Format Codec Normalization (Applied Equally to Real & AI)**:
   - Probabilistically transcode incoming PIL buffers before spatial transforms: `45%` `JPEG(Q=65..95)`, `25%` `WEBP(Q=75..95)`, `30%` native/lossless `PNG` — eliminating container shortcut gradients.
2. **Aspect-Preserving Dual-Scale Geometry for Structured Media (`Cat 5–10`)**:
   - Standard `RandomResizedCrop(scale=(0.5, 1.0), ratio=(0.75, 1.33))` works well for natural scenes (`Cat 1–4`), **but distorts chart gridlines, typography, and `16:9`/`9:19` UI screenshots** if squashed without padding!
   - **V3.2 Upgrade**: Split spatial sampling into `70%` **aspect-preserving square crop / pad-and-resize** (for native crisp aspect geometry on UI, charts, diagrams, maps) + `30%` moderate `RandomResizedCrop(scale=(0.75, 1.0), ratio=(0.85, 1.15))`, plus optional `720p/1080p -> 512px` screenshot downscale simulation (`BILINEAR`/`LANCZOS`/`BICUBIC` sampled uniformly across both labels).
   - **Careful Flip Gating**: Enable `RandomHorizontalFlip(p=0.5)` for `Cat 1–4`, **DISABLE horizontal flipping (`p=0.0`) for text-heavy `Cat 5–10`** (mirrored text labels in authentic charts/UI create unnatural inverted glyphs that look like diffusion gibberish!).
3. **FP-Aware & Category-Stratified Loss**:
   - Label-smoothed BCE (`smoothing = 0.02`) with controlled authentic sample emphasis (`w_real = 1.20` on structured graphic categories `Cat 5–10` and difficult photo/art cohorts, `w_fake = 1.00`), ensuring high authentic precision without harming modern AI recall.

---

## 4. Phase 8 — Hardware Feasibility & Controlled Experiment Matrix (A–D)

### 4.1 Observed Local Hardware Constraints (Verified via Benchmark & Telemetry)
- **GPU**: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6.0 GB` / `6.442 GB` reported VRAM).
- **CPU & System RAM**: `12` logical cores; **`15.23 GB` installed RAM** (`5.47 GB` free under active Windows desktop -> memory-tight!).
- **Disk Free Space (`C:`)**: **`52.52 GB` (`48.91 GiB`) free** -> selective curation plan (`12.8–17.7 GB`) fits safely with `>34 GB` remaining.
- **Measured Throughput (`outputs/experiments/signalscope_v3/audit/v3_hardware_benchmark.json` & `exp31F` JSON)**:
  - **Windows DataLoader Rule**: `num_workers = 0` (**`82.9 samples/sec`**) strongly outperforms `num_workers = 2` (`61.1/s`) and `num_workers = 4` (`39.9/s`) AND avoids Windows multi-process Arrow/Parquet RAM duplication (saving `~3–5 GB` RAM!).
  - **`288×288` VRAM (`AMP FP16`)**: `micro_batch_size = 32` uses `3,844 MB` reserved VRAM (`90.6` pure GPU samples/sec) with `grad_accum_steps = 2` (`effective_batch = 64`).
  - **`320×320` VRAM (`AMP FP16`)**: `micro_batch_size = 24` uses `3,654 MB` reserved VRAM (`73.2` GPU samples/sec), `grad_accum_steps = 3` (`effective_batch = 72`).
  - **Observed End-to-End Wall-Clock Scaling**: `exp31F` ran `17,200` samples/epoch × `4` epochs = `68,800` sample-passes in **`1,878.21 s` (`31.30 min`)**, i.e., `~469.6 s` (`7.83 min`) per epoch. Scaling proportionally to **`24,000` samples/epoch**:
    - Per epoch @ `288×288`: **`~10.9 min`** (`~54.6 min` for `5` epochs).
    - Per epoch @ `320×320`: **`~13.5 min`** (`~67.5 min` for `5` epochs).
  - **RAM Safety Rule**: Never preload multiple raw `400–800 MB` Parquet image tables simultaneously in memory (`ext_tables_cache` in `MixedV31TrainDataset`). Materialize pre-indexed, compact RGB JPEG/PNG/WEBP shard files or small `<=150 MB` category-indexed Parquet chunks + bounded LRU cache (`max 2` open tables) so peak RAM stays **`< 2.5 GB`**.

### 4.2 Local AI Generation Feasibility on `RTX 3050 6GB`
For generating targeted non-photo AI renders (`Cat 5–10`: charts, UI, diagrams, maps, logos, infographics):
- `Tongyi-MAI/Z-Image-Turbo` / `FLUX.1-schnell` / `Qwen-Image` / `SDXL-1.0`: Full BF16 weights exceed `6 GB` VRAM without CPU model offloading or 4-bit quantization (`enable_sequential_cpu_offload()` / NF4 diffusers, ~`15–45 s/image` locally = ~`12–30 hours` per `3,000` images locally).
- `Efficient-Large-Model/Sana_Sprint_1.6B_1024px` (`Apache-2.0`, 1–4 step linear attention transformer, 1.6B DiT) fits comfortably with sequential offload / FP16 on 6 GB VRAM (`~4–10 s/image`).
- **Practical Synthesis Plan**: Combine HF existing `Apache-2.0` shards (`Thermostatic` `Z-Image-Turbo` + `Qwen-Image` + `LukasT9/Flux-1-Schnell-Images-1k` + `poloclub/diffusiondb` `CC0`) for natural/art/portraits (`Cat 1–4`) + targeted batch synthesis (`~3,000–4,500` domain-specific `Cat 5–10` renders across `Sana_Sprint_1.6B`, `SDXL-base-1.0`, and `Z-Image-Turbo` / `FLUX.1-schnell` NF4 quantized or cloud Colab/Kaggle T4 batch job if available).

### 4.3 Controlled Staged Experiments (`Exp32A` – `Exp32D`)

All 4 runs train from clean `timm/convnext_tiny.in12k_ft_in1k` (`Apache-2.0` pretrained weights — **zero warm-start from NC-tainted `v1`/`v2`/`v3`/`v3.1` weights!**) using `AdamW` (`lr=3e-5`, cosine warmup, `weight_decay=1e-2`), `AMP`, `num_workers=0`, `seed=42`, `5` epochs (`early stopping patience = 2`):

| Experiment | Architecture & Input | Data & Aug / Loss Configuration | Est. Runtime (5 ep) | Scientific Question Answered |
| :--- | :--- | :--- | :---: | :--- |
| **`Exp32A`** *(Data Isolation Baseline)* | Single-head `ConvNeXt-Tiny` (`288×288`, `bs=32×2`) | Clean V3.2 10-category `24k`/ep pool, **minimal baseline aug** (no codec equalization, `RandomHorizontalFlip` enabled only on photos, unweighted `BCE`) | `~55 min` | Measures baseline gain purely from clean commercial 10-domain data before equalization/loss engineering |
| **`Exp32B`** *(Format-Equalized Domain Candidate)* | Single-head `ConvNeXt-Tiny` (`288×288`, `bs=32×2`) | `24k`/ep pool + **Symmetric Codec Equalization (`JPEG/WEBP/PNG`)** + **Aspect-Safe Dual-Scale Crops (`hflip=0` on `Cat 5–10`)** + Label-Smoothed FP-Aware BCE (`w_real=1.20`) | `~58 min` | Tests whether codec normalization + graphic-safe geometry eliminates UI/chart FPs while retaining `>= 0.91` Photo-vs-AI AUC |
| **`Exp32C`** *(Dual-Head Domain Disentanglement)* | **Dual-Head `MultiTaskDomainConvNeXt`** (`288×288`, `768 -> 1 + 10`) | Identical data, codec equalization & transforms as `Exp32B`, adding auxiliary 10-domain CrossEntropy head ($\lambda_{\text{dom}}=0.15$) | `~59 min` | Tests whether explicit domain disentanglement reduces cross-domain negative transfer & lowers worst-category FPR |
| **`Exp32D`** *(Resolution / Residual Branch Ablation)* | Winner of `B/C` upgraded to **`320×320` (`bs=24×3`)** OR **Spatial + High-Pass Patch Residual Dual-Branch (`288×288`)** | Same recipe as winner of `B/C`; selected after inspecting `B` & `C` Tier 1 micro-typography error logs | `~70 min` | Determines whether extra spatial resolution (`320px`) or local pixel-residual features improve dense UI & `Qwen-Image` detection |

*Total 4-experiment GPU compute budget: **`~4.0–4.2 hours` total** on existing RTX 3050 6GB (`< 5` hours wall-clock across all ablations).*

---

## 5. Governance, Safety & Training-Readiness Assessment (Phases 10–12)

### 5.1 Pre-Training Checklist Before Executing Any Training Script
1. **Clean Data Acquisition Scripts**: Implement `scripts/acquire_v3_2_commercial_pool.py` + `scripts/generate_v3_2_programmatic_domains.py` with **per-item `source_license`, `source_url`, `creation_date / post_date`, `sha256`, `dhash`, `width`, `height`, `format`, and `domain_category` logged in Parquet**.
2. **Temporal Pre-2022 Filtering**: Enforce `post_date < 2022-01-01` for `OpenGameArt-CC0` and `pxhere` authentic pools (and verify `EXIF` presence where applicable).
3. **Holdout Quarantine Lock**: Run automated `SHA-256` & `64-bit dHash <= 4` verification blocking any overlap with `v3_1_independent_holdout.parquet` (`3,676`), `eval_locked` (`22,663`), `v3_1_external_benchmark` (`7,036`), and new `v3_2_domain_holdout`.
4. **Zero Contaminated Warm-Start**: Initialize all V3.2 candidates directly from `timm/convnext_tiny.in12k_ft_in1k` (`Apache-2.0`), **NOT** from `v2` (`GUIE`/`CIFAKE`), `v3` (`Hemg`), or `v3.1` (`Tiny-GenImage` `CC-BY-NC-SA-4.0`) weights.
5. **Production Protection**: Never overwrite `MODEL_REGISTRY["signalscope-v2"]`, Cloud Run env vars, or Vercel frontend until post-training Tier 2 + Tier 3 Promotion Gates (`G1–G13`) are 100% passed and signed off.

### 5.2 Go / No-Go Recommendation

> **RECOMMENDATION: GO FOR V3.2 CONTROLLED DATA CURATION & TRAINING PHASE**
>
> All research, provenance verification (`Parvesh/COCO` & `V2 GUIE` resolved), commercial dataset discovery (`CC0`/`PD`/`CC-BY-2.0`/`Apache-2.0`/first-party programmatic sources audited, non-commercial traps like `SA-1B`, `Unsplash`, `Pexels`, `ChartQA GPL-3.0`, `Tiny-GenImage NC-SA` explicitly excluded), 10-category domain taxonomy, format-neutral sampling & augmentation plan, hardware feasibility (`RTX 3050 6GB`, `15.23 GB RAM`, `52.52 GB` disk free), and blind evaluation gates (`G1–G13`) are fully specified.
>
> **Next Execution Phase (Pending Explicit Approval to Start Data Curation / Training)**:  
> Implement and run programmatic authentic generation + selective Hugging Face / CVDF ingestion (keeping disk `<= 18 GB`), freeze `v3_2_domain_holdout.parquet`, verify zero leakage, and run `Exp32A` -> `Exp32D` sequentially.
