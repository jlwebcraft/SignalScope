# SignalScope v3.2 — Commercial & Provenance Dataset Audit

**Phase**: V3.2 Research, Auditing, Dataset Discovery & Planning  
**Date**: December 8, 2026  
**Branch**: `feat/v3-2-domain-balanced-training` (branched from verified `origin/main` commit `493b77d`)  
**Production Model Preserved**: `signalscope-v2` (`224×224`, `T=0.9986`, SHA-256: `47f6b2a19d6113d25028b1434d5c830a4521830621a44f76af43acd6be55178d`)  

---

## 1. Auditing Standard & Commercial Licensing Distinction

Before selecting training sources for SignalScope as an independent commercial software product, every candidate dataset must pass a **two-layer legal & provenance audit** (consistent with [`report/v3_1_licensing_audit.md`](file:///C:/Programming/SignalScope/report/v3_1_licensing_audit.md)):

1. **Repository Metadata / Wrapper License**: The license tag on Hugging Face, GitHub, or Kaggle (`MIT`, `Apache-2.0`, `CC-BY-4.0`, `ODC-BY`, `CC0-1.0`, `GPL-3.0`, `CC-BY-NC-SA-4.0`). This often covers only the **metadata schema, annotations, or compilation script**.
2. **Underlying Media & Platform Terms**:
   - Individual copyright of underlying scraped photographs (e.g., Flickr user photos, stock sites, news charts, UI trademarks).
   - Upstream dataset terms (e.g., ImageNet non-commercial research restriction, SA-1B research-only license).
   - Stock platform Terms of Service prohibiting bulk harvesting and AI/ML training (`Unsplash`, `Pexels`, `Pixabay`).
   - Open-weight generator licenses (`Apache-2.0`, `CreativeML OpenRAIL++-M`) vs non-commercial generator weights (`FLUX.1-dev`, `SDXL-Turbo`, `SD-3.5-Large` Community License caps) and proprietary API provider TOU.

> **Policy Rule**: SignalScope V3.2 classifies any source with non-commercial (`NC`), Share-Alike (`SA`/`GPL` uncertainty on derivatives), unverified web scrapes, or platform anti-AI clauses as **EXCLUDED from commercial V3.2 training**.

---

## 2. Parvesh / COCO Provenance Resolution (Phase 1)

During the V3.1 independent audit, indexing `v3_1_external_train_pool.parquet` alongside the independent holdout revealed `414 / 500` exact `dHash = 0` collisions between `detection-datasets/coco` (`val2017`) and `Parveshiiii/AI-vs-Real`. Inspecting the training pipeline and frozen run manifests resolves this provenance conclusively:

1. **Parvesh Acquisition**: [`scripts/acquire_v3_1_train_pool.py`](file:///C:/Programming/SignalScope/scripts/acquire_v3_1_train_pool.py#L149-L168) downloaded `Parveshiiii/AI-vs-Real` (`data/train-00000-of-00005.parquet`) and indexed its rows into `v3_1_external_train_pool.parquet` as `source_dataset = "parvesh_ai_vs_real"`.
2. **Zero Training Usage Verified in Code & Saved Run Metrics**:
   - In [`model/v3_1_data.py`](file:///C:/Programming/SignalScope/model/v3_1_data.py#L366-L435), `build_v3_1_mixed_epoch_train_df()` selects external training samples exclusively from `flickr30k_train` (`1,800`), `tiny_genimage_train` real (`800`), `tiny_genimage_train` fake (`1,600`), `thermostatic_recraft3` (`300`), and `thermostatic_zimage` (`700`). It **never selects `parvesh_ai_vs_real`**.
   - Both saved run JSONs ([`exp31E_gen_diverse_fp_aware_288_results.json`](file:///C:/Programming/SignalScope/outputs/experiments/signalscope_v3_1/metrics/exp31E_gen_diverse_fp_aware_288_results.json) and [`exp31F_diverse_refined_288_results.json`](file:///C:/Programming/SignalScope/outputs/experiments/signalscope_v3_1/metrics/exp31F_diverse_refined_288_results.json)) record the exact per-epoch sample manifest (`17,200` images/epoch = `8,600` real / `8,600` fake): `cifake_32x32` (`2,600`/`2,600`), `faces_256x256` (`2,200`/`2,200`), `web_art_photos_hires` (`1,200`/`1,200`), `ext/flickr30k_train` (`1,800`/`0`), `ext/tiny_genimage_real` (`800`/`0`), `ext/tiny_genimage_fake_7gens` (`0`/`1,600`), `ext/recraft3` (`0`/`300`), `ext/z_image_turbo` (`0`/`700`).
   - Exact count of `parvesh_ai_vs_real` samples trained across `v1`, `v2`, `v3`, and `v3.1`: **`0`**.
   - [`scripts/acquire_v3_1_independent_eval.py`](file:///C:/Programming/SignalScope/scripts/acquire_v3_1_independent_eval.py#L84-L96) verified `0` SHA-256 and `0` perceptual dHash ($\le 4$) overlaps between `COCO val2017` and all datasets actually trained in `exp31E`/`exp31F`.
3. **`rapidata_57models` Granularity Caveat Confirmed**:
   - Inspecting `v3_1_independent_holdout.parquet` (`rapidata_57models`, $N=62$) shows `59` distinct `generator_family` strings: `58` families have `n = 1` sample each and `Grok Image Imagine 2.0 (Medium)` has `n = 4` samples. Therefore, `rapidata_57models` is valid only as an aggregated unseen-generator probe inside `unseen_modern_ai` ($N=777$), not for per-generator ROC-AUC claims.
4. **Action for V3.2**: Permanently exclude `parvesh_ai_vs_real` from future training/indexing (`Parveshiiii/AI-vs-Real` embeds COCO `val2017` without clear upstream media rights) and preserve `COCO val2017` strictly inside the frozen `v3_1_independent_holdout.parquet` regression suite.

---

## 3. V2 GUIE Origin, Non-Photo Behavior & Legacy Dataset Audit (Phase 2)

### 3.1 What `version-2/REAL` Actually Trained (`signalscope-v2` / `exp3_5ep`)

Inspecting [`model/dataset_splits.py`](file:///C:/Programming/SignalScope/model/dataset_splits.py#L70-L94), [`model/train_extended_experiments.py`](file:///C:/Programming/SignalScope/model/train_extended_experiments.py#L206), and [`report/additional_training_experiment.md`](file:///C:/Programming/SignalScope/report/additional_training_experiment.md#L32-L92) reveals a critical empirical nuance:

- `C:\Programming\SignalScope-data\version-2\REAL\` contained `132,528` images across `11` Google Universal Image Embedding (GUIE) categories (`12,048` each: `apparel`, `artwork`, `cars`, `dishes`, `furniture`, `illustrations`, `landmark`, `meme`, `packaged`, `storefronts`, `toys`).
- Contrary to any assumption that V2 trained on all `11` folders, `get_v2_real_samples()` explicitly **excluded `meme` and `illustrations`**, sampling `556` images from each of the `9` remaining categories (`5,004` images out of `29,762` total training images = `16.8%`), alongside `15,000` official `32×32` images (`10,000` synthetic / `5,000` real) and `9,758` paired `AIGenImages2026/train` images (`4,879` real / `4,879` synthetic).

### 3.2 Root-Cause Diagnosis: Why V2 Spared Charts & UI While Failing Modern AI & Natural Photos

| Independent Holdout Subset ($N$) | `signalscope-v2` (`224`, `T=0.9986`) | `v3.1 exp31F` (`288`, `T=0.9746`) | Diagnostic Explanation |
| :--- | :---: | :---: | :--- |
| `ui_screenshots` (`ScreenSpot`, `205`) FPR | **0.00%** (`mean_p=0.0275`) | **95.12%** (`mean_p=0.9069`) | V2 trained at `224×224` with `GaussianBlur` + `JPEGCompressionSim`, seeded with clean studio/e-commerce `packaged`, `apparel`, `artwork`, `toys`, and `32×32` real classes, producing a conservative global prior against predicting AI on clean flat regions. V3.1 trained on high-res `Tiny-GenImage` PNG AI + `Recraft-3` + `Z-Image-Turbo` with near-zero clean digital UI/chart negatives (`225`/ep generic `graphics_and_pngs` in `Hemg`), pushing crisp edges, flat fills, and clean vector typography directly into the AI manifold. |
| `charts_and_diagrams` (`ChartQAPro`, `600`) FPR | **0.17%** (`mean_p=0.0312`) | **82.33%** (`mean_p=0.7692`) | Same root cause: flat backgrounds + crisp typography/strokes triggered V3/V3.1 without matched authentic negative anchors. |
| `infographics_and_diagrams` (`InfoVQA`, `498`) FPR | **3.61%** (`mean_p=0.0874`) | **84.14%** (`mean_p=0.7651`) | Verified not a JPEG-vs-PNG header bug: `InfoVQA` and `ChartQAPro` are `100% JPEG`, yet V3.1 still triggers `82–84%` FPR; visual content domain drives the error. |
| `authentic_photo` (`COCO val2017`, `1,200`) FPR | 11.58% (`mean_p=0.1499`) | **2.58%** (`mean_p=0.0535`) | V2 lacked broad authentic camera photo diversity (`COCO`/`Flickr`), whereas V3.1 added `Flickr30k` & `Tiny-GenImage` ImageNet real photos. |
| `paintings_and_art` (`Rijksmuseum`, `396`) FPR | 21.97% (`mean_p=0.2584`) | **8.59%** (`mean_p=0.1361`) | V3.1 (`web_art_photos_hires` painting slice) generalized well on brushwork/canvas textures. |
| `Qwen-Image-2512` (`244`) AUC / Recall @ 0.50 | 0.3415 / **2.87%** (`mean_p=0.0609`) | **0.8817 / 33.61%** (`mean_p=0.3768`) | V2's conservative smoothness/clean-edge prior catastrophically missed `Qwen-Image-2512` (`AUC=0.3415`, worse than random). |

> **Core Conclusion**: V2 succeeded on charts/UI **accidentally via a conservative clean-surface prior**, at the cost of failing camera photos (`11.58%` FPR), paintings (`21.97%` FPR), and clean modern generators like `Qwen-Image-2512` (`2.87%` recall). V3.2 must learn **discriminative authenticity cues within every visual domain** rather than relying on domain-blind conservatism or domain-biased shortcuts.

### 3.3 Commercial License Audit of Legacy V1 / V2 / V3 / V3.1 Sources

| Legacy Dataset | Role in Prior Models | Upstream / Underlying Provenance | Commercial Classification for V3.2 |
| :--- | :--- | :--- | :--- |
| **`SignalScope-data/train`** (Official SIH 100k, `32×32`) | V1 baseline, V2 (`15k`) | Hackathon-provided `32×32` split (CIFAKE / CIFAR-10 & SDv1.4 derivative) | **EXCLUDED** (unclear commercial provenance; `32×32` upscaling causes resolution artifacts) |
| **`version-2/AIGenImages2026`** (`10,876`) | V2 (`9,758` train / `1,118` val) | Paired benchmark including `flux-dev`, `midjourney_v7`, `gpt-image-1/1.5`, `gemini-2.5/3-pro`, `imagen4` | **EXCLUDED** (proprietary / non-commercial generator outputs; validation leak risk) |
| **`version-2/REAL`** (GUIE 11 folders, `132,528`) | V2 (`5,004` train across 9 folders) | Derived from Kaggle GUIE multi-domain shopping/landmark/art sources (OpenImages, GLDv2, Products-10K, Shopee, MET, web scrapes) | **EXCLUDED** (composite without clean per-image commercial rights ledger) |
| **`Hemg/AI-Generated-vs-Real-Images-Datasets`** | V3 (`expB`) & V3.1 (`12k`/ep) | Unspecified repo license; mixes CIFAR-10/SD1.4, FFHQ/StyleGAN (Flickr NC/personal), watermarked stock scrapes | **EXCLUDED** (NC/unverified web-scrape risk) |
| **`TheKernel01/Tiny-GenImage`** | V3.1 (`2,400`/ep) | Explicit **`CC-BY-NC-SA-4.0`** + real subset from **ImageNet** (non-commercial research license) | **EXCLUDED** (direct `NC` + `SA` blocker) |
| **`hezarai/flickr30k-fa`** | V3.1 (`1,800`/ep) | `Apache-2.0` repo wrapper over Flickr30k (Flickr user photos restricted to non-commercial/research canonical terms) | **EXCLUDED** (underlying photo rights unclear for commercial training) |
| **`Parveshiiii/AI-vs-Real`** | Unused (indexed only) | `MIT` wrapper containing `COCO val2017` Flickr images & undocumented AI outputs | **EXCLUDED** (holdout overlap + undocumented AI/photo rights) |

---

## 4. Pretrained Backbone Provenance Audit (`convnext_tiny.in12k_ft_in1k`)

Inspecting Hugging Face model card `timm/convnext_tiny.in12k_ft_in1k` via `HfApi`:
- **Code Library (`timm`)**: **`Apache-2.0`**.
- **Model Weights Card (`timm/convnext_tiny.in12k_ft_in1k`)**: Explicitly tagged **`license: apache-2.0`** (trained by Ross Wightman on ImageNet-12k via Google TRC TPUs and fine-tuned on ImageNet-1k via Lambda Labs).
- **Upstream Dataset Nuance**: ImageNet-12k / ImageNet-1k data terms state **non-commercial research and educational use**. While weights are broadly distributed under `Apache-2.0` and standard commercial ML deployments routinely fine-tune `timm` Apache-2.0 weights (treating statistical weights as non-derivative representations), strict enterprise legal teams sometimes prefer avoiding ImageNet-1k/12k lineage.
- **V3.2 Engineering Recommendation**:
  - **Primary Path**: Fine-tune `timm/convnext_tiny.in12k_ft_in1k` (`Apache-2.0` weights) paired exclusively with commercially cleared V3.2 datasets, while explicitly documenting the ImageNet-12k/1k pretraining provenance in the commercial model card & compliance ledger.
  - **Fallback Option (Strictly Clean-Room)**: Keep an optional `--no-imagenet-pretrain` / open-data-pretrained backbone check (`OpenCLIP` / `DataComp` / `DFN` / from-scratch multi-stage pretraining on cleared `CC0`/`CC-BY` data) documented for strict enterprise customers requiring zero ImageNet weight lineage.

---

## 5. V3.2 Commercially Viable Datasets Discovery & Audit (Phase 3)

No large archives were downloaded during this research phase. All candidates below were audited via `HfApi` metadata, README cards, and primary license/TOS verification.

### 5.1 Rejected Popular Alternatives (Verified Unsuitable for Commercial V3.2)

| Candidate Source | Why It Appears Attractive | Verified Commercial Blocker |
| :--- | :--- | :--- |
| **`SA-1B` (Meta Segment Anything)** | 11M diverse high-res natural photos | **SA-1B Dataset Research License explicitly prohibits commercial use** (licensed from stock provider for research only). |
| **`Unsplash` / `Unsplash Lite`** | Clean high-res photos & portraits | Unsplash Terms & Conditions **strictly prohibit ML/AI training and dataset harvesting** via site or API. |
| **`Pexels` / `Pixabay`** | Diverse commercial-sounding photos | Third-party/automated scraping & ML training **prohibited under current Terms of Service**. |
| **`HuggingFaceM4/ChartQA`** | Standard chart benchmark (`0.96 GB`) | Hugging Face repo explicitly tagged **`license: gpl-3.0`** (copyleft uncertainty) + scraped web charts (Pew/Statista copyrights). |
| **`tasksource/ai2d`** | Science diagrams (`0.44 GB`) | Tagged **`cc-by-sa-4.0`** (Share-Alike + scraped web diagrams). |
| **`jackyhate/text-to-image-2M`** | 2M high-res AI prompts/images | Includes **`FLUX.1-dev`** outputs (`FLUX.1-dev` uses a non-commercial license). |
| **`stabilityai/sdxl-turbo`** | Fast local 1-step diffusion | Uses **Stability AI Non-Commercial Research License** (unless paid Enterprise license); prefer `sdxl-base-1.0` (`OpenRAIL++-M`) or `Sana_Sprint_1.6B` / `FLUX.1-schnell` (`Apache-2.0`). |
| **`HuggingFaceM4/WebSight v0.2`** | 1.92M rendered Tailwind UI screenshots (`317 GB`) | `v0.2` embeds dynamic **`source.unsplash.com` URLs** inside screenshots (inheriting Unsplash photos & anti-AI TOS). |

### 5.2 Cleared / Viable Authentic Media Sources (`label = 0`)

| Source / Dataset / Pipeline | Taxonomy Categories Served | Declared License & Underlying Rights Verification | Observed Full Size / Selective Subset Plan | Classification |
| :--- | :--- | :--- | :--- | :--- |
| **1. First-Party Programmatic Authentic Engine** (`Matplotlib`, `Seaborn`, `Plotly`, `Vega-Lite`, `Graphviz`, `Mermaid`, `Cartopy + Natural Earth`, `Playwright + MIT/Apache Tailwind/Tabler/Grafana UI`, `CairoSVG + Google Fonts SIL OFL + Lucide MIT`) | **Cat 5, 6, 7, 8, 9, 10** (Charts, Diagrams, Maps, UI, Infographics, Vector/Logos) | **100% First-Party Authored Code & Permissive Assets** (`MIT`, `Apache-2.0`, `BSD`, `SIL OFL 1.1`, `Natural Earth Public Domain`). Zero third-party image copyright, zero scraping TOS risk. | Generates `12,000–20,000` clean authentic renders across `320px–1920px` in `~1.5–3.0 GB` on demand (saved evenly as PNG, JPEG, WEBP). | **CLEAR (Gold Standard)** |
| **2. `allenai/pixmo-docs` (`ODC-BY`)** *(select `charts`, `diagrams`, `tables`, `other` shards)* | **Cat 5, 6, 7, 10** (Charts, Diagrams, Documents, Tables) | Repo **`ODC-BY`**, rendering code **`Apache-2.0`**. Programmatically rendered graphics (`116,814` train charts, `16,551` train diagrams, `46,518` tables). *Caveat*: prompts/code synthesized via Claude / GPT-4o-mini (note AI2 ODC-BY + upstream LLM TOU review). | Shards ~`470–497 MB` each (`~2.5 GB` for 5 selective shards). Use **only as secondary supplement** behind first-party renders. | **CONDITIONAL CLEAR (ODC-BY; review LLM TOU)** |
| **3. `HuggingFaceM4/WebSight` (`v0.1` ONLY)** | **Cat 9** (Web UI screenshots, HTML/CSS layouts) | Repo **`CC-BY-4.0`**. Unlike `v0.2`, **`v0.1` contains NO Unsplash/real stock photos** — pure HTML+CSS rendered shapes/text (`822,987` examples). | Selective `2–3` `v0.1` shards (`~0.9–1.3 GB` total) for diverse CSS UI layouts (filtering out any broken embeds). | **CONDITIONAL CLEAR (`v0.1` only; exclude `v0.2`)** |
| **4. `metmuseum/openaccess` (`CC0-1.0`)** | **Cat 1, 3, 4, 10** (Paintings, prints/engravings, sculpture/artifact studio photos, historical posters) | **`CC0-1.0` Public Domain Dedication** (`isPublicDomain == true` filter enforced row-by-row). Official Metropolitan Museum of Art Open Access program. | Full mirror `418.6 GB` (101 shards, `~137–909 MB`/shard). Fetch **`3–4` selective shards (`~1.8 GB`)** filtered by `isPublicDomain == True` and `department`/`objectName`. | **CLEAR (`CC0-1.0`)** |
| **5. `nyuuzyou/OpenGameArt-CC0` (`CC0-1.0`, `post_date < 2022-01-01`)** | **Cat 4, 10** (Digital 2D art, concept art, icons, textures, vector assets) | **`CC0-1.0`** dedicated by asset authors on OpenGameArt.org. Metadata preserves `post_date`, enabling strict **pre-diffusion temporal filtering (`post_date < 2022-01-01`)**. | `122.1 GB` across `60` zip files (`2D_Art_00.zip` `576.6 MB`, etc.). Download **`2–3` zips (`~1.5 GB`)** + `archive_index.csv` + metadata, filtered pre-2022. | **CLEAR (`CC0-1.0` + pre-2022 filter)** |
| **6. `nyuuzyou/pxhere` (`CC0-1.0`, strict pre-2022 upload filter)** | **Cat 1, 2** (Natural photos, portraits, scenes, objects across DSLR cameras) | Platform uses **`CC0-1.0`**, metadata includes upload dates / camera EXIF tags. **Crucial safeguard**: PxHere added post-2022 AI uploads, so V3.2 MUST filter **strictly `upload_date < 2022-01-01` AND valid camera EXIF where available**. | `3.79 TB` full (`1,103` tar shards). Selectively stream **`3–5` shards (`~3–4 GB`)** after verifying schema carries pre-2022 timestamp. | **CONDITIONAL CLEAR (Requires verified pre-2022 filter)** |
| **7. Official Open Images V7 (`CVDF` / `oidv7` per-image license verified)** (`finedet/openimages` metadata cross-checked vs official `image_ids_and_rotation.csv`) | **Cat 1, 2** (Diverse natural photography, human portraits, indoor/street scenes) | Official Google annotations **`CC-BY-4.0`**. Individual Flickr images carry per-row `License` URL (**`CC-BY-2.0`** or **`CC0/PDM`**). Commercial use of `CC-BY-2.0` images is legal with attribution ledger; V3.2 must store `Author`, `OriginalURL`, and `License` per row and exclude any non-CC-BY rows or broken URLs. | Full `finedet/openimages` = `596.7 GB` (`~780 MB`/shard). Fetch **`3–4` shards (`~2.8 GB`)** OR sample **`12,000` verified CC-BY-2.0 CVDF images (`~2.0 GB`)** sorted by OpenImages class labels (`Human face`, `Landscape`, `Food`, `Vehicle`, `Building`, `Animal`). | **CLEAR WITH ATTRIBUTION LEDGER (`CC-BY-2.0`)** |
| **8. US Federal Gov & Space Public Domain (`NASA Image API`, `USGS Landsat / Topo`, `Natural Earth`)** | **Cat 1, 8** (Space/earth photography, aerial landscapes, world/topo maps, coastlines) | **US Government Works — Public Domain (`17 U.S.C. § 105`)** and **Natural Earth Public Domain** (no attribution required, commercial use unrestricted). | Selective programmatic/API pull of **`2,000–3,000` scenes (`~0.8–1.2 GB`)**. | **CLEAR (Public Domain)** |
| **9. Copernicus Sentinel-2 (`EU Open Access`) & OpenStreetMap (`ODbL` Produced-Work Map Tiles)** | **Cat 8** (Satellite orthoimagery, street/transit/terrain raster maps) | Sentinel-2 is free for commercial use with attribution (`"Contains modified Copernicus Sentinel data"`). OSM map renders used as inputs to a trained classifier qualify as **Produced Work** (model weights not subject to ODbL SA; requires OSM attribution in model card). Prefer Natural Earth + USGS first for zero-SA simplicity; use OSM only with internal provenance quarantine (`not redistributed`). | Selective `500–1,500` clean tiles (`~0.2–0.5 GB`). | **CONDITIONAL CLEAR (Attribution; prefer Natural Earth PD first)** |

### 5.3 Cleared / Viable AI-Generated Sources (`label = 1`)

| Source / Open-Weight Generator | Taxonomy Categories Covered | License & Provenance | Observed Size & Selection Strategy | Commercial Classification |
| :--- | :--- | :--- | :--- | :--- |
| **1. First-Party Targeted Multi-Domain Generation via Open `Apache-2.0` / `OpenRAIL++-M` Weights** | **ALL 10 Categories** — specifically solving the severe shortage of AI **Charts (6), Diagrams (7), Maps (8), UI Screenshots (9), Infographics (5), and Logos/Flat Graphics (10)** | Local/batch synthesis from verified open weights: `black-forest-labs/FLUX.1-schnell` (`Apache-2.0`), `Tongyi-MAI/Z-Image-Turbo` (`Apache-2.0`), `Efficient-Large-Model/Sana_Sprint_1.6B_1024px` (`Apache-2.0`), `Qwen/Qwen-Image` (`Apache-2.0`), `stabilityai/stable-diffusion-xl-base-1.0` (`OpenRAIL++-M`), `PixArt-alpha/PixArt-Sigma-XL-2-1024-MS` (`OpenRAIL++-M`). | Generate **`4,000–8,000`** matched multi-domain AI images (`~1.5–2.5 GB`) across diverse styles, resolutions, and aspect ratios. *Note*: See Section 5.4 for RTX 3050 6GB local vs quantized/CPU-offload runtime constraints. | **CLEAR (1st-Party Open-Weights Outputs)** |
| **2. `Thermostatic/frontier-synthetic-images-2026` — Apache-2.0 Subsets** *(STRICTLY EXCLUDING Holdout Shards)* | **Cat 1, 2, 3, 4, 5, 10** (Photos, faces, art, stylized digital graphics/posters) | Explicitly tagged **`Apache-2.0`** per-row in `source_license`: `train-recent-Tongyi-MAI-Z-Image-Turbo.parquet` (`327.8 MB`) and `train-qwen-Qwen-Image.parquet` (`526.0 MB`, from `Qwen/Qwen-Image-Bench`). **FROZEN HOLDOUT EXCLUSION**: Do **NOT** use `Qwen-Image-2512.parquet`, `FLUX.2-klein-4B.parquet`, or `Sana_Sprint_1.6B.parquet` — those are frozen inside `v3_1_independent_holdout.parquet`! Also check `recraft3` (`CDLA-Permissive-2.0`, Rapidata) against Recraft API TOU before commercial reliance. | `~0.85 GB` for `Z-Image-Turbo` + `Qwen-Image` shards (~`2,000+` diverse prompt-grouped renders). | **CLEAR (`Apache-2.0` subsets)** |
| **3. `LukasT9/Flux-1-Schnell-Images-1k` (`Apache-2.0`) & `parrotzone/sdxl-1.0` (`OpenRAIL++`)** | **Cat 1, 2, 3, 4** (High-res diffusion generations) | Open **`Apache-2.0`** / **`OpenRAIL++`** weights & Hugging Face dataset cards; verify no prompt/image overlap against dev/holdout hashes. | Selective `1–2` shards (`~1.0–1.5 GB`). | **CLEAR** |
| **4. `poloclub/diffusiondb` (`CC0-1.0`)** *(selective 1–2 shards)* | **Cat 1, 2, 3, 4, 10** (Legacy SDv1.4/1.5 diffusion portraits, digital art, illustrations) | **`CC0-1.0`** public domain dedication; Stable Diffusion `1.x` OpenRAIL weights outputs. Useful specifically to retain generalization on **older diffusion families** without touching `Tiny-GenImage` (`NC-SA`) or `CIFAKE`. | Full archive is `7.74 TB` across `16,006` files; select only **`2` shards (`~1.0 GB`, `2,000` images)** filtered for resolution >= `256px` and `NSFW` excluded. | **CLEAR (`CC0-1.0`)** |

---

## 6. Storage Budget & Hardware Feasibility (52.52 GB Free on Drive `C:`)

Current observed disk & cache footprint (`Get-PSDrive C` + directory scan):
- **Free Space on `C:`**: `52,521,861,120` bytes (**`52.52 GB` decimal / `48.91 GiB`**).
- **Existing `C:\Programming\SignalScope-data` subdirs checked**: `dataset_cache` (`1.338 GB`), `external` (`1.021 GB`), `external_train` (`1.434 GB`), `hf_cache` (`1.278 GB`), `independent_eval` (`2.263 GB`).

| Proposed V3.2 Selective Curation Allocation | Est. Disk Footprint | Notes |
| :--- | :---: | :--- |
| Programmatic Authentic Pool (`Cat 5–10`: charts, diagrams, maps, UI, logos; ~`18k` files JPEG/PNG/WEBP) | `2.5 – 3.5 GB` | Generated directly on disk, no raw multi-GB archive bloat |
| Selective Real Natural / Faces / Art (`OpenImages CC-BY` + `Met CC0` + `pxhere pre-2022` + `OpenGameArt pre-2022` + `NASA/USGS`) | `5.0 – 6.5 GB` | Materialized into compact Parquet/WebP+JPEG unified shards after selective shard download, then delete temporary raw `.tar`/`.zip` caches |
| Cleared AI Pool (`Thermostatic Z-Image/Qwen-Image`, `DiffusionDB` 2 shards, `FLUX.1-schnell`, locally generated non-photo AI ~`6k`) | `3.0 – 4.5 GB` | Keeps `Qwen-Image-2512`, `FLUX.2-klein-4B`, `Sana-Sprint-1.6B` **100% untouched** for holdout |
| New V3.2 Domain-Balanced Independent Holdout (`~4,500–5,500` disjoint samples across Cat 1–10) | `1.5 – 2.0 GB` | Frozen read-only evaluation manifest |
| Checkpoints, Logs, OOF Calibrators, TensorBoard/Metrics (`4` experiments × `~111 MB`) | `0.8 – 1.2 GB` | Reuses ~111 MB `ConvNeXt-Tiny` weight footprint |
| **Total Incremental Peak Disk Needed (with cache cleanup)** | **`12.8 – 17.7 GB`** | Leaves **`> 34 GB` free headroom** on `C:` (safe on `52.52 GB` available) |
