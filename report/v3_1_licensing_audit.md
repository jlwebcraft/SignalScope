# SignalScope v3.1 — Commercial & Research Dataset Licensing Audit

**Audit Date**: December 8, 2026  
**Audit Branch**: `feat/v3-1-independent-validation`  
**Audited Candidate**: `signalscope-v3.1-candidate` (`exp31F_diverse_refined_288`, SHA-256: `bfc66c52e527bec8a26d30d6d14d17350bbb6944a8f678b52574a66aa7e43736`)

---

## 1. Auditing Standard & Scope Limitation

Dataset repository licenses (declared on HuggingFace Hub or GitHub cards) govern the curated archive, metadata schema, and annotations—**they do not automatically grant copyright clearance for every underlying web-scraped or user-contributed photograph**. Commercial software distribution and model-weights redistribution require distinguishing repository wrappers from upstream media rights, non-commercial clauses, and share-alike triggers. This report classifies each dataset empirically based on inspected repository metadata (`dataset_info.json`, HF Hub `tags`, and README cards) without making formal legal counsel claims.

---

## 2. Classification of All Training Datasets Used in `exp31F`

| Dataset & Shards | Role in `exp31F` | Repository Declared License | Underlying Media Provenance & Terms | Commercial Training Classification |
| :--- | :--- | :--- | :--- | :---: |
| **`TheKernel01/Tiny-GenImage`** (`train-00000`, `1,000` Real + `1,000` AI; `validation-00000`) | External multi-gen train (`1,600`/ep) + real (`800`/ep) | **`CC-BY-NC-SA-4.0`** | Real subset sourced from **ImageNet** (non-commercial research license) + GenImage outputs (`ADM`, `BigGAN`, `GLIDE`, `Midjourney`, `SD15`, `VQDM`, `Wukong`) | **NOT SUITABLE FOR COMMERCIAL TRAINING** |
| **`Hemg/AI-Generated-vs-Real-Images-Datasets`** (`cifake_32x32`, `faces_256x256`, `web_art_photos_hires`) | Core `12,000`/ep internal pool (`v3` & `v3.1`) | **Unspecified (`""` in `dataset_info.json`, no HF license tag)** | Composite scrape combining CIFAR-10 / SDv1.4 (CIFAKE, MIT wrapper), Kaggle 140k Faces (FFHQ/StyleGAN — Flickr images subject to original creator CC/copyright), Yonsei Composites, and web-scraped stock/artwork (includes watermarked Shutterstock/stock URLs in filenames) | **NOT SUITABLE FOR COMMERCIAL TRAINING** / **REQUIRES VERIFICATION** |
| **`hezarai/flickr30k-fa`** (`train-00000`, `4,163` Real) | External authentic photos (`1,800`/ep) | **`Apache-2.0`** *(repo wrapper)* | Underlying **Flickr30k** corpus consists of Flickr user photographs governed by Flickr API Terms of Use & individual photographer licenses (research-only canonical distribution), NOT Apache-2.0 photo grants | **NOT SUITABLE FOR COMMERCIAL TRAINING** *(unless individually cleared)* |
| **`Thermostatic/frontier-synthetic-images-2026`** — `recraft3-00000..00014` (`108` Fake) | External modern generator (`300`/ep) | **`CDLA-Permissive-2.0`** (upstream Rapidata) | Synthetic renders generated from user prompts; note Recraft API terms & upstream Rapidata CDLA-Permissive-2.0 | **REQUIRES VERIFICATION** |
| **`Thermostatic/frontier-synthetic-images-2026`** — `Tongyi-MAI-Z-Image-Turbo` (`250` Fake) | External modern generator (`700`/ep) | **`Apache-2.0`** | Locally generated from pinned public Apache-2.0 open-weights checkpoint (`Tongyi-MAI/Z-Image-Turbo`); provenance & hashes pinned | **CLEAR** *(Apache-2.0 synthetic checkpoint renders)* |

### Summary of Findings Across Remaining Repo/Evaluation Sources
- **`Rapidata/700k_Human_Preference_Dataset_FLUX_SD3_MJ_DALLE3`**: Repo license **`CDLA-Permissive-2.0`**. Evaluated only (`0` training usage). Downstream commercial use of `dalle-3` or `flux` outputs remains subject to generator provider terms (`Black Forest Labs` FLUX.1-dev vs Schnell, OpenAI terms). Classify: **REQUIRES VERIFICATION**.
- **`Parveshiiii/AI-vs-Real`**: Repo declares **`MIT`**, underlying web-image copyrights undocumented (`unused` in `exp31F`). Classify: **REQUIRES VERIFICATION**.
- **Newly Inspected Evaluation Sources (`feat/v3-1-independent-validation`)**:
  - `detection-datasets/coco` (COCO `val2017`): COCO annotations CC-BY-4.0; images subject to Flickr photographer licenses (`REQUIRES VERIFICATION` for commercial training; standard research evaluation).
  - `thers2m/rijksmuseum_painting_dataset`: No HF license tag (`unknown`); Rijksmuseum public-domain Open Data policy applies to PD paintings (`REQUIRES VERIFICATION`).
  - `vidore/infovqa_test_subsampled_beir`: DocVQA/InfoVQA public web infographics (`REQUIRES VERIFICATION`, evaluation only).
  - `ahmed-masry/ChartQAPro`: Repo **`MIT`** (`REQUIRES VERIFICATION` for underlying news/web chart copyrights; evaluation only).
  - `bevaya/ScreenSpot`: Repo **`Apache-2.0`** (`REQUIRES VERIFICATION` for captured OS/website UI trademarks; evaluation only).
  - `Thermostatic/Qwen-Image-2512` & `Sana_Sprint_1.6B`: Pinned open **`Apache-2.0`** checkpoints (`CLEAR` for synthetic training/eval).

---

## 3. Impact of Non-Commercial & Share-Alike Clauses on `exp31F`

1. **Direct Blocker for Commercial Weight Redistribution (`CC-BY-NC-SA-4.0`)**:
   - Because `exp31F_diverse_refined_288` trained on `TheKernel01/Tiny-GenImage` (`CC-BY-NC-SA-4.0`), commercial deployment or closed-weights product redistribution of **`exp31F` directly conflicts with both `NC` (NonCommercial) and `SA` (ShareAlike)** terms—and additionally inherits ImageNet's non-commercial photo restriction plus `Hemg`'s unspecified web-scrape provenance and `Flickr30k`'s research-only underlying photo terms.
2. **Comparison vs. Active Production `signalscope-v2`**:
   - Active production `signalscope-v2` ALSO used CIFAKE + Kaggle GUIE/web-derived datasets and therefore remains an R&D / non-commercial prototype checkpoint until trained strictly on commercially cleared sources.

---

## 4. Clean Commercial-Safe Retraining Strategy (No Retraining Executed Yet)

To produce a **legally clear commercial v3.2 / v4 release** without changing SignalScope's architecture (`ConvNeXt-Tiny @ 288×288`) or cohort-balanced recipe:

1. **Authentic Real Photography Pool (`CLEAR` / Explicitly Licensed)**:
   - Acquire images with verified **`CC0-1.0` Public Domain** or explicit permissive commercial licenses (`Open Images` CC-BY 2.0 verified subset filtered strictly by original `License == CC0 / PDM / CC-BY`, **Met Museum Open Access `metmuseum/openaccess` [`CC0-1.0`]**, **SA-1B / Pixabay-CC0 / Unsplash official commercial API partnership**, or **first-party captured RAW/camera smartphone & DSLR photos**).
   - Explicitly record per-image `source_license` (`CC0-1.0`, `CC-BY-4.0`, `first_party`) in the training manifest and drop all `ImageNet` (`NC`), `Flickr30k` (`research`), `FFHQ` (`CC-BY-NC-SA`), and unverified `Hemg` web scrapes.
2. **Authentic Graphics, Diagrams, UI & Art Pool (`CLEAR`)**:
   - Use verified **`CC0-1.0`** museum scans (`metmuseum/openaccess`) for paintings, self-rendered or permissive synthetic/open-chart graphics (`ChartQAPro MIT` / clean Matplotlib/SVG renders) for infographics, and clean OSS UI renders (`Apache-2.0` Playwright renders) for screenshots.
3. **Synthetic AI-Generated Pool (`CLEAR`)**:
   - Generate or ingest strictly **Apache-2.0 / MIT / CDLA-Permissive-2.0 open-weights model outputs**:
     - `Thermostatic/frontier-synthetic-images-2026` (`Qwen-Image-2512`, `Z-Image-Turbo`, `Sana_Sprint_1.6B`, `FLUX.2-klein-4B` — all `Apache-2.0`!)
     - Local/batch generation using `MIT` / `Apache-2.0` / `OpenRAIL` commercial-permitted models (`SDXL-Turbo`, `FLUX.1-schnell` [Apache-2.0], `Stable Diffusion 1.5/2.1`, `PixArt-Sigma`, `Sana`, `SD3.5` [within Community License threshold] or `Kandinsky`).
   - Exclude `Tiny-GenImage` (`CC-BY-NC-SA-4.0`) and `Hemg` completely.
4. **Validation Separation**: Keep `eval_locked` (`eval` audit archive) and `v3_1_independent_holdout` strictly for offline benchmarking only, never mixing them into commercial training.
