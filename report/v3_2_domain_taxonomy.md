# SignalScope v3.2 — Content-Domain Taxonomy & Coverage Matrix

**Phase**: V3.2 Domain Taxonomy & Shortcut-Prevention Specification  
**Date**: December 8, 2026  
**Branch**: `feat/v3-2-domain-balanced-training`  

---

## 1. Objective

The V3.1 independent evaluation demonstrated that optimizing for **natural photographs vs. frontier generators** alone creates catastrophic failure on non-photographic authentic media (`ui_screenshots` FPR `95.12%`, `infographics_and_diagrams` FPR `84.14%`, `charts_and_diagrams` FPR `82.33%`). Conversely, `signalscope-v2` avoided false positives on UI and charts (`0.00%–0.17%`) through a blind conservatism prior that missed `97.1%` of `Qwen-Image-2512` renders and flagged `11.58%` of authentic COCO photographs.

For a commercial general-purpose authenticity detector, SignalScope V3.2 establishes an explicit **10-Category Content Domain Taxonomy** where **every visual domain contains both Authentic (`label = 0`) and AI-Generated (`label = 1`) training examples matched on container format and resolution**.

---

## 2. Ten-Category Content Domain Taxonomy

| ID | Category Slug | Visual Characteristics & Authentic Edge Signals | Common AI Failure Mode & Shortcut Risk |
| :---: | :--- | :--- | :--- |
| **1** | `natural_photography` | Optical camera lens bokeh/chromatic aberration, genuine sensor Bayer/ISO noise, natural lighting physics, authentic motion/depth. | Ultra-clean diffusion macro/portrait lighting; JPEG vs PNG container bias (`Tiny-GenImage` real=JPEG, AI=PNG). |
| **2** | `portraits_and_faces` | Micro-skin pores, natural hair strand continuity, symmetrical iris reflections, eyeglasses optics, teeth geometry. | Over-smoothed plastic skin, warped iris pupils, accessory asymmetry, `FFHQ` center-crop alignment shortcuts. |
| **3** | `paintings_and_traditional_art` | Authentic canvas weave, physical impasto/brushstroke relief, museum color card & raking-light photography, natural aging/craquelure. | Over-uniform digital stroke imitation (`PixArt`/`Midjourney`/`SDXL`), vibrant lighting halos on "oil painting" prompts (`8.59–29.04%` FP in V3.1/V3). |
| **4** | `digital_illustrations_and_concept_art` | Consistent layered cel shading, deliberate vector Bezier curves, clean human brush symmetry, narrative character consistency. | Morphing linework, melted hand/prop anatomy, blurry gradient banding in `SDXL`/`Z-Image`/`DiffusionDB`. *(Explicitly excluded in V2!)* |
| **5** | `infographics_and_posters` | Sharp lossless vector/rasterized typography, mathematically straight grid guides, cohesive brand hierarchy, multi-column readable copy. | Garbled pseudo-glyphs or slight kerning warp in diffusion posters; V3/V3.1 triggered `66.7%–84.1%` FPR purely from clean solid fills + text blocks. |
| **6** | `charts_and_statistical_graphs` | Deterministic tick spacing, crisp axis numerals, consistent legend-to-series colors, sharp vectorized lines/bars (`Matplotlib`/`Plotly`/`SVG`). | Distorted axis numbers, uneven bar spacing, non-linear gridlines; V3/V3.1 flagged `82.3%–86.8%` of real charts simply for white background + clean lines. |
| **7** | `diagrams_and_technical_schemas` | Graphviz/Mermaid exact ortho-routing, uniform node border widths, valid flowchart connectors, readable circuit/UML/chemical labels. | Broken connectors, asymmetric arrows, nonsensical schema text (`Qwen-Image`/`FLUX` diagram prompts). |
| **8** | `maps_and_geospatial_visuals` | Consistent cartographic projection grid lines, continuous road topology, accurate coastline geometry (`Natural Earth`/`USGS`), crisp street labels. | Synthetic fantasy/hallucinated road networks, warped map legends, ungrounded terrain artifacts. |
| **9** | `ui_screenshots` | Pixel-aligned CSS flexbox/grid layout, exact 1px borders, subpixel-antialiased system UI typography, valid icons & widget spacing (`ScreenSpot` `95.12%` FP in V3.1!). | Unreadable button micro-copy, misaligned form inputs, hallucinated OS window controls; crisp lossless UI PNGs MUST NOT default to AI. |
| **10** | `digital_graphics_logos_typography` | Pure geometric shapes, crisp vector brand marks, uniform flat gradients, clean badge/card templates, poster typography. | Synthetic "vector logo" renders with slight diffusion noise, blurred bezier edges, distorted emblem lettering. |

---

## 3. Master Domain Coverage Matrix (Category × Label × Format × Resolution)

Every cell enforces **symmetric format parity** (`PNG`, `JPEG Q=65–95`, `WEBP Q=80–95`) so container compression and file extension carry **zero mutual information with `label` inside any category**.

| Cat | Domain | Authentic Sources (`label = 0`) | AI-Generated Sources (`label = 1`) | Target Epoch Share | Resolution Range | Container Mix (Enforced) |
| :-: | :--- | :--- | :--- | :---: | :--- | :--- |
| **1** | `natural_photography` | `OpenImages V7` (`CC-BY-2.0` ledger), `pxhere` (`CC0-1.0`, strict pre-2022 + EXIF), `NASA`/`USGS` (PD) | `Thermostatic` (`Z-Image-Turbo`, `Qwen-Image` `Apache-2.0`), `FLUX.1-schnell` (`Apache-2.0`), `SDXL-1.0` (`OpenRAIL++`), `DiffusionDB` (`CC0-1.0`) | **22%** | `384px – 2048px+` | 45% JPEG, 30% PNG, 25% WEBP |
| **2** | `portraits_and_faces` | `OpenImages V7` human/face (`CC-BY-2.0`), `pxhere` pre-2022 portraits (`CC0-1.0`), `Met` historical portraits (`CC0-1.0`) | Matched AI portraits from `FLUX.1-schnell`, `Z-Image-Turbo`, `Qwen-Image`, `SDXL-1.0`, `DiffusionDB` | **14%** | `256px – 1536px` | 45% JPEG, 30% PNG, 25% WEBP |
| **3** | `paintings_and_traditional_art` | `metmuseum/openaccess` (`CC0-1.0`, `isPublicDomain=True` Paintings/Drawings/Prints) | Matched oil/watercolor/sketch AI renders (`Z-Image-Turbo`, `FLUX.1-schnell`, `SDXL-1.0`, `DiffusionDB`) | **8%** | `384px – 2048px` | 40% JPEG, 35% PNG, 25% WEBP |
| **4** | `digital_illustrations_and_concept_art` | `OpenGameArt-CC0` (`post_date < 2022-01-01`), `Met` CC0 illustrations/prints | Matched concept-art/anime/2D illustration AI (`DiffusionDB`, `FLUX.1-schnell`, `Z-Image-Turbo`, `Qwen-Image`) | **8%** | `256px – 1536px` | 35% JPEG, 40% PNG, 25% WEBP |
| **5** | `infographics_and_posters` | First-party HTML/SVG/CSS Playwright poster/infographic engine (`SIL OFL` fonts + `Lucide`/`SimpleIcons` CC0) + `pixmo-docs` `other` (`ODC-BY` secondary) | Targeted AI infographics/posters (`Qwen-Image` [strong text rendering!], `FLUX.1-schnell`, `Z-Image-Turbo`, `SDXL-1.0`) | **8%** | `480px – 1920px` | 35% JPEG, 40% PNG, 25% WEBP |
| **6** | `charts_and_statistical_graphs` | First-party Python chart generator (`Matplotlib`, `Seaborn`, `Plotly`, `Vega-Lite`: bar, line, scatter, heatmap, pie, box, dual-axis, dark/light themes, noisy JPEG & crisp PNG) + `pixmo-docs` `charts` (`ODC-BY` secondary) | Targeted AI-generated charts & plots (`Qwen-Image`, `FLUX.1-schnell`, `Z-Image-Turbo`, `SDXL-1.0`, prompted on matched chart topics & styles) | **10%** | `360px – 1600px` | 35% JPEG, 45% PNG, 20% WEBP |
| **7** | `diagrams_and_technical_schemas` | First-party programmatic renderer (`Graphviz`, `Mermaid`, `Schemdraw` MIT circuits, geometric plots) + `pixmo-docs` `diagrams` (`ODC-BY` secondary) | Targeted AI flowcharts, architecture diagrams, electrical schematics (`Qwen-Image`, `FLUX.1-schnell`, `Z-Image-Turbo`) | **7%** | `400px – 1600px` | 35% JPEG, 45% PNG, 20% WEBP |
| **8** | `maps_and_geospatial_visuals` | `Natural Earth` (`PD` choropleth/relief/topo rendered via `Cartopy`/`Matplotlib`) + `USGS Topo`/`Landsat` (PD) + `Sentinel-2` | Targeted AI fantasy/aerial/topographic/street map renders (`FLUX.1-schnell`, `Z-Image-Turbo`, `Qwen-Image`, `SDXL-1.0`) | **6%** | `512px – 1600px` | 40% JPEG, 35% PNG, 25% WEBP |
| **9** | `ui_screenshots` | First-party Playwright/Chromium headless UI engine rendering diverse MIT/Apache templates (dashboards, SaaS forms, code editors, mobile app views, tables, dark/light themes, multi-aspect `1920×1080`, `1280×800`, `390×844`) + `WebSight v0.1` (`CC-BY-4.0`) | Targeted AI-generated UI/UX mockups, fake phone app screens, synthetic web dashboards (`FLUX.1-schnell`, `Qwen-Image`, `Z-Image-Turbo`, `SDXL-1.0`) | **10%** | `390px – 1920px` | 35% JPEG, 45% PNG, 20% WEBP |
| **10** | `digital_graphics_logos_typography` | First-party `CairoSVG`/`PIL` logo, icon-grid, badge, typography, UI card renderer (`Google Fonts SIL OFL`, `Lucide MIT`, `Tabler MIT`, `Simple Icons CC0`) + `OpenGameArt-CC0` pre-2022 UI/icons | Targeted AI logos, minimal app icons, typographic stickers, flat vector posters (`Z-Image-Turbo`, `Qwen-Image`, `FLUX.1-schnell`, `SDXL-1.0`) | **7%** | `256px – 1024px` | 30% JPEG, 45% PNG, 25% WEBP |

*Total across Categories 1–10: **`100%`** (`~56%` Photographic / Art [`Cat 1–4`, `52%`] vs `48%` Structured Graphics / UI / Documents / Maps [`Cat 5–10`]), strictly balanced `50.0%` Authentic Real / `50.0%` AI-Generated **within every single category**.*

---

## 4. Programmatic Authentic Synthesis vs. External Archives

Why is first-party programmatic generation essential rather than optional for V3.2 Categories 5–10?

1. **Eliminates Commercial & Copyright Risk**: Real-world web charts (`Statista`, `Financial Times`), dashboards (`Figma`, proprietary SaaS), and screenshots (`Apple macOS`, `Windows`, commercial mobile apps) carry third-party copyrights, personal PII, and brand trademarks. Programmatic synthesis using MIT/Apache/PD libraries (`Matplotlib`, `Plotly`, `Graphviz`, `Mermaid`, `Cartopy + Natural Earth PD`, `Playwright + Tailwind/shadcn MIT templates`) yields **100% legally unencumbered authentic visuals**.
2. **Eliminates Topic-Label Confounding**: In external datasets, charts only exist as `real` and modern diffusion renders skew toward `photos`/`art`. Matching programmatic authentic charts/UI/maps with diffusion-rendered AI charts/UI/maps **breaks the semantic shortcut (`chart_features => real` OR `clean_edges => AI`)**.
3. **Controlled Resolution, Font, Theme, and Artifact Realism**: First-party renderers can natively inject realistic web conditions: anti-aliased fonts, light/dark modes, aspect ratios (`16:9` desktop, `9:19` phone, `4:3` chart), subtle UI drop shadows, PNG alpha compositing onto random canvas colors, and browser downsampling/JPEG saving.

### Critical Safeguard: Programmatic Authentic vs. AI Generator Prompt Alignment
A subtle danger in programmatic authentic generation is **synthetic-tool separability** — e.g., if all authentic charts look like default Matplotlib 2020 palettes while all AI charts look like glossy Dribbble mockups, the classifier could memorize Matplotlib styling vs aesthetics. To prevent this:
- Vary authentic charting libraries across **Matplotlib, Seaborn, Plotly, Vega-Lite, Bokeh, custom HTML Canvas/Chart.js, and multi-panel styled reports** with varying fonts (`Roboto`, `Inter`, `Merriweather`, `JetBrains Mono`, `Noto Sans`), grid styles, colorblind palettes, rotated labels, and embedded annotations.
- Render multi-panel composite infographics (charts + tables + headers + icons) via HTML/CSS + Playwright so authentic infographics match the visual complexity of real `InfoVQA` / `ChartQAPro` layouts (`without` copying any holdout image).

---

## 5. Cross-Dataset Leakage, Format, and Resolution Controls

1. **Zero Overlap Against Legacy Holdout**: All candidate sources (downloaded AND locally synthesized) are hashed via `SHA-256` and `64-bit dHash (Hamming <= 4)` against:
   - Frozen `v3_1_independent_holdout.parquet` (`3,676` images),
   - Frozen `v3_1_external_benchmark.parquet` (`7,036` images) & `eval_locked` (`22,663` images),
   - Exact exclusion of `Qwen-Image-2512.parquet`, `FLUX.2-klein-4B.parquet`, and `Sana_Sprint_1.6B.parquet` from `Thermostatic/frontier-synthetic-images-2026`.
2. **Prompt-Group Disjointness**: Any prompt-grouped corpus (`Thermostatic` `prompt_sha256` / `group_id` or local multi-seed prompts) enforces **strict group split** (`train ∩ val ∩ holdout = ∅` by prompt group!).
3. **Zero Resolution Shortcuts**: Both authentic and AI sets span `256px–2048px+`, preventing `<=512px` vs `>1024px` shortcuts observed in `v3_1_source_bias_audit.json` (`>1024px` FPR `69.75%`).
4. **Cross-Format Transcoding Symmetry**: Before batch collation during epoch construction, both authentic PNGs and AI JPEGs undergo mirrored format re-encoding (`PNG`, `JPEG Q65–95`, `WEBP Q80–95`), ensuring identical format marginal distributions (`P(PNG | Real, c) == P(PNG | AI, c)`) in every category $c \in \{1..10\}$.

---

## 6. Honest Remaining Domain & Generator Gaps (Phase 5)

Even with this 10-category matrix, the following honest gaps remain and **must be stated transparently** in product documentation and evaluation disclosures:

1. **Closed Frontier Commercial Generators (`GPT-Image-2.x`, `Gemini 2.5/3 Pro`, `Midjourney v7`, `Imagen 4`, `Seedream 5.x`)**:
   - Most commercial model APIs prohibit building competitive training datasets from their outputs under API Terms of Service, and proprietary weights are unavailable locally. Therefore, V3.2's commercial training relies on **`Apache-2.0` / `CC0-1.0` / `OpenRAIL++`** generators (`FLUX.1-schnell`, `Z-Image-Turbo`, `Qwen-Image`, `SDXL-1.0`, `DiffusionDB`) and evaluates transfer to unseen closed frontier families only offline during frozen validation.
2. **Proprietary OS & Real-World Branded UI Chrome (`Windows 11`, `macOS`, `iOS`, `Android`, Live News Sites)**:
   - Programmatic MIT/Apache web & dashboard screenshots capture CSS/layout/font/widget authenticity without infringing trademarks, yet lack real OS desktop windowing decorations, native browser bookmarks, mobile status bars, and video overlays. Performance on real OS screenshots (`ScreenSpot`) must be verified out-of-distribution, never assumed solely from web-template renders.
3. **Partial Edits / Local Inpainting / Hybrid Composites**:
   - Both V3.2 authentic vs full-frame AI training target **whole-image generation vs authentic capture**. Small localized generative inpainting (e.g., AI-edited face or patched text inside an otherwise real photograph or authentic PDF chart) remains an explicit out-of-scope boundary unless paired mask/inpainting cohorts are added in V4.
4. **Heavy Computational Smartphone HDR / Night-Mode / Neural Denoising & Upscalers**:
   - Modern flagship phone ISPs (`iPhone`/`Pixel` multi-frame HDR + hardware neural sharpeners) alter micro-sensor noise and FFT spectra similarly to lightweight diffusion refiners; acquiring `CC0`/`CC-BY` raw flagship phone uploads from `pxhere`/`OpenImages` post-2019 without accidentally ingesting AI requires careful metadata auditing.
5. **High-Resolution Typography Artifacts in Frontier Non-Photo Diffusion**:
   - Generating **700–1,000+ clean-text AI charts/UIs locally** using `RTX 3050 6GB` has practical speed limits (`SDXL`/`FLUX.1-schnell` in 4-bit/CPU-offload is slow per image, while `SD 1.5` struggles with readable chart text); curating clean **text-capable** AI renders (`Qwen-Image`, `Z-Image-Turbo`, quantized `FLUX.1-schnell`) requires staged generation budgets or remote cloud GPU batch synthesis.
