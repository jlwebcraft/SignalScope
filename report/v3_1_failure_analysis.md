# SignalScope v3.1 — False-Positive, Failure-Mode & Robustness Analysis Report

**Date**: December 8, 2026  
**Branch**: `feat/model-v3-1-improvements`  
**Evaluated Candidate**: `exp31F_diverse_refined_288` (`signalscope-v3.1-candidate`, $T = 0.974612$)  
**Failure Forensics JSON**: [`v3_1_false_positive_analysis.json`](../outputs/experiments/signalscope_v3_1/comparisons/v3_1_false_positive_analysis.json)

---

## 1. False-Positive Reduction Summary (Authentic Content)

| Authentic Content Slice ($N$) | `baseline_v1` FPR | `signalscope_v2` FPR | `v3 ExpB` FPR | **`v3.1 exp31F` FPR** | Improvement vs. `v2` / `v3` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`flickr30k_test` Real Photos** (`3,236`) | 90.05% (`2,914`) | 15.57% (`504`) | 9.05% (`293`) | **0.71% (`23`)** | **21.9× lower than `v2`**, **12.7× lower than `v3`** |
| **`tiny_genimage_val/Real`** (`875`) | 85.26% (`746`) | 9.60% (`84`) | 10.29% (`90`) | **6.40% (`56`)** | **1.5× lower than `v2`**, **1.6× lower than `v3`** |
| **Combined External Real (`4,111`)** | 89.03% (`3,660`) | 14.30% (`588`) | 9.32% (`383`) | **1.92% (`79`)** | **7.4× lower than `v2`**, **4.8× lower than `v3`** |
| **`web_art_photos_hires` Real (`100`)** | 89.00% (`89`) | 15.00% (`15`) | 9.00% (`9`) | **5.00% (`5`)** | **3.0× lower than `v2`**, **1.8× lower than `v3`** |
| `web / general_photos_editorial` (`80`) | 91.25% (`73`) | 13.75% (`11`) | 3.75% (`3`) | **2.50% (`2`)** | Only 2/80 FPs (`172711.jpg`, `bff24aa8...jpg`) |
| `web / graphics_and_pngs` (`8`) | 75.00% (`6`) | 12.50% (`1`) | 25.00% (`2`) | **12.50% (`1`)** | Down from 2 FPs (`Africa-2.png` now cleared) |
| `web / paintings_illustration` (`9`) | 77.78% (`7`) | 33.33% (`3`) | 44.44% (`4`) | **22.22% (`2`)** | Cut by 2× vs `v3 ExpB` (`arash-zia-artw3` in corridor) |
| **`faces_256x256` Real (`2,959`)** | 74.18% (`2,195`) | 0.98% (`29`) | **0.91% (`27`)** | **0.98% (`29`)** | Parity with `v2`/`v3` (>99% specificity) |
| **`cifake_32x32` Real (`7,492`)** | **0.37% (`28`)** | 1.27% (`95`) | 3.38% (`253`) | **2.64% (`198`)** | Recovered `55` false positives vs `v3 ExpB` |

### Remaining Authentic False-Positive Patterns
Inspecting `v3_1_false_positive_analysis.json` across `eval_locked` (`web_art_photos_hires`, `5` FPs) and the `4,111` external authentic photos (`79` FPs, of which `11` fall inside the `[0.40, 0.60]` uncertain corridor):
1. **Brushwork Paintings & Non-Photographic Illustrations (`2 / 9` in `web_art_photos_hires`)**:
   - `what-color-paintings-sell-best.jpg` (`p_cal = 0.7396`, improved down from `0.9991` in `v3`) and `arash-zia-artw3.jpg` (`p_cal = 0.5685`, inside the `[0.40, 0.60]` uncertain corridor). Real brush strokes, impasto textures, and oil-canvas gradients continue to trigger residual synthetic priors without a large authentic fine-art training corpus.
2. **Flat Infographic / Poster PNGs (`1 / 8` in `graphics_and_pngs`)**:
   - `Animals-Names-Explore-List-of-100-Names-in-English.png` (`p_cal = 0.6790`), while `Africa-2.png` was correctly classified as authentic (`exp31A` & `exp31C` even achieved `0/8` FPs on `graphics_and_pngs`).
3. **Post-Processed / Small Stock Real Photos (`tiny_genimage_val/Real` `6.40%` vs `flickr30k_test` `0.71%`)**:
   - Most external FPs occur on cropped or stylized ImageNet scenes (`row_idx=1180`, `1084x872`, `p=0.9989`; `100x80` low-res patches `p=0.9685`) where ImageNet object-centric thumbnails resemble Tiny-GenImage diffusion crops.

---

## 2. False-Negative & Cross-Generator Weaknesses

1. **`ADM` & Unconditional/Diffusion Variants (`tiny_genimage_val`)**:
   - `exp31F` reaches `0.8738` ROC-AUC on `ADM` (vs `0.5065` in `v2`, `0.5485` in `v3`), yet `recall @ 0.50` is `40.0%` (`mean_p = 0.4254`), indicating threshold conservatism under `fp_aware` weighting when high-res objects lack obvious diffusion artifacts.
2. **High-Resolution Web & Modern Zero-Shot `FLUX` (`recall @ 0.50` = `67.95%` on `FLUX`, `79.65%` on `web_art_photos_hires`)**:
   - `exp31F` preserves `0.9546` zero-shot `FLUX` AUC and `0.9793` zero-shot `DALL-E 3` AUC, but prioritizes authentic specificity (`1.92%` external real FPR), leaving `29` `DALL-E 3` and `43` `FLUX` misses inside the `[0.40, 0.60]` uncertain review band.
3. **Photoshop Facial-Component Composites (`composite_faces_600x600`, out of binary AI training)**:
   - As expected after excluding Photoshop face splices from binary AI-generated training, `exp31F` treats `86.34%` of real faces accurately (`FPR=13.66%`) and flags only `16.08%` of face splices as AI-generated (`AUC=0.5125`), confirming that localized human Photoshop edits belong to a separate manipulation detection head rather than binary AI detection.

---

## 3. 7-Condition Degradation Robustness (`internal_3cohort_450` & `external_hires_400`)

| Condition | `v2` Int AUC / Flip | `v3 ExpB` Int AUC / Flip | **`v3.1 exp31F` Int AUC / Flip** | **`v3.1 exp31F` Ext Hi-Res AUC / Flip / FPR** |
| :--- | :---: | :---: | :---: | :---: |
| Pristine Original | 0.7849 / 0.00% | 0.9852 / 0.00% | **0.9884 / 0.00%** | **0.9813 / 0.00% / 0.50%** |
| JPEG Q=95 | 0.7847 / 1.33% | 0.9854 / 0.22% | **0.9874 / 0.67%** | **0.9785 / 0.75% / 0.50%** |
| JPEG Q=85 | 0.7776 / 1.56% | 0.9857 / 0.44% | **0.9875 / 1.33%** | **0.9736 / 1.25% / 1.00%** |
| JPEG Q=70 | 0.7793 / 2.00% | 0.9854 / 1.78% | **0.9867 / 1.56%** | **0.9651 / 3.50% / 1.00%** |
| Resize `0.7×` | 0.7147 / 10.89% | 0.9563 / 13.56% | **0.9813 / 1.56%** | **0.9699 / 3.00% / 1.00%** |
| Screenshot Sim | 0.6807 / 14.67% | 0.9434 / 16.00% | **0.9815 / 2.67%** | **0.9659 / 3.00% / 1.00%** |
| Light Edit (`90%` Crop) | 0.7769 / 5.33% | 0.9747 / 7.56% | **0.9854 / 3.11%** | **0.9742 / 1.75% / 1.00%** |
| **Mean Degraded / Stability $S$** | `0.7523` / `5.96%` / `S=0.8654` | `0.9718` / `6.59%` / `S=0.8572` | **`0.9850` / `1.81%` / `S=0.9436`** | **`0.9712` / `2.21%` / `S=0.9362`** |

*Root-Cause Validation*: Incorporating `ResizeDownUpSim` + `ScreenshotSimTransform` + `JPEGCompressionSim(p=0.55)` eliminated v3's worst degradation drops (`resize 0.7×` flip rate fell **8.7×**: `13.56% -> 1.56%`; `screenshot` flip rate fell **6.0×**: `16.00% -> 2.67%`) while maintaining `<= 1.00%` authentic FPR across all 7 conditions on unseen Flickr30k/FLUX/DALL-E 3 media.
