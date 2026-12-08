"""Cohort-Balanced, Subcategory-Aware & External Data Utilities for SignalScope v3.1.

Key improvements over `model/v3_data.py`:
1. Excludes `composite_faces_600x600` (Photoshop face splices) from binary AI-generated
   training so the binary task remains semantically pure: Authentic Real (0) vs AI-Generated (1).
   Preserves `composite_faces_600x600` strictly as a separate manipulated-image eval cohort.
2. Enforces exact 50/50 REAL/FAKE balance inside every `web_art_photos_hires` subcategory
   (`general_photos_and_editorial`, `landscapes_and_architecture`, `paintings_and_illustration`,
   `graphics_and_pngs`), eliminating the 4:1 FAKE PNG skew observed in v3.
3. Supports degradation-resilient augmentations (`photo_resilient` profile) targeting v3's
   measured weaknesses (0.7x resize, screenshot blur+JPEG, JPEG Q=55-95).
"""

from io import BytesIO
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from model.v3_data import (
    ARROW_DIR,
    PROJECT_ROOT,
    SPLITS_PARQUET_PATH,
    JPEGCompressionSim,
    build_group_aware_splits,
    open_mmap_hf_dataset,
)

V31_OUT_DIR = PROJECT_ROOT / "outputs" / "experiments" / "signalscope_v3_1"
IN_SCOPE_V31_COHORTS = ("cifake_32x32", "faces_256x256", "web_art_photos_hires")


def categorize_web_sample(orig_path: str, img_format: str) -> str:
    """Categorizes a `web_art_photos_hires` item into semantic visual subcategories."""
    p = str(orig_path).lower()
    fmt = str(img_format).upper()
    if any(
        k in p
        for k in (
            "painting",
            "van-gogh",
            "picasso",
            "monet",
            "abstract",
            "artw",
            "draw",
            "sketch",
            "canvas",
            "oil",
            "portrait-art",
            "illustration",
            "illust",
        )
    ):
        return "paintings_and_illustration"
    if fmt == "PNG" or any(
        k in p
        for k in (
            "infographic",
            "chart",
            "diagram",
            "list-of",
            "banner",
            "logo",
            "poster",
            "icon",
            "slide",
            "screenshot",
        )
    ):
        return "graphics_and_pngs"
    if any(
        k in p
        for k in (
            "landscape",
            "mountain",
            "forest",
            "nature",
            "sunset",
            "beach",
            "lake",
            "river",
            "city",
            "building",
            "street",
            "bridge",
            "arch",
            "temple",
            "house",
            "room",
        )
    ):
        return "landscapes_and_architecture"
    return "general_photos_and_editorial"


class ResizeDownUpSim:
    """Simulates resolution reduction followed by upsampling back to native size."""

    def __init__(self, p: float = 0.15, scale_range: Tuple[float, float] = (0.68, 0.90)) -> None:
        self.p = p
        self.scale_range = scale_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            w, h = img.size
            scale = random.uniform(self.scale_range[0], self.scale_range[1])
            dw = max(16, int(round(w * scale)))
            dh = max(16, int(round(h * scale)))
            down = img.resize((dw, dh), Image.Resampling.BILINEAR)
            return down.resize((w, h), Image.Resampling.BICUBIC)
        return img


class ScreenshotSimTransform:
    """Simulates screen capture: subtle box blur followed by lossy JPEG re-encoding."""

    def __init__(self, p: float = 0.12, quality_range: Tuple[int, int] = (75, 88)) -> None:
        self.p = p
        self.quality_range = quality_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            blurred = img.filter(ImageFilter.BoxBlur(radius=0.5))
            q = random.randint(self.quality_range[0], self.quality_range[1])
            buf = BytesIO()
            blurred.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            return Image.open(buf).convert("RGB")
        return img


def get_v3_1_transforms(
    image_size: int = 288,
    is_training: bool = True,
    aug_profile: str = "standard",
) -> transforms.Compose:
    """Constructs training or evaluation image transforms for SignalScope v3.1."""
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    if not is_training:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ])

    if aug_profile == "standard":
        return transforms.Compose([
            JPEGCompressionSim(p=0.30, quality_range=(65, 95)),
            transforms.RandomResizedCrop(image_size, scale=(0.78, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.10),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))], p=0.15),
            transforms.ToTensor(),
            normalize,
        ])

    if aug_profile == "photo_resilient":
        return transforms.Compose([
            ResizeDownUpSim(p=0.15, scale_range=(0.68, 0.90)),
            ScreenshotSimTransform(p=0.12, quality_range=(75, 88)),
            JPEGCompressionSim(p=0.30, quality_range=(55, 95)),
            transforms.RandomResizedCrop(image_size, scale=(0.72, 1.0), ratio=(0.85, 1.18)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.10),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.7))], p=0.12),
            transforms.ToTensor(),
            normalize,
        ])

    if aug_profile == "format_debiased_resilient":
        # Stronger JPEG normalization (p=0.55) prevents PNG-vs-JPEG encoding shortcuts
        # when combining external PNG generator outputs with JPEG photographs.
        return transforms.Compose([
            ResizeDownUpSim(p=0.12, scale_range=(0.70, 0.92)),
            ScreenshotSimTransform(p=0.10, quality_range=(75, 88)),
            JPEGCompressionSim(p=0.55, quality_range=(60, 96)),
            transforms.RandomResizedCrop(image_size, scale=(0.72, 1.0), ratio=(0.85, 1.18)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.10),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.6))], p=0.10),
            transforms.ToTensor(),
            normalize,
        ])

    raise ValueError(f"Unsupported aug_profile: {aug_profile}")


def _cyclic_slice(df: pd.DataFrame, count: int, epoch: int, perm_seed: int) -> pd.DataFrame:
    """Deterministically rotates through `df` across epochs without losing diversity."""
    n = len(df)
    if n == 0 or count <= 0:
        return df.iloc[0:0]
    ordered = df.sort_values("global_idx").reset_index(drop=True)
    perm = np.random.RandomState(perm_seed).permutation(n)
    start = ((epoch - 1) * count) % n
    idxs = [perm[(start + k) % n] for k in range(count)]
    return ordered.iloc[idxs]


def build_v3_1_epoch_train_df(
    splits_df: pd.DataFrame,
    epoch: int,
    seed: int = 42,
    cifake_per_class: int = 3600,
    faces256_per_class: int = 3200,
    web_subcat_targets: Optional[Dict[str, int]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Constructs a strictly clean, 50/50 cohort- and subcategory-balanced training DataFrame.

    - Excludes `composite_faces_600x600` (Photoshop face splices) completely from training.
    - Balances REAL vs FAKE 1:1 within every cohort AND within every web subcategory.
    - Returns `(epoch_df, effective_counts_summary)` for full transparency.
    """
    if web_subcat_targets is None:
        web_subcat_targets = {
            "general_photos_and_editorial": 800,
            "landscapes_and_architecture": 200,
            "paintings_and_illustration": 300,
            "graphics_and_pngs": 300,
        }

    train_df = splits_df[
        (splits_df["split"] == "train") & (splits_df["source_cohort"].isin(IN_SCOPE_V31_COHORTS))
    ].copy()
    train_df["web_cat"] = np.where(
        train_df["source_cohort"] == "web_art_photos_hires",
        [categorize_web_sample(p, f) for p, f in zip(train_df["orig_path"], train_df["format"])],
        train_df["source_cohort"],
    )

    parts: List[pd.DataFrame] = []
    effective_counts: Dict[str, Dict[str, int]] = {}

    # 1. cifake_32x32 (rotating deterministic windows across full train pool)
    cifake = train_df[train_df["source_cohort"] == "cifake_32x32"]
    for lbl, s_off in [(0, 101), (1, 103)]:
        sub = _cyclic_slice(cifake[cifake["label"] == lbl], cifake_per_class, epoch, seed + s_off)
        parts.append(sub)
    effective_counts["cifake_32x32"] = {"real": cifake_per_class, "fake": cifake_per_class}

    # 2. faces_256x256 (rotating deterministic windows)
    faces = train_df[train_df["source_cohort"] == "faces_256x256"]
    for lbl, s_off in [(0, 211), (1, 223)]:
        sub = _cyclic_slice(faces[faces["label"] == lbl], faces256_per_class, epoch, seed + s_off)
        parts.append(sub)
    effective_counts["faces_256x256"] = {"real": faces256_per_class, "fake": faces256_per_class}

    # 3. web_art_photos_hires (strict 50/50 within every web subcategory)
    web = train_df[train_df["source_cohort"] == "web_art_photos_hires"]
    web_real_tot, web_fake_tot = 0, 0
    for cat_name, target_per_class in web_subcat_targets.items():
        c_df = web[web["web_cat"] == cat_name]
        r_slice = _cyclic_slice(c_df[c_df["label"] == 0], target_per_class, epoch, seed + hash(cat_name) % 1000)
        f_slice = _cyclic_slice(c_df[c_df["label"] == 1], target_per_class, epoch, seed + 17 + hash(cat_name) % 1000)
        parts.extend([r_slice, f_slice])
        effective_counts[f"web/{cat_name}"] = {"real": len(r_slice), "fake": len(f_slice)}
        web_real_tot += len(r_slice)
        web_fake_tot += len(f_slice)
    effective_counts["web_art_photos_hires_total"] = {"real": web_real_tot, "fake": web_fake_tot}

    rng = np.random.RandomState(seed + epoch * 997)
    out = pd.concat(parts, ignore_index=True)
    out = out.sample(frac=1.0, random_state=int(rng.randint(0, 100000))).reset_index(drop=True)
    return out, effective_counts


def build_v3_1_val_df(
    splits_df: pd.DataFrame,
    max_per_cohort_class: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Builds cohort-balanced validation slice over strictly in-scope AI-vs-Real cohorts."""
    sub_df = splits_df[
        (splits_df["split"] == "val") & (splits_df["source_cohort"].isin(IN_SCOPE_V31_COHORTS))
    ].copy()
    parts: List[pd.DataFrame] = []
    for cohort, grp in sub_df.groupby("source_cohort"):
        for lbl in (0, 1):
            c_sub = grp[grp["label"] == lbl]
            if len(c_sub) > max_per_cohort_class:
                c_sub = c_sub.sample(n=max_per_cohort_class, random_state=seed)
            parts.append(c_sub)
    out = pd.concat(parts, ignore_index=True)
    out["web_cat"] = np.where(
        out["source_cohort"] == "web_art_photos_hires",
        [categorize_web_sample(p, f) for p, f in zip(out["orig_path"], out["format"])],
        out["source_cohort"],
    )
    return out


class V31WeightedArrowDataset(Dataset):
    """Memory-mapped Arrow Dataset yielding `(tensor, target, cohort, sample_weight)`."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: transforms.Compose,
        sample_weights: Optional[np.ndarray] = None,
        draft_target: int = 512,
    ) -> None:
        self.global_indices = df["global_idx"].to_numpy(dtype=np.int64)
        self.labels = df["label"].to_numpy(dtype=np.float32)
        self.cohorts = df["source_cohort"].astype(str).tolist()
        if sample_weights is not None:
            self.weights = sample_weights.astype(np.float32)
        else:
            self.weights = np.ones(len(df), dtype=np.float32)
        self.transform = transform
        self.draft_target = draft_target
        self._hf_ds = None

    def _ensure_open(self):
        if self._hf_ds is None:
            self._hf_ds = open_mmap_hf_dataset()
        return self._hf_ds

    def __len__(self) -> int:
        return len(self.global_indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, torch.Tensor]:
        hf_ds = self._ensure_open()
        gidx = int(self.global_indices[idx])
        raw_bytes = hf_ds[gidx]["image"]["bytes"]

        with Image.open(BytesIO(raw_bytes)) as img:
            if getattr(img, "format", None) == "JPEG":
                try:
                    img.draft("RGB", (self.draft_target, self.draft_target))
                except Exception:
                    pass
            if img.mode in ("P", "LA") or ("transparency" in img.info):
                img = img.convert("RGBA")
            pil_img = img.convert("RGB")
            if max(pil_img.size) > 768:
                pil_img.thumbnail((self.draft_target, self.draft_target), Image.Resampling.BILINEAR)

        tensor = self.transform(pil_img)
        target = torch.tensor([self.labels[idx]], dtype=torch.float32)
        weight = torch.tensor([self.weights[idx]], dtype=torch.float32)
        return tensor, target, self.cohorts[idx], weight


def _cyclic_slice_ext(df: pd.DataFrame, count: int, epoch: int, perm_seed: int) -> pd.DataFrame:
    """Deterministically cycles through external rows, wrapping cleanly if count > len(df)."""
    n = len(df)
    if n == 0 or count <= 0:
        return df.iloc[0:0]
    ordered = df.reset_index(drop=True)
    perm = np.random.RandomState(perm_seed).permutation(n)
    start = ((epoch - 1) * count) % n
    idxs = [perm[(start + k) % n] for k in range(count)]
    return ordered.iloc[idxs]


def build_v3_1_mixed_epoch_train_df(
    splits_df: pd.DataFrame,
    ext_train_df: pd.DataFrame,
    epoch: int,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Builds a 17,200-sample cohort-, subcategory-, and generator-diverse training epoch.

    Combines clean `Hemg` in-scope cohorts (12,000/epoch) with disjoint external train sources
    (5,200/epoch: Flickr30k real photos + Tiny-GenImage 7 generators + Recraft-3 + Z-Image-Turbo),
    keeping FLUX and DALL-E 3 100% zero-shot unseen for external evaluation.
    """
    hemg_df, eff_counts = build_v3_1_epoch_train_df(
        splits_df=splits_df,
        epoch=epoch,
        seed=seed,
        cifake_per_class=2600,
        faces256_per_class=2200,
        web_subcat_targets={
            "general_photos_and_editorial": 600,
            "landscapes_and_architecture": 150,
            "paintings_and_illustration": 225,
            "graphics_and_pngs": 225,
        },
    )
    hemg_norm = pd.DataFrame({
        "backend": "hemg_arrow",
        "global_idx": hemg_df["global_idx"].to_numpy(dtype=np.int64),
        "parquet_path": "",
        "row_idx": -1,
        "image_col": "",
        "label": hemg_df["label"].to_numpy(dtype=np.int64),
        "source_cohort": hemg_df["source_cohort"].astype(str),
    })

    ext_parts: List[pd.DataFrame] = []
    # External Authentic Real (2,600/epoch)
    flickr = ext_train_df[(ext_train_df["source_dataset"] == "flickr30k_train") & (ext_train_df["label"] == 0)]
    tg_real = ext_train_df[(ext_train_df["source_dataset"] == "tiny_genimage_train") & (ext_train_df["label"] == 0)]
    ext_parts.append(_cyclic_slice_ext(flickr, 1800, epoch, seed + 301))
    ext_parts.append(_cyclic_slice_ext(tg_real, 800, epoch, seed + 307))
    eff_counts["ext/flickr30k_train"] = {"real": 1800, "fake": 0}
    eff_counts["ext/tiny_genimage_real"] = {"real": 800, "fake": 0}

    # External Diverse Generators (2,600/epoch; FLUX & DALL-E 3 remain strictly unseen)
    tg_fake = ext_train_df[(ext_train_df["source_dataset"] == "tiny_genimage_train") & (ext_train_df["label"] == 1)]
    recraft = ext_train_df[ext_train_df["source_dataset"] == "thermostatic_recraft3"]
    zimage = ext_train_df[ext_train_df["source_dataset"] == "thermostatic_zimage"]
    ext_parts.append(_cyclic_slice_ext(tg_fake, 1600, epoch, seed + 311))
    ext_parts.append(_cyclic_slice_ext(recraft, 300, epoch, seed + 313))
    ext_parts.append(_cyclic_slice_ext(zimage, 700, epoch, seed + 317))
    eff_counts["ext/tiny_genimage_fake_7gens"] = {"real": 0, "fake": 1600}
    eff_counts["ext/recraft3"] = {"real": 0, "fake": 300}
    eff_counts["ext/z_image_turbo"] = {"real": 0, "fake": 700}

    ext_concat = pd.concat(ext_parts, ignore_index=True)
    ext_norm = pd.DataFrame({
        "backend": "ext_parquet",
        "global_idx": -1,
        "parquet_path": ext_concat["parquet_path"].astype(str),
        "row_idx": ext_concat["row_idx"].to_numpy(dtype=np.int64),
        "image_col": ext_concat["image_col"].astype(str),
        "label": ext_concat["label"].to_numpy(dtype=np.int64),
        "source_cohort": ext_concat["source_dataset"].astype(str),
    })

    rng = np.random.RandomState(seed + epoch * 1009)
    merged = pd.concat([hemg_norm, ext_norm], ignore_index=True)
    merged = merged.sample(frac=1.0, random_state=int(rng.randint(0, 100000))).reset_index(drop=True)
    return merged, eff_counts


class MixedV31TrainDataset(Dataset):
    """Unified dataset serving both Hemg Arrow rows and external Parquet rows cleanly."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: transforms.Compose,
        sample_weights: Optional[np.ndarray] = None,
        ext_tables_cache: Optional[Dict[str, pd.DataFrame]] = None,
        draft_target: int = 512,
    ) -> None:
        self.backends = df["backend"].astype(str).tolist()
        self.global_indices = df["global_idx"].to_numpy(dtype=np.int64)
        self.parquet_paths = df["parquet_path"].astype(str).tolist()
        self.row_indices = df["row_idx"].to_numpy(dtype=np.int64)
        self.image_cols = df["image_col"].astype(str).tolist()
        self.labels = df["label"].to_numpy(dtype=np.float32)
        self.cohorts = df["source_cohort"].astype(str).tolist()
        self.weights = (
            sample_weights.astype(np.float32) if sample_weights is not None else np.ones(len(df), dtype=np.float32)
        )
        self.transform = transform
        self.draft_target = draft_target
        self._hf_ds = None
        self._ext_tables = ext_tables_cache if ext_tables_cache is not None else {}

    def _get_bytes(self, idx: int) -> bytes:
        if self.backends[idx] == "hemg_arrow":
            if self._hf_ds is None:
                self._hf_ds = open_mmap_hf_dataset()
            return self._hf_ds[int(self.global_indices[idx])]["image"]["bytes"]
        ppath = self.parquet_paths[idx]
        if ppath not in self._ext_tables:
            self._ext_tables[ppath] = pd.read_parquet(ppath)
        cell = self._ext_tables[ppath].iloc[int(self.row_indices[idx])][self.image_cols[idx]]
        return cell["bytes"] if isinstance(cell, dict) else bytes(cell)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, torch.Tensor]:
        raw_bytes = self._get_bytes(idx)
        with Image.open(BytesIO(raw_bytes)) as img:
            if getattr(img, "format", None) == "JPEG":
                try:
                    img.draft("RGB", (self.draft_target, self.draft_target))
                except Exception:
                    pass
            if img.mode in ("P", "LA") or ("transparency" in img.info):
                img = img.convert("RGBA")
            pil_img = img.convert("RGB")
            if max(pil_img.size) > 768:
                pil_img.thumbnail((self.draft_target, self.draft_target), Image.Resampling.BILINEAR)

        tensor = self.transform(pil_img)
        target = torch.tensor([self.labels[idx]], dtype=torch.float32)
        weight = torch.tensor([self.weights[idx]], dtype=torch.float32)
        return tensor, target, self.cohorts[idx], weight
