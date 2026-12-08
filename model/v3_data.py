"""Group-Aware Leakage-Safe Dataset Splits & Fast Memory-Mapped DataLoader for SignalScope v3.

Builds deterministic, duplicate-cluster-disjoint splits from:
outputs/experiments/signalscope_v3/manifests/v3_full_index.parquet

Strictly never accesses any restricted `test` directory.
"""

from io import BytesIO
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple

from datasets import Dataset as HFDataset, Image as HFImage, concatenate_datasets
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(r"C:\Programming\SignalScope-data")
ARROW_DIR = (
    DATA_ROOT
    / "dataset_cache"
    / "Hemg___ai-generated-vs-real-images-datasets"
    / "default"
    / "0.0.0"
    / "e270a0ad14b3b18a80a78d64e8ad5ec3eb6f798c"
)

V3_OUT_DIR = PROJECT_ROOT / "outputs" / "experiments" / "signalscope_v3"
FULL_INDEX_PATH = V3_OUT_DIR / "manifests" / "v3_full_index.parquet"
SPLITS_PARQUET_PATH = V3_OUT_DIR / "manifests" / "v3_splits.parquet"
SPLITS_SUMMARY_PATH = V3_OUT_DIR / "manifests" / "v3_splits_summary.json"

assert "test" not in str(ARROW_DIR).lower()


def get_arrow_files() -> List[str]:
    files = sorted(str(p) for p in ARROW_DIR.glob("*.arrow"))
    if not files:
        raise FileNotFoundError(f"No Arrow shards found in {ARROW_DIR}")
    return files


def open_mmap_hf_dataset() -> HFDataset:
    """Opens the cached Arrow shards as a single zero-copy memory-mapped HF Dataset."""
    arrow_files = get_arrow_files()
    ds = concatenate_datasets([HFDataset.from_file(f) for f in arrow_files])
    return ds.cast_column("image", HFImage(decode=False))


def build_group_aware_splits(
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    calib_ratio: float = 0.05,
    eval_ratio: float = 0.15,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Constructs strictly group-disjoint splits (train / val / calib / eval_locked)
    stratified by (source_cohort, label) keeping `dup_cluster_id` atomic."""
    if SPLITS_PARQUET_PATH.exists() and not overwrite:
        return pd.read_parquet(SPLITS_PARQUET_PATH)

    assert abs((train_ratio + val_ratio + calib_ratio + eval_ratio) - 1.0) < 1e-6
    df = pd.read_parquet(FULL_INDEX_PATH)

    # 1. Remove invalid rows, cross-class conflict clusters, and exact SHA-256 duplicates
    clean_df = df[df["valid"] & (~df["has_label_conflict"])].copy()
    clean_df = clean_df.drop_duplicates(subset=["sha256"], keep="first").reset_index(drop=True)

    # 2. Aggregate by atomic cluster ID so near-duplicates NEVER split across partitions
    cluster_meta = (
        clean_df.groupby("dup_cluster_id")
        .agg(
            source_cohort=("source_cohort", "first"),
            label=("label", "first"),
            size=("global_idx", "count"),
        )
        .reset_index()
    )

    rng = np.random.RandomState(seed)
    cluster_to_split: Dict[int, str] = {}

    for (cohort, lbl), grp in cluster_meta.groupby(["source_cohort", "label"]):
        cids = grp["dup_cluster_id"].to_numpy().copy()
        rng.shuffle(cids)
        n = len(cids)
        n_eval = max(1, int(round(n * eval_ratio)))
        n_calib = max(1, int(round(n * calib_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        n_train = n - n_eval - n_calib - n_val
        if n_train < 1:
            raise ValueError(f"Insufficient clusters in ({cohort}, {lbl}) for split ratios")

        for cid in cids[:n_eval]:
            cluster_to_split[int(cid)] = "eval_locked"
        for cid in cids[n_eval : n_eval + n_calib]:
            cluster_to_split[int(cid)] = "calib"
        for cid in cids[n_eval + n_calib : n_eval + n_calib + n_val]:
            cluster_to_split[int(cid)] = "val"
        for cid in cids[n_eval + n_calib + n_val :]:
            cluster_to_split[int(cid)] = "train"

    clean_df["split"] = clean_df["dup_cluster_id"].map(cluster_to_split)

    # 3. Mathematical zero-leakage verification across splits
    split_names = ["train", "val", "calib", "eval_locked"]
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            d1 = clean_df[clean_df["split"] == s1]
            d2 = clean_df[clean_df["split"] == s2]
            assert len(set(d1["global_idx"]).intersection(set(d2["global_idx"]))) == 0
            assert len(set(d1["sha256"]).intersection(set(d2["sha256"]))) == 0
            assert len(set(d1["dup_cluster_id"]).intersection(set(d2["dup_cluster_id"]))) == 0

    clean_df.to_parquet(SPLITS_PARQUET_PATH, index=False)

    summary: Dict[str, Any] = {
        "seed": seed,
        "total_clean_samples": int(len(clean_df)),
        "total_unique_clusters": int(clean_df["dup_cluster_id"].nunique()),
        "zero_leakage_verified": True,
        "splits": {},
    }
    for sp in split_names:
        sub = clean_df[clean_df["split"] == sp]
        cohorts = {}
        for c, cg in sub.groupby("source_cohort"):
            cohorts[c] = {
                "total": int(len(cg)),
                "real": int((cg["label"] == 0).sum()),
                "fake": int((cg["label"] == 1).sum()),
            }
        summary["splits"][sp] = {
            "total": int(len(sub)),
            "real": int((sub["label"] == 0).sum()),
            "fake": int((sub["label"] == 1).sum()),
            "clusters": int(sub["dup_cluster_id"].nunique()),
            "by_cohort": cohorts,
        }

    with open(SPLITS_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return clean_df


def build_balanced_train_df(
    splits_df: pd.DataFrame,
    cifake_cap_per_class: int = 5000,
    faces256_cap_per_class: int = 7500,
    composite_repeat: int = 3,
    web_repeat: int = 5,
    include_cohorts: Optional[List[str]] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Constructs a cohort-balanced training DataFrame from `split == 'train'`."""
    train_df = splits_df[splits_df["split"] == "train"].copy()
    if include_cohorts is not None:
        train_df = train_df[train_df["source_cohort"].isin(include_cohorts)].copy()

    rng = np.random.RandomState(seed)
    parts: List[pd.DataFrame] = []

    for cohort, grp in train_df.groupby("source_cohort"):
        for lbl in [0, 1]:
            sub = grp[grp["label"] == lbl]
            if cohort == "cifake_32x32" and len(sub) > cifake_cap_per_class:
                sub = sub.sample(n=cifake_cap_per_class, random_state=int(rng.randint(0, 100000)))
                parts.append(sub)
            elif cohort == "faces_256x256" and len(sub) > faces256_cap_per_class:
                sub = sub.sample(n=faces256_cap_per_class, random_state=int(rng.randint(0, 100000)))
                parts.append(sub)
            elif cohort == "composite_faces_600x600":
                for _ in range(composite_repeat):
                    parts.append(sub)
            elif cohort == "web_art_photos_hires":
                for _ in range(web_repeat):
                    parts.append(sub)
            else:
                parts.append(sub)

    out = pd.concat(parts, ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def build_balanced_eval_df(
    splits_df: pd.DataFrame,
    split_name: str = "val",
    max_per_cohort_class: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Constructs a fast, cohort-balanced validation slice (all of small cohorts + capped large cohorts)."""
    sub_df = splits_df[splits_df["split"] == split_name].copy()
    parts: List[pd.DataFrame] = []
    for cohort, grp in sub_df.groupby("source_cohort"):
        for lbl in [0, 1]:
            c_sub = grp[grp["label"] == lbl]
            if len(c_sub) > max_per_cohort_class:
                c_sub = c_sub.sample(n=max_per_cohort_class, random_state=seed)
            parts.append(c_sub)
    return pd.concat(parts, ignore_index=True)


class JPEGCompressionSim:
    """Random JPEG recompression transform simulating social-media / web re-encoding."""

    def __init__(self, p: float = 0.30, quality_range: Tuple[int, int] = (65, 95)) -> None:
        self.p = p
        self.quality_range = quality_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            q = random.randint(self.quality_range[0], self.quality_range[1])
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            return Image.open(buf).convert("RGB")
        return img


def get_v3_transforms(image_size: int = 224, is_training: bool = True) -> transforms.Compose:
    """Forensic multi-scale augmentations preserving high-frequency & noise artifacts."""
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    if is_training:
        return transforms.Compose([
            JPEGCompressionSim(p=0.30, quality_range=(65, 95)),
            transforms.RandomResizedCrop(image_size, scale=(0.78, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.10),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))], p=0.15),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        normalize,
    ])


class V3ArrowDataset(Dataset):
    """Windows-spawn-safe, memory-mapped PyTorch Dataset reading directly from Arrow shards."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: Optional[transforms.Compose] = None,
        draft_target: int = 512,
    ) -> None:
        self.global_indices = df["global_idx"].to_numpy(dtype=np.int64)
        self.labels = df["label"].to_numpy(dtype=np.float32)
        self.cohorts = df["source_cohort"].astype(str).tolist()
        self.transform = transform or get_v3_transforms(224, is_training=False)
        self.draft_target = draft_target
        self._hf_ds: Optional[HFDataset] = None

    def _ensure_open(self) -> HFDataset:
        if self._hf_ds is None:
            self._hf_ds = open_mmap_hf_dataset()
        return self._hf_ds

    def __len__(self) -> int:
        return len(self.global_indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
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
        return tensor, target, self.cohorts[idx]


if __name__ == "__main__":
    splits = build_group_aware_splits(overwrite=True)
    with open(SPLITS_SUMMARY_PATH, "r", encoding="utf-8") as f:
        print(f.read())
