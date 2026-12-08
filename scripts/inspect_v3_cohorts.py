"""Detailed Source Cohort & Label Polarity Verification for SignalScope v3 Dataset.

Uses memory-mapped HuggingFace Arrow datasets (`Dataset.from_file`) with zero-RAM
overhead to verify:
1. Exact sub-dataset cohort decomposition using filename & resolution signatures.
2. Whether near-duplicate cross-class pairs are genuine pixel collisions or coincidental dHash collisions.
3. Empirical label-polarity check by running baseline-v1 and signalscope-v2 across every cohort.
"""

from io import BytesIO
import json
from pathlib import Path
import re
import sys
import time

from datasets import Dataset, Image as HFImage, concatenate_datasets
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset as TorchDataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.architectures.convnext import build_convnext_tiny
from model.evaluate import calculate_metrics

DATA_ROOT = Path(r"C:\Programming\SignalScope-data")
ARROW_DIR = (
    DATA_ROOT
    / "dataset_cache"
    / "Hemg___ai-generated-vs-real-images-datasets"
    / "default"
    / "0.0.0"
    / "e270a0ad14b3b18a80a78d64e8ad5ec3eb6f798c"
)
MANIFEST_PATH = PROJECT_ROOT / "outputs" / "experiments" / "signalscope_v3" / "manifests" / "v3_full_index.parquet"
OUT_JSON = PROJECT_ROOT / "outputs" / "experiments" / "signalscope_v3" / "audit" / "v3_cohort_polarity_check.json"

assert "test" not in str(ARROW_DIR).lower()


def classify_cohort(row: pd.Series) -> str:
    p = str(row["orig_path"])
    w, h = int(row["width"]), int(row["height"])
    if w == 32 and h == 32:
        return "cifake_32x32"
    if w == 256 and h == 256 and re.match(r"^(real|fake)_\d+\.(jpg|jpeg|png)$", p, re.I):
        return "faces_256x256"
    if (
        (w == 600 and h == 600)
        and (
            re.match(r"^(easy|mid|hard)_\d+_\d+\.(jpg|jpeg|png)$", p, re.I)
            or re.match(r"^real_\d{5}\.(jpg|jpeg|png)$", p, re.I)
        )
    ):
        return "composite_faces_600x600"
    return "web_art_photos_hires"


class MmapSubsetDataset(TorchDataset):
    def __init__(self, hf_ds, rows_df, transform):
        self.hf_ds = hf_ds
        self.rows = rows_df[["global_idx", "label"]].to_records(index=False)
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        global_idx, label = self.rows[idx]
        raw_bytes = self.hf_ds[int(global_idx)]["image"]["bytes"]
        with Image.open(BytesIO(raw_bytes)) as img:
            if getattr(img, "format", None) == "JPEG":
                try:
                    img.draft("RGB", (448, 448))
                except Exception:
                    pass
            if img.mode in ("P", "LA") or ("transparency" in img.info):
                img = img.convert("RGBA")
            pil_img = img.convert("RGB")
            if max(pil_img.size) > 640:
                pil_img.thumbnail((448, 448), Image.Resampling.BILINEAR)
        return self.transform(pil_img), int(label), int(global_idx)


def eval_ckpt(ckpt_path: Path, temperature: float, loader: DataLoader, device: torch.device):
    model = build_convnext_tiny(pretrained=False).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()

    all_y, all_p = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x).squeeze(-1) / temperature
                probs = torch.sigmoid(logits)
            all_y.extend(y.numpy().tolist())
            all_p.extend(probs.cpu().numpy().tolist())
    return np.array(all_y, dtype=int), np.array(all_p, dtype=float)


def main():
    t0 = time.time()
    df = pd.read_parquet(MANIFEST_PATH)
    df["source_cohort"] = df.apply(classify_cohort, axis=1)
    df.to_parquet(MANIFEST_PATH, index=False)

    print("--- Source Cohort x Label (0=Real, 1=Fake) ---", flush=True)
    print(pd.crosstab(df["source_cohort"], df["label"], margins=True), flush=True)

    arrow_files = sorted(ARROW_DIR.glob("*.arrow"))
    hf_ds = concatenate_datasets([Dataset.from_file(str(f)) for f in arrow_files]).cast_column(
        "image", HFImage(decode=False)
    )

    face_conflicts = df[(df["source_cohort"] == "faces_256x256") & (df["has_label_conflict"])]
    conflict_maes = []
    for cid, grp in face_conflicts.groupby("dup_cluster_id"):
        reals = grp[grp["label"] == 0]
        fakes = grp[grp["label"] == 1]
        if len(reals) > 0 and len(fakes) > 0:
            r0 = int(reals.iloc[0]["global_idx"])
            f0 = int(fakes.iloc[0]["global_idx"])
            rb = hf_ds[r0]["image"]["bytes"]
            fb = hf_ds[f0]["image"]["bytes"]
            ra = np.asarray(Image.open(BytesIO(rb)).convert("RGB"), dtype=np.float32)
            fa = np.asarray(Image.open(BytesIO(fb)).convert("RGB"), dtype=np.float32)
            conflict_maes.append(float(np.mean(np.abs(ra - fa))))

    print(
        f"\nfaces_256x256 cross-class dHash pairs analyzed: {len(conflict_maes)} | "
        f"min MAE={min(conflict_maes) if conflict_maes else None:.2f}, "
        f"median MAE={np.median(conflict_maes) if conflict_maes else None:.2f}, "
        f"max MAE={max(conflict_maes) if conflict_maes else None:.2f}",
        flush=True,
    )

    sample_dfs = []
    for cohort, grp in df.groupby("source_cohort"):
        if len(grp) <= 4000:
            sample_dfs.append(grp)
        else:
            r_sub = grp[grp["label"] == 0].sample(n=2000, random_state=42)
            f_sub = grp[grp["label"] == 1].sample(n=2000, random_state=42)
            sample_dfs.append(pd.concat([r_sub, f_sub]))
    eval_df = pd.concat(sample_dfs).reset_index(drop=True)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds = MmapSubsetDataset(hf_ds, eval_df, transform)
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v1_ckpt = PROJECT_ROOT / "checkpoints" / "baseline_convnext" / "best_model.pt"
    v2_ckpt = PROJECT_ROOT / "checkpoints" / "additional_training" / "exp3_5ep" / "best_model.pt"

    print(f"Running v1 and v2 on {len(eval_df):,} stratified samples ({device})...", flush=True)
    y_v1, p_v1 = eval_ckpt(v1_ckpt, 0.9995, loader, device)
    y_v2, p_v2 = eval_ckpt(v2_ckpt, 0.9986, loader, device)

    results = {"cohorts": {}, "elapsed_seconds": round(time.time() - t0, 2)}
    eval_df["y"] = y_v2
    eval_df["p_v1"] = p_v1
    eval_df["p_v2"] = p_v2

    print("\n--- Empirical Label Polarity & Baseline Performance per Cohort ---", flush=True)
    for cohort, grp in eval_df.groupby("source_cohort"):
        yv = grp["y"].to_numpy()
        pv1 = grp["p_v1"].to_numpy()
        pv2 = grp["p_v2"].to_numpy()
        m1 = calculate_metrics(yv, pv1, 0.50)
        m2 = calculate_metrics(yv, pv2, 0.50)
        mean_real_v2 = float(np.mean(pv2[yv == 0]))
        mean_fake_v2 = float(np.mean(pv2[yv == 1]))
        print(
            f"{cohort:28s} (n={len(grp):5d}) | "
            f"v1 AUC={m1['roc_auc']:.4f} FPR={m1['fpr']:.4f} | "
            f"v2 AUC={m2['roc_auc']:.4f} Acc={m2['accuracy']:.4f} FPR={m2['fpr']:.4f} | "
            f"mean_p(Real)={mean_real_v2:.3f}, mean_p(Fake)={mean_fake_v2:.3f}",
            flush=True,
        )
        results["cohorts"][cohort] = {
            "total_in_dataset": int((df["source_cohort"] == cohort).sum()),
            "real_in_dataset": int(((df["source_cohort"] == cohort) & (df["label"] == 0)).sum()),
            "fake_in_dataset": int(((df["source_cohort"] == cohort) & (df["label"] == 1)).sum()),
            "eval_sample_n": int(len(grp)),
            "v1": m1,
            "v2": m2,
            "v2_mean_p_real": round(mean_real_v2, 4),
            "v2_mean_p_fake": round(mean_fake_v2, 4),
        }

    results["faces_256_cross_class_mae"] = {
        "pairs": len(conflict_maes),
        "min_mae": round(min(conflict_maes), 2) if conflict_maes else None,
        "median_mae": round(float(np.median(conflict_maes)), 2) if conflict_maes else None,
        "max_mae": round(max(conflict_maes), 2) if conflict_maes else None,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved polarity/cohort check in {results['elapsed_seconds']}s to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
