#!/usr/bin/env python3
"""
Compact ChestX-ray14 Generalization Pipeline (Single Entry Point).

Compares:
  - Model 1 (baseline): ImageNet DenseNet-121 on [X, X, X] (224x224)
  - Model 2 (anatomical): ImageNet DenseNet-121 on [X_norm, LungMask, HeartMediastinumMask]
    with identical spatial transforms and training-only Patch Dropout (Cutout).

CLI:
  python pipeline.py validate | prepare | sample | segment | train --model baseline|anatomical | evaluate | explain | all
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import random
import shutil
import sys
import tarfile
import time
import urllib.request
import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm
import yaml

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================
# SECTION 0: CONSTANTS, URLS, CONFIG & HARDWARE HELPERS
# ============================================================================

STANDARD_DISEASES: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]

METADATA_URLS: Dict[str, List[str]] = {
    "Data_Entry_2017.csv": [
        "https://raw.githubusercontent.com/ingus-t/SPAI/master/resources/Data_Entry_2017.csv",
        "https://raw.githubusercontent.com/gregwchase/nih-chest-xray/master/data/Data_Entry_2017.csv",
        "https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/resolve/main/data/Data_Entry_2017_v2020.csv",
    ],
    "train_val_list.txt": [
        "https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/resolve/main/data/train_val_list.txt",
        "https://raw.githubusercontent.com/gregwchase/nih-chest-xray/master/data/train_val_list.txt",
    ],
    "test_list.txt": [
        "https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/resolve/main/data/test_list.txt",
        "https://raw.githubusercontent.com/gregwchase/nih-chest-xray/master/data/test_list.txt",
    ],
}

IMAGE_BATCH_URLS: Dict[int, Tuple[str, str]] = {
    1: ("images_001.tar.gz", "https://nihcc.box.com/shared/static/vfk49d74nhbxq3nqjg0900w5nvkorp5c.gz"),
    2: ("images_002.tar.gz", "https://nihcc.box.com/shared/static/i28rlmbvmfjbl8p2n3ril0pptcmcu9d1.gz"),
    3: ("images_003.tar.gz", "https://nihcc.box.com/shared/static/f1t00wrtdk94satdfb9olcolqx20z2jp.gz"),
    4: ("images_004.tar.gz", "https://nihcc.box.com/shared/static/0aowwzs5lhjrceb3qp67ahp0rd1l1etg.gz"),
    5: ("images_005.tar.gz", "https://nihcc.box.com/shared/static/v5e3goj22zr6h8tzualxfsqlqaygfbsn.gz"),
    6: ("images_006.tar.gz", "https://nihcc.box.com/shared/static/asi7ikud9jwnkrnkj99jnpfkjdes7l6l.gz"),
    7: ("images_007.tar.gz", "https://nihcc.box.com/shared/static/jn1b4mw4n6lnh74ovmcjb8y48h8xj07n.gz"),
    8: ("images_008.tar.gz", "https://nihcc.box.com/shared/static/tvpxmn7qyrgl0w8wfh9kqfjskv6nmm1j.gz"),
    9: ("images_009.tar.gz", "https://nihcc.box.com/shared/static/upyy3ml7qdumlgk2rfcvlb9k6gvqq2pj.gz"),
    10: ("images_010.tar.gz", "https://nihcc.box.com/shared/static/l6nilvfa9cg3s28tqv1qc1olm3gnz54p.gz"),
    11: ("images_011.tar.gz", "https://nihcc.box.com/shared/static/hhq8fkdgvcari67vfhs7ppg2w6ni4jze.gz"),
    12: ("images_012.tar.gz", "https://nihcc.box.com/shared/static/ioqwiy20ihqwyr8pf4c24eazhh281pbu.gz"),
}


def load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_paths(cfg: Dict[str, Any], base_dir: Path) -> Dict[str, Path]:
    raw_paths = cfg["paths"]
    resolved: Dict[str, Path] = {}
    for k, v in raw_paths.items():
        p = Path(v)
        resolved[k] = p if p.is_absolute() else (base_dir / p)
    for k in ("processed_dir", "masks_dir", "checkpoints_dir", "outputs_dir", "mlruns_dir"):
        resolved[k].mkdir(parents=True, exist_ok=True)
    return resolved


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(cfg: Dict[str, Any]) -> torch.device:
    req = str(cfg.get("hardware", {}).get("device", "auto")).lower()
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Config requested CUDA, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if req == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_batch_size(cfg: Dict[str, Any], key: str, device: torch.device) -> int:
    val = cfg.get("hardware", {}).get(key, "auto")
    if isinstance(val, int) and val > 0:
        return val
    if device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        if key == "seg_batch_size":
            return 32 if vram_gb >= 20 else (16 if vram_gb >= 8 else 8)
        return 64 if vram_gb >= 24 else (32 if vram_gb >= 10 else 16)
    return 4 if key == "seg_batch_size" else 16


def resolve_num_workers(cfg: Dict[str, Any]) -> int:
    nw = int(cfg.get("hardware", {}).get("num_workers", 2))
    if platform.system() == "Windows":
        # Safe multiprocessing on Windows CLI; 0 avoids spawn/pickle overhead in small runs
        return min(nw, 2) if nw > 0 else 0
    return max(0, nw)


def get_amp_tools(cfg: Dict[str, Any], device: torch.device):
    use_amp = bool(cfg.get("hardware", {}).get("amp", True)) and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        autocast_fn = lambda: torch.amp.autocast("cuda", enabled=use_amp) if use_amp else nullcontext()
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        autocast_fn = lambda: torch.cuda.amp.autocast(enabled=use_amp) if use_amp else nullcontext()
    return use_amp, scaler, autocast_fn


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def apply_patient_limit(df: pd.DataFrame, limit_images: Optional[int], seed: int = 42) -> Tuple[pd.DataFrame, bool]:
    """
    Pilot-mode patient-level subsampling: keeps whole patients up to ~limit_images
    so patient-disjointness is never violated.
    """
    if limit_images is None or limit_images <= 0 or len(df) <= limit_images:
        return df.reset_index(drop=True), False
    rng = np.random.default_rng(seed)
    patients = np.array(sorted(df["Patient ID"].unique()))
    rng.shuffle(patients)
    selected_pids: List[Any] = []
    count = 0
    pid_counts = df.groupby("Patient ID").size().to_dict()
    for pid in patients:
        selected_pids.append(pid)
        count += pid_counts[pid]
        if count >= limit_images:
            break
    sub = df[df["Patient ID"].isin(set(selected_pids))].copy().reset_index(drop=True)
    return sub, True


def encode_finding_labels(finding_str: Any) -> np.ndarray:
    """
    Encodes NIH Finding Labels string into a 14-dim binary float32 vector.
    'No Finding' -> all-zero vector.
    """
    vec = np.zeros(len(STANDARD_DISEASES), dtype=np.float32)
    if pd.isna(finding_str):
        return vec
    tokens = {t.strip() for t in str(finding_str).split("|") if t.strip()}
    if "No Finding" in tokens and len(tokens) == 1:
        return vec
    for idx, disease in enumerate(STANDARD_DISEASES):
        if disease in tokens:
            vec[idx] = 1.0
    return vec


# ============================================================================
# SECTION 1: VALIDATE STAGE
# ============================================================================

def _download_file_resumable(urls: List[str], dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    for url in urls:
        try:
            print(f"Downloading {dest_path.name} from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(dest_path, "wb") as out:
                total = resp.getheader("Content-Length")
                total_int = int(total) if total else None
                with tqdm(total=total_int, unit="B", unit_scale=True, desc=dest_path.name) as pbar:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        pbar.update(len(chunk))
            if dest_path.exists() and dest_path.stat().st_size > 100:
                return
        except Exception as exc:
            print(f"  [WARN] Mirror failed ({exc})")
            if dest_path.exists():
                dest_path.unlink()
    raise RuntimeError(f"Failed to download {dest_path.name} from all mirrors.")


def stage_validate(
    cfg: Dict[str, Any],
    paths: Dict[str, Path],
    dry_run: bool = False,
    download: bool = False,
) -> Dict[str, Any]:
    print("=" * 72)
    print("STAGE 1: VALIDATE ENVIRONMENT & DATASET")
    print("=" * 72)

    device = resolve_device(cfg)
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(paths["data_root"].anchor or ".")
    free_gb = disk.free / 1e9

    print(f"Python       : {sys.version.split()[0]} ({sys.executable})")
    print(f"OS           : {platform.platform()}")
    print(f"PyTorch      : {torch.__version__}")
    print(f"CUDA avail   : {torch.cuda.is_available()} (CUDA {torch.version.cuda})")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU          : {props.name} ({props.total_memory / 1e9:.2f} GB VRAM)")
    else:
        print("GPU          : None (CPU fallback active)")
    print(f"System RAM   : {vm.total / 1e9:.2f} GB total | {vm.available / 1e9:.2f} GB available")
    print(f"Free Disk    : {free_gb:.2f} GB")
    print(f"Data Root    : {paths['data_root']}")

    data_root = paths["data_root"]
    if dry_run:
        print("[DRY-RUN] Config and hardware validated. Skipping disk scan / download.")
        return {"dry_run": True, "device": str(device)}

    data_root.mkdir(parents=True, exist_ok=True)
    csv_candidates = list(data_root.glob("Data_Entry_2017*.csv"))
    image_files = [p for p in data_root.rglob("*.png") if p.is_file()]

    if download:
        batches = [int(b) for b in cfg.get("data", {}).get("download_batches", [1]) if int(b) in IMAGE_BATCH_URLS]
        img_dir = data_root / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        missing_batches = [
            b for b in batches if not (img_dir / f".{IMAGE_BATCH_URLS[b][0]}.done").exists()
        ]
        need_meta = any(
            not ((data_root / fname).exists() and (data_root / fname).stat().st_size > 1000)
            for fname in METADATA_URLS
        )
        if need_meta or missing_batches:
            est_gb = len(missing_batches) * 4.5 + (0.2 if need_meta else 0.0)
            if free_gb < est_gb:
                raise RuntimeError(
                    f"Insufficient disk space for batches {missing_batches} (~{est_gb:.1f} GB required, {free_gb:.2f} GB free)."
                )
            print(f"\n[DOWNLOAD] Disk check passed ({free_gb:.2f} GB free). Downloading missing metadata/batches {missing_batches}...")
            for fname, urls in METADATA_URLS.items():
                fpath = data_root / fname
                if not (fpath.exists() and fpath.stat().st_size > 1000):
                    _download_file_resumable(urls, fpath)

            for b_idx in missing_batches:
                bname, url = IMAGE_BATCH_URLS[b_idx]
                tar_path = data_root / bname
                _download_file_resumable([url], tar_path)
                print(f"Extracting {bname} ...")
                with tarfile.open(tar_path, "r:gz") as tar:
                    for m in tqdm(tar.getmembers(), desc=f"Extract {bname}"):
                        if m.isfile():
                            m.name = os.path.basename(m.name)
                            tar.extract(m, path=str(img_dir))
                tar_path.unlink()
                (img_dir / f".{bname}.done").touch()

            csv_candidates = list(data_root.glob("Data_Entry_2017*.csv"))
            image_files = [p for p in data_root.rglob("*.png") if p.is_file()]

    # Index images & check duplicates
    index_map: Dict[str, str] = {}
    duplicates: List[str] = []
    for p in image_files:
        if p.name in index_map:
            duplicates.append(p.name)
        else:
            index_map[p.name] = str(p.resolve())

    missing_images: List[str] = []
    total_meta_rows = 0
    if csv_candidates:
        meta_df = pd.read_csv(csv_candidates[0])
        meta_df.columns = [c.strip() for c in meta_df.columns]
        total_meta_rows = len(meta_df)
        missing_images = [img for img in meta_df["Image Index"].astype(str) if img not in index_map]
    else:
        print("\n[MISSING DATA] Data_Entry_2017.csv not found in data_root.")
        print(f"Place ChestX-ray14 files in {data_root} or run: python pipeline.py validate --download")

    is_complete = bool(csv_candidates) and len(missing_images) == 0 and total_meta_rows >= 112120
    report = {
        "total_indexed_images": len(index_map),
        "duplicate_filenames": len(duplicates),
        "metadata_rows": total_meta_rows,
        "missing_from_disk": len(missing_images),
        "is_complete_dataset": is_complete,
    }
    with open(paths["processed_dir"] / "image_index.json", "w", encoding="utf-8") as f:
        json.dump(index_map, f)
    with open(paths["processed_dir"] / "validation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Indexed PNGs : {len(index_map):,}")
    print(f"Duplicates   : {len(duplicates):,}")
    if csv_candidates:
        print(f"Metadata rows: {total_meta_rows:,} | Missing on disk: {len(missing_images):,}")
        if not is_complete:
            print("[NOTICE] Partial dataset detected (not full 112,120-image ChestX-ray14).")
    return report


# ============================================================================
# SECTION 2: PREPARE STAGE (PATIENT-LEVEL SPLITTING)
# ============================================================================

def build_patient_disjoint_splits(
    meta_raw: pd.DataFrame,
    official_test_set: set,
    image_index: Dict[str, str],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    df = meta_raw.copy()
    df.columns = [c.strip() for c in df.columns]
    df = df[df["Image Index"].astype(str).isin(image_index)].copy().reset_index(drop=True)
    if len(df) == 0:
        raise RuntimeError("Zero metadata rows matched indexed images on disk.")

    df["image_path"] = df["Image Index"].astype(str).map(image_index)
    encoded = np.vstack([encode_finding_labels(s) for s in df["Finding Labels"]])
    for i, d in enumerate(STANDARD_DISEASES):
        df[d] = encoded[:, i]

    is_test = df["Image Index"].astype(str).isin(official_test_set)
    test_df = df[is_test].copy()
    tv_df = df[~is_test].copy()

    # Enforce patient-level isolation between official test and train_val
    test_patients = set(test_df["Patient ID"].unique())
    conflict_patients = set(tv_df["Patient ID"].unique()) & test_patients
    if conflict_patients:
        print(f"[INFO] Removing {len(conflict_patients)} patients from train_val that overlap with official test.")
        tv_df = tv_df[~tv_df["Patient ID"].isin(test_patients)].copy()

    rng = np.random.default_rng(seed)
    tv_patients = np.array(sorted(tv_df["Patient ID"].unique()))
    if len(tv_patients) < 2:
        raise RuntimeError("Not enough train_val patients to create train and val splits.")
    rng.shuffle(tv_patients)
    n_val = max(1, int(round(val_ratio * len(tv_patients))))
    val_patients = set(tv_patients[:n_val])

    tv_df["split"] = tv_df["Patient ID"].apply(lambda pid: "val" if pid in val_patients else "train")
    test_df["split"] = "test"

    out = pd.concat([tv_df, test_df], ignore_index=True)
    cols = ["Image Index", "Patient ID", "Finding Labels"] + STANDARD_DISEASES + ["image_path", "split"]
    out = out[cols].copy()

    p_train = set(out[out["split"] == "train"]["Patient ID"])
    p_val = set(out[out["split"] == "val"]["Patient ID"])
    p_test = set(out[out["split"] == "test"]["Patient ID"])
    assert len(p_train & p_val) == 0, "Patient leakage detected: train vs val"
    assert len(p_train & p_test) == 0, "Patient leakage detected: train vs test"
    assert len(p_val & p_test) == 0, "Patient leakage detected: val vs test"
    return out


def stage_prepare(cfg: Dict[str, Any], paths: Dict[str, Path], dry_run: bool = False) -> None:
    print("=" * 72)
    print("STAGE 2: PREPARE NORMALIZED METADATA & PATIENT-DISJOINT SPLITS")
    print("=" * 72)

    data_root = paths["data_root"]
    proc_dir = paths["processed_dir"]
    idx_file = proc_dir / "image_index.json"
    csv_candidates = list(data_root.glob("Data_Entry_2017*.csv"))
    tv_list = data_root / "train_val_list.txt"
    test_list = data_root / "test_list.txt"

    if not idx_file.exists() or not csv_candidates:
        raise FileNotFoundError("Missing image_index.json or Data_Entry_2017.csv. Run `python pipeline.py validate` first.")

    if dry_run:
        print(f"[DRY-RUN] Found metadata {csv_candidates[0]} and image index {idx_file}.")
        return

    with open(idx_file, "r", encoding="utf-8") as f:
        image_index = json.load(f)

    if not test_list.exists():
        _download_file_resumable(METADATA_URLS["test_list.txt"], test_list)
    if not tv_list.exists():
        _download_file_resumable(METADATA_URLS["train_val_list.txt"], tv_list)

    with open(test_list, "r", encoding="utf-8") as f:
        official_test = {line.strip() for line in f if line.strip()}

    meta_raw = pd.read_csv(csv_candidates[0])
    seed = int(cfg.get("training", {}).get("seed", 42))
    val_ratio = float(cfg.get("data", {}).get("val_ratio", 0.15))
    df_all = build_patient_disjoint_splits(meta_raw, official_test, image_index, val_ratio=val_ratio, seed=seed)

    df_all.to_csv(proc_dir / "metadata_normalized.csv", index=False)
    for sp, fname in [("train", "train_full.csv"), ("val", "val.csv"), ("test", "test.csv")]:
        sub = df_all[df_all["split"] == sp].reset_index(drop=True)
        sub.to_csv(proc_dir / fname, index=False)
        pos_rate = (sub[STANDARD_DISEASES].sum(axis=1) > 0).mean() * 100.0
        print(f"  {sp:<5s}: {len(sub):7,d} images | {sub['Patient ID'].nunique():6,d} patients | >=1 finding: {pos_rate:5.2f}%")


# ============================================================================
# SECTION 3: SAMPLE STAGE (PATIENT-LEVEL TRAIN REDUCTION & POS_WEIGHT)
# ============================================================================

def sample_train_patients(
    train_df: pd.DataFrame,
    neg_keep_ratio: float = 0.50,
    seed: int = 42,
    max_pos_weight: float = 10.0,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, float]]:
    df = train_df.copy().reset_index(drop=True)
    has_pos = df[STANDARD_DISEASES].sum(axis=1) > 0
    pos_patients = sorted(df.loc[has_pos, "Patient ID"].unique())
    all_patients = sorted(df["Patient ID"].unique())
    neg_only_patients = sorted(set(all_patients) - set(pos_patients))

    rng = np.random.default_rng(seed)
    neg_arr = np.array(neg_only_patients)
    rng.shuffle(neg_arr)
    n_keep_neg = int(round(neg_keep_ratio * len(neg_arr)))
    kept_neg_patients = set(neg_arr[:n_keep_neg].tolist())
    kept_patients = set(pos_patients) | kept_neg_patients

    reduced = df[df["Patient ID"].isin(kept_patients)].copy().reset_index(drop=True)

    # Compute safe pos_weight from reduced train labels
    pos_weights: Dict[str, float] = {}
    n_total = len(reduced)
    for d in STANDARD_DISEASES:
        pos = float(reduced[d].sum())
        neg = float(n_total - pos)
        if pos <= 0.0:
            pos_weights[d] = 1.0  # Safe fallback for zero-positive classes
        else:
            pos_weights[d] = float(np.clip(neg / pos, 1.0, max_pos_weight))

    stats = {
        "orig_images": int(len(df)),
        "reduced_images": int(len(reduced)),
        "reduction_pct": float((1.0 - len(reduced) / max(len(df), 1)) * 100.0),
        "orig_patients": int(len(all_patients)),
        "reduced_patients": int(len(kept_patients)),
        "pos_patients_kept": int(len(pos_patients)),
        "neg_only_patients_total": int(len(neg_only_patients)),
        "neg_only_patients_kept": int(len(kept_neg_patients)),
        "per_disease_before": {d: int(df[d].sum()) for d in STANDARD_DISEASES},
        "per_disease_after": {d: int(reduced[d].sum()) for d in STANDARD_DISEASES},
    }
    return reduced, stats, pos_weights


def stage_sample(cfg: Dict[str, Any], paths: Dict[str, Path], dry_run: bool = False) -> None:
    print("=" * 72)
    print("STAGE 3: PATIENT-LEVEL TRAIN SAMPLING & POS_WEIGHT COMPUTATION")
    print("=" * 72)

    proc_dir = paths["processed_dir"]
    train_full_path = proc_dir / "train_full.csv"
    if not train_full_path.exists():
        raise FileNotFoundError("Missing train_full.csv. Run `python pipeline.py prepare` first.")
    if dry_run:
        print(f"[DRY-RUN] Found {train_full_path}.")
        return

    df_train = pd.read_csv(train_full_path)
    seed = int(cfg.get("training", {}).get("seed", 42))
    neg_ratio = float(cfg.get("data", {}).get("negative_patient_keep_ratio", 0.50))
    max_pw = float(cfg.get("data", {}).get("max_pos_weight", 10.0))

    reduced, stats, pos_weights = sample_train_patients(
        df_train, neg_keep_ratio=neg_ratio, seed=seed, max_pos_weight=max_pw
    )
    reduced.to_csv(proc_dir / "train_reduced.csv", index=False)
    with open(proc_dir / "pos_weights.json", "w", encoding="utf-8") as f:
        json.dump(pos_weights, f, indent=2)
    with open(proc_dir / "sampling_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"Images  : {stats['orig_images']:,} -> {stats['reduced_images']:,} ({stats['reduction_pct']:.2f}% reduction)")
    print(f"Patients: {stats['orig_patients']:,} -> {stats['reduced_patients']:,} "
          f"(pos kept: {stats['pos_patients_kept']:,}, neg-only kept: {stats['neg_only_patients_kept']:,}/{stats['neg_only_patients_total']:,})")
    print("Per-disease positives (before -> after):")
    for d in STANDARD_DISEASES:
        print(f"  {d:<20s}: {stats['per_disease_before'][d]:6,d} -> {stats['per_disease_after'][d]:6,d} | pos_weight={pos_weights[d]:.2f}")


# ============================================================================
# SECTION 4: SEGMENT STAGE (TORCHXRAYVISION PSPNET + MEMMAP CACHE)
# ============================================================================

class AnatomicalSegmenter:
    """ChestX-Det PSPNet anatomical segmenter for Lung (L|R) and Heart|Mediastinum."""

    def __init__(self, device: torch.device):
        import torchxrayvision as xrv
        self.device = device
        self.model = xrv.baseline_models.chestx_det.PSPNet().to(device)
        self.model.eval()
        targets = list(self.model.targets)
        self.idx_left_lung = targets.index("Left Lung")
        self.idx_right_lung = targets.index("Right Lung")
        self.idx_heart = targets.index("Heart")
        self.idx_mediastinum = targets.index("Mediastinum")
        self._xrv = xrv

    @staticmethod
    def refine_mask(binary_mask: np.ndarray, keep_top_k: int = 2) -> np.ndarray:
        """Conservative closing, interior hole fill, and largest component filtering."""
        m = (binary_mask > 0).astype(np.uint8)
        if m.sum() == 0:
            return m
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)

        # Keep largest connected components (2 for bilateral lungs, 1 for heart/mediastinum)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            order = np.argsort(areas)[::-1][:keep_top_k] + 1
            filtered = np.isin(labels, order).astype(np.uint8)
        else:
            filtered = closed

        # Fill interior holes via border flood-fill
        h, w = filtered.shape
        flood = filtered.copy()
        ff_mask = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(flood, ff_mask, (0, 0), 1)
        holes = 1 - flood
        return np.clip(filtered | holes, 0, 1).astype(np.uint8)

    @staticmethod
    def compute_biomarkers(lung_mask: np.ndarray, heart_mask: np.ndarray) -> Tuple[float, float, bool]:
        lung_area_ratio = float(lung_mask.mean())
        heart_cols = np.where(heart_mask.any(axis=0))[0]
        thorax_cols = np.where(lung_mask.any(axis=0))[0]
        if len(heart_cols) > 0 and len(thorax_cols) > 0:
            heart_w = float(heart_cols.max() - heart_cols.min() + 1)
            thorax_w = float(thorax_cols.max() - thorax_cols.min() + 1)
            ctr = min(heart_w / max(thorax_w, 1.0), 1.0)
        else:
            ctr = 0.0
        is_valid = (0.03 <= lung_area_ratio <= 0.85) and (heart_mask.sum() > 0)
        return lung_area_ratio, ctr, is_valid

    @torch.no_grad()
    def predict_batch(self, img_paths: List[str], out_size: int = 224) -> Tuple[np.ndarray, np.ndarray]:
        tensors = []
        for p in img_paths:
            with Image.open(p) as im:
                arr = np.array(im.convert("L").resize((512, 512), Image.Resampling.BILINEAR), dtype=np.float32)
            arr_norm = self._xrv.datasets.normalize(arr, maxval=255.0)
            tensors.append(torch.from_numpy(arr_norm).unsqueeze(0))
        batch_t = torch.stack(tensors, dim=0).to(self.device)
        logits = self.model(batch_t)
        probs = torch.sigmoid(logits)

        lung_p = torch.maximum(probs[:, self.idx_left_lung], probs[:, self.idx_right_lung])
        heart_p = torch.maximum(probs[:, self.idx_heart], probs[:, self.idx_mediastinum])

        lung_small = F.interpolate(lung_p.unsqueeze(1), size=(out_size, out_size), mode="bilinear", align_corners=False).squeeze(1).cpu().numpy()
        heart_small = F.interpolate(heart_p.unsqueeze(1), size=(out_size, out_size), mode="bilinear", align_corners=False).squeeze(1).cpu().numpy()

        lung_masks = np.stack([self.refine_mask(m >= 0.5, keep_top_k=2) for m in lung_small], axis=0)
        heart_masks = np.stack([self.refine_mask(m >= 0.5, keep_top_k=1) for m in heart_small], axis=0)
        return lung_masks, heart_masks


def stage_segment(
    cfg: Dict[str, Any],
    paths: Dict[str, Path],
    dry_run: bool = False,
    limit_images: Optional[int] = None,
) -> None:
    print("=" * 72)
    print("STAGE 4: ANATOMICAL SEGMENTATION (PSPNET -> MEMMAP CACHE)")
    print("=" * 72)

    proc_dir = paths["processed_dir"]
    masks_dir = paths["masks_dir"]
    qc_dir = paths["outputs_dir"] / "segmentation_qc"
    qc_dir.mkdir(parents=True, exist_ok=True)

    req_files = [proc_dir / "train_reduced.csv", proc_dir / "val.csv", proc_dir / "test.csv"]
    for rf in req_files:
        if not rf.exists():
            raise FileNotFoundError(f"Missing {rf}. Run `prepare` and `sample` stages first.")

    seed = int(cfg.get("training", {}).get("seed", 42))
    dfs = []
    for rf in req_files:
        sub_df = pd.read_csv(rf)
        if limit_images is not None:
            sub_df, _ = apply_patient_limit(sub_df, max(4, limit_images // 3), seed=seed)
        dfs.append(sub_df)

    manifest = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["Image Index"]).reset_index(drop=True)
    n_total = len(manifest)
    img_size = int(cfg.get("data", {}).get("image_size", 224))

    if dry_run:
        print(f"[DRY-RUN] Would segment {n_total:,} unique images into uint8 memmap [{n_total}, 2, {img_size}, {img_size}].")
        return

    memmap_path = masks_dir / "masks_224.dat"
    index_csv_path = masks_dir / "mask_index.csv"

    # Load or initialize index CSV + memmap cleanly (never positional without Image Index verification)
    manifest_ids = set(manifest["Image Index"].astype(str))
    if index_csv_path.exists() and memmap_path.exists():
        idx_df = pd.read_csv(index_csv_path)
        if manifest_ids.issubset(set(idx_df["Image Index"].astype(str))):
            mm_mode = "r+"
            n_mm = len(idx_df)
        else:
            idx_df = pd.DataFrame({
                "Image Index": manifest["Image Index"],
                "row_idx": np.arange(n_total, dtype=np.int64),
                "done": np.zeros(n_total, dtype=np.int32),
                "is_valid": np.zeros(n_total, dtype=np.int32),
                "lung_area_ratio": np.zeros(n_total, dtype=np.float32),
                "ctr": np.zeros(n_total, dtype=np.float32),
            })
            mm_mode = "w+"
            n_mm = n_total
    else:
        idx_df = pd.DataFrame({
            "Image Index": manifest["Image Index"],
            "row_idx": np.arange(n_total, dtype=np.int64),
            "done": np.zeros(n_total, dtype=np.int32),
            "is_valid": np.zeros(n_total, dtype=np.int32),
            "lung_area_ratio": np.zeros(n_total, dtype=np.float32),
            "ctr": np.zeros(n_total, dtype=np.float32),
        })
        mm_mode = "w+"
        n_mm = n_total

    memmap = np.memmap(memmap_path, dtype=np.uint8, mode=mm_mode, shape=(n_mm, 2, img_size, img_size))
    in_manifest = idx_df["Image Index"].astype(str).isin(manifest_ids).values
    todo_mask = in_manifest & (idx_df["done"].values == 0)
    todo_positions = np.where(todo_mask)[0]

    print(f"Total target images: {n_total:,} | Already cached: {int((in_manifest & (idx_df['done'].values == 1)).sum()):,} | Remaining: {len(todo_positions):,}")

    if len(todo_positions) > 0:
        device = resolve_device(cfg)
        seg_bs = resolve_batch_size(cfg, "seg_batch_size", device)
        segmenter = AnatomicalSegmenter(device)
        t0 = time.time()

        path_lookup = dict(zip(manifest["Image Index"], manifest["image_path"]))
        qc_saved = 0

        for start in tqdm(range(0, len(todo_positions), seg_bs), desc="Segmenting"):
            batch_pos = todo_positions[start:start + seg_bs]
            batch_ids = [idx_df.loc[p, "Image Index"] for p in batch_pos]
            batch_paths = [path_lookup[iid] for iid in batch_ids]

            lung_m, heart_m = segmenter.predict_batch(batch_paths, out_size=img_size)
            for j, pos in enumerate(batch_pos):
                r_idx = int(idx_df.loc[pos, "row_idx"])
                memmap[r_idx, 0] = lung_m[j]
                memmap[r_idx, 1] = heart_m[j]
                lar, ctr, is_val = segmenter.compute_biomarkers(lung_m[j], heart_m[j])
                idx_df.loc[pos, "done"] = 1
                idx_df.loc[pos, "is_valid"] = int(is_val)
                idx_df.loc[pos, "lung_area_ratio"] = lar
                idx_df.loc[pos, "ctr"] = ctr

                if qc_saved < 8:
                    with Image.open(batch_paths[j]) as im:
                        x_arr = np.array(im.convert("L").resize((img_size, img_size)), dtype=np.float32) / 255.0
                    rgb = np.stack([x_arr, lung_m[j].astype(np.float32), heart_m[j].astype(np.float32)], axis=-1)
                    fig, ax = plt.subplots(1, 4, figsize=(12, 3))
                    ax[0].imshow(x_arr, cmap="gray"); ax[0].set_title("Original")
                    ax[1].imshow(lung_m[j], cmap="gray"); ax[1].set_title(f"Lung ({lar:.2f})")
                    ax[2].imshow(heart_m[j], cmap="gray"); ax[2].set_title(f"Heart (CTR={ctr:.2f})")
                    ax[3].imshow(rgb); ax[3].set_title("3-Ch Input")
                    for a in ax: a.axis("off")
                    plt.tight_layout()
                    plt.savefig(qc_dir / f"qc_{Path(batch_ids[j]).stem}.png", dpi=120)
                    plt.close(fig)
                    qc_saved += 1

            if (start // seg_bs) % 10 == 0:
                memmap.flush()
                idx_df.to_csv(index_csv_path, index=False)

        memmap.flush()
        idx_df.to_csv(index_csv_path, index=False)
        elapsed = time.time() - t0
        print(f"Segmentation throughput: {len(todo_positions) / max(elapsed, 1e-6):.2f} img/s ({elapsed:.1f}s)")

    # Save anatomical biomarkers & report invalid/empty mask frequency
    bio_df = idx_df[["Image Index", "is_valid", "lung_area_ratio", "ctr"]].copy()
    bio_df.to_csv(proc_dir / "anatomical_biomarkers.csv", index=False)
    n_invalid = int((idx_df["is_valid"] == 0).sum())
    print(f"Mask QC: {n_total - n_invalid:,}/{n_total:,} valid | {n_invalid:,} empty/invalid ({n_invalid / max(n_total, 1) * 100:.2f}%)")


# ============================================================================
# SECTION 5: DATASETS, PATCH DROPOUT & DENSENET-121 MODEL
# ============================================================================

class PatchDropoutCutout:
    """Configurable Cutout / Patch Dropout applied during training only."""

    def __init__(
        self,
        p: float = 0.4,
        num_holes: int = 2,
        min_size: int = 16,
        max_size: int = 36,
        drop_masks: bool = False,
    ):
        self.p = p
        self.num_holes = num_holes
        self.min_size = min_size
        self.max_size = max_size
        self.drop_masks = drop_masks

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return tensor
        out = tensor.clone()
        _, h, w = out.shape
        for _ in range(self.num_holes):
            hh = random.randint(self.min_size, min(self.max_size, h))
            ww = random.randint(self.min_size, min(self.max_size, w))
            y0 = random.randint(0, max(0, h - hh))
            x0 = random.randint(0, max(0, w - ww))
            if self.drop_masks:
                out[:, y0:y0 + hh, x0:x0 + ww] = 0.0
            else:
                # Drop out only the X-ray intensity channel; preserve anatomical boundary priors
                out[0, y0:y0 + hh, x0:x0 + ww] = 0.0
        return out


class ChestXrayDualModeDataset(Dataset):
    """
    Unified dataset for both 'baseline' and 'anatomical' models.
    For anatomical mode, looks up masks via Image Index -> row_idx (never positional),
    applies identical spatial transforms (horizontal flip) to image and masks,
    and never intensity-normalizes the binary masks.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        mode: str = "baseline",
        img_size: int = 224,
        is_train: bool = False,
        memmap_path: Optional[Path] = None,
        mask_index_df: Optional[pd.DataFrame] = None,
        cutout_cfg: Optional[Dict[str, Any]] = None,
    ):
        assert mode in ("baseline", "anatomical")
        self.df = df.reset_index(drop=True)
        self.mode = mode
        self.img_size = img_size
        self.is_train = is_train
        self.targets = self.df[STANDARD_DISEASES].values.astype(np.float32)

        self.memmap_path = memmap_path
        self._memmap: Optional[np.memmap] = None
        self.mask_row_lookup: Dict[str, int] = {}
        if mode == "anatomical":
            if memmap_path is None or mask_index_df is None or not memmap_path.exists():
                raise FileNotFoundError("Anatomical mode requires memmap_path and mask_index_df.")
            self.n_mm = len(mask_index_df)
            self.mask_row_lookup = dict(zip(mask_index_df["Image Index"].astype(str), mask_index_df["row_idx"].astype(int)))
            missing = [iid for iid in self.df["Image Index"].astype(str) if iid not in self.mask_row_lookup]
            if missing:
                raise KeyError(f"{len(missing)} images missing from mask_index.csv (e.g. {missing[0]}). Run `segment` first.")

        cc = cutout_cfg or {}
        self.use_cutout = bool(is_train and mode == "anatomical" and cc.get("enabled", True))
        self.cutout = PatchDropoutCutout(
            p=float(cc.get("p", 0.4)),
            num_holes=int(cc.get("num_holes", 2)),
            min_size=int(cc.get("min_size", 16)),
            max_size=int(cc.get("max_size", 36)),
            drop_masks=bool(cc.get("drop_masks", False)),
        )

    def _get_memmap(self) -> np.memmap:
        if self._memmap is None:
            self._memmap = np.memmap(
                self.memmap_path, dtype=np.uint8, mode="r", shape=(self.n_mm, 2, self.img_size, self.img_size)
            )
        return self._memmap

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = self.df.loc[idx, "image_path"]
        img_id = str(self.df.loc[idx, "Image Index"])
        with Image.open(img_path) as im:
            im_gray = im.convert("L").resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        x_arr = np.array(im_gray, dtype=np.float32) / 255.0

        if self.mode == "baseline":
            # Replicate grayscale to [X, X, X] and apply ImageNet normalization
            x_rgb = np.stack([(x_arr - 0.485) / 0.229, (x_arr - 0.456) / 0.224, (x_arr - 0.406) / 0.225], axis=0)
            tensor = torch.from_numpy(x_rgb.astype(np.float32))
            if self.is_train and random.random() < 0.5:
                tensor = torch.flip(tensor, dims=[2])
        else:
            mm = self._get_memmap()
            r_idx = self.mask_row_lookup[img_id]
            masks = mm[r_idx].astype(np.float32)  # [2, H, W] in {0.0, 1.0}, NEVER intensity-normalized
            x_norm = (x_arr - 0.485) / 0.229
            tensor = torch.from_numpy(np.stack([x_norm, masks[0], masks[1]], axis=0).astype(np.float32))
            # Identical spatial transform (horizontal flip) across image and both masks
            if self.is_train and random.random() < 0.5:
                tensor = torch.flip(tensor, dims=[2])
            if self.use_cutout:
                tensor = self.cutout(tensor)

        return tensor, torch.tensor(self.targets[idx], dtype=torch.float32)


class DenseNet121Classifier(nn.Module):
    """Shared 14-logit DenseNet-121 classifier (pretrained conv1 kept for both 3-ch modes)."""

    def __init__(self, num_classes: int = 14, dropout: float = 0.3, pretrained: bool = True):
        super().__init__()
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.densenet121(weights=weights)
        in_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


# ============================================================================
# SECTION 6: METRICS & SHARED TRAINING ENGINE (WITH LOCAL MLFLOW)
# ============================================================================

def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    if thresholds is None:
        thresholds = np.full(y_true.shape[1], 0.5, dtype=np.float32)
    per_class: Dict[str, Dict[str, Any]] = {}
    aucs, prs, f1s, precs, recs, specs = [], [], [], [], [], []
    undefined_notes: List[str] = []

    for i, name in enumerate(STANDARD_DISEASES):
        yt = y_true[:, i]
        yp = y_prob[:, i]
        valid = ~np.isnan(yt)
        yt, yp = yt[valid].astype(int), yp[valid]
        yb = (yp >= thresholds[i]).astype(int)

        if len(np.unique(yt)) < 2:
            undefined_notes.append(f"{name}: single-class ground truth")
            per_class[name] = {
                "roc_auc": float("nan"), "pr_auc": float("nan"),
                "f1": float("nan"), "precision": float("nan"),
                "recall": float("nan"), "specificity": float("nan"),
                "tn": 0, "fp": 0, "fn": 0, "tp": 0,
            }
            continue

        auc = float(roc_auc_score(yt, yp))
        pr = float(average_precision_score(yt, yp))
        f1 = float(f1_score(yt, yb, zero_division=0))
        prec = float(precision_score(yt, yb, zero_division=0))
        rec = float(recall_score(yt, yb, zero_division=0))
        tn, fp, fn, tp = confusion_matrix(yt, yb, labels=[0, 1]).ravel()
        spec = float(tn / max(tn + fp, 1))

        per_class[name] = {
            "roc_auc": auc, "pr_auc": pr, "f1": f1,
            "precision": prec, "recall": rec, "specificity": spec,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        }
        aucs.append(auc); prs.append(pr); f1s.append(f1)
        precs.append(prec); recs.append(rec); specs.append(spec)

    def _safe_mean(vals: List[float]) -> float:
        return float(np.nanmean(vals)) if vals else float("nan")

    return {
        "macro_roc_auc": _safe_mean(aucs),
        "macro_pr_auc": _safe_mean(prs),
        "macro_f1": _safe_mean(f1s),
        "macro_precision": _safe_mean(precs),
        "macro_recall": _safe_mean(recs),
        "macro_specificity": _safe_mean(specs),
        "per_class": per_class,
        "undefined_notes": undefined_notes,
    }


def tune_thresholds_on_val(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    candidates = np.linspace(0.10, 0.85, 31)
    thrs = []
    for i in range(y_true.shape[1]):
        yt = y_true[:, i]
        yp = y_prob[:, i]
        if len(np.unique(yt)) < 2:
            thrs.append(0.5)
            continue
        best_t, best_f1 = 0.5, -1.0
        for t in candidates:
            yb = (yp >= t).astype(int)
            if yb.sum() == 0:
                continue
            f1 = f1_score(yt, yb, zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        thrs.append(best_t)
    return np.array(thrs, dtype=np.float32)


def _init_mlflow(mlruns_dir: Path):
    if importlib.util.find_spec("mlflow") is None:
        return None
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import mlflow
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    try:
        mlflow.set_tracking_uri(mlruns_dir.resolve().as_uri())
        mlflow.set_experiment("chestxray14_generalization")
    except Exception:
        sqlite_uri = f"sqlite:///{(mlruns_dir / 'mlflow.db').resolve().as_posix()}"
        mlflow.set_tracking_uri(sqlite_uri)
        mlflow.set_experiment("chestxray14_generalization")
    return mlflow


def stage_train(
    cfg: Dict[str, Any],
    paths: Dict[str, Path],
    model_name: str,
    dry_run: bool = False,
    limit_images: Optional[int] = None,
    resume: bool = False,
) -> None:
    print("=" * 72)
    print(f"STAGE 5: TRAIN MODEL ({model_name.upper()})")
    print("=" * 72)

    proc_dir = paths["processed_dir"]
    masks_dir = paths["masks_dir"]
    ckpt_dir = paths["checkpoints_dir"] / model_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_csv = proc_dir / "train_reduced.csv"
    val_csv = proc_dir / "val.csv"
    pw_json = proc_dir / "pos_weights.json"
    for req in (train_csv, val_csv, pw_json):
        if not req.exists():
            raise FileNotFoundError(f"Missing {req}. Run `prepare` and `sample` stages first.")

    if model_name == "anatomical":
        if not (masks_dir / "masks_224.dat").exists() or not (masks_dir / "mask_index.csv").exists():
            raise FileNotFoundError("Missing anatomical masks. Run `python pipeline.py segment` first.")

    if dry_run:
        print(f"[DRY-RUN] Training prerequisites verified for '{model_name}'.")
        return

    seed = int(cfg.get("training", {}).get("seed", 42))
    seed_everything(seed)
    device = resolve_device(cfg)
    batch_size = resolve_batch_size(cfg, "batch_size", device)
    num_workers = resolve_num_workers(cfg)
    use_amp, scaler, autocast_fn = get_amp_tools(cfg, device)

    df_train = pd.read_csv(train_csv)
    df_val = pd.read_csv(val_csv)
    is_pilot = False
    if limit_images is not None:
        df_train, p1 = apply_patient_limit(df_train, limit_images, seed=seed)
        df_val, p2 = apply_patient_limit(df_val, max(8, limit_images // 3), seed=seed)
        is_pilot = p1 or p2

    with open(pw_json, "r", encoding="utf-8") as f:
        pw_dict = json.load(f)
    pos_weights = torch.tensor([pw_dict[d] for d in STANDARD_DISEASES], dtype=torch.float32, device=device)

    img_size = int(cfg.get("data", {}).get("image_size", 224))
    mask_idx_df = pd.read_csv(masks_dir / "mask_index.csv") if model_name == "anatomical" else None
    mm_path = (masks_dir / "masks_224.dat") if model_name == "anatomical" else None
    cutout_cfg = cfg.get("training", {}).get("cutout", {})

    train_ds = ChestXrayDualModeDataset(df_train, mode=model_name, img_size=img_size, is_train=True, memmap_path=mm_path, mask_index_df=mask_idx_df, cutout_cfg=cutout_cfg)
    val_ds = ChestXrayDualModeDataset(df_val, mode=model_name, img_size=img_size, is_train=False, memmap_path=mm_path, mask_index_df=mask_idx_df)

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
        "persistent_workers": (num_workers > 0),
    }
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    dropout = float(cfg.get("training", {}).get(f"dropout_{model_name}", 0.3))
    epochs = 1 if is_pilot else int(cfg.get("training", {}).get("epochs", 8))
    lr = float(cfg.get("training", {}).get("lr", 1e-4))
    wd = float(cfg.get("training", {}).get("weight_decay", 1e-4))
    patience = int(cfg.get("training", {}).get("early_stopping_patience", 3))

    model = DenseNet121Classifier(num_classes=len(STANDARD_DISEASES), dropout=dropout, pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-6)

    best_ckpt_path = ckpt_dir / "best.pt"
    last_ckpt_path = ckpt_dir / "last.pt"
    history_csv_path = ckpt_dir / "history.csv"
    start_epoch = 1
    best_score = -1.0
    history: List[Dict[str, Any]] = []

    if resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt["best_score"])
        if history_csv_path.exists():
            history = pd.read_csv(history_csv_path).to_dict(orient="records")
        print(f"[RESUME] Resumed from {last_ckpt_path} at epoch {start_epoch} (best_score={best_score:.4f})")

    mlflow = _init_mlflow(paths["mlruns_dir"])
    manifest_hash = compute_file_sha256(train_csv)
    stats_path = proc_dir / "sampling_stats.json"
    if stats_path.exists():
        with open(stats_path, "r", encoding="utf-8") as f:
            s_info = json.load(f)
        sampling_pct = (s_info["reduced_images"] / max(s_info["orig_images"], 1)) * 100.0
    else:
        sampling_pct = float(cfg.get("data", {}).get("negative_patient_keep_ratio", 0.5)) * 100.0

    run_ctx = mlflow.start_run(run_name=f"{model_name}{'_pilot' if is_pilot else ''}") if mlflow else nullcontext()
    with run_ctx:
        if mlflow:
            mlflow.log_params({
                "model_name": model_name,
                "manifest_hash": manifest_hash,
                "sampling_pct": round(sampling_pct, 2),
                "seed": seed,
                "batch_size": batch_size,
                "epochs": epochs,
                "lr": lr,
                "pilot": is_pilot,
            })

        no_improve = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        for epoch in range(start_epoch, epochs + 1):
            t0 = time.time()
            model.train()
            running_loss = 0.0
            for x, y in tqdm(train_loader, desc=f"[{model_name}] Epoch {epoch}/{epochs}", leave=False):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with autocast_fn():
                    logits = model(x)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                running_loss += float(loss.item()) * y.size(0)

            scheduler.step()
            train_loss = running_loss / max(len(train_ds), 1)

            model.eval()
            val_loss = 0.0
            val_probs, val_trues = [], []
            with torch.no_grad():
                for x, y in val_loader:
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    with autocast_fn():
                        logits = model(x)
                        loss = criterion(logits, y)
                    val_loss += float(loss.item()) * y.size(0)
                    val_probs.append(torch.sigmoid(logits).cpu().numpy())
                    val_trues.append(y.cpu().numpy())

            val_loss /= max(len(val_ds), 1)
            val_metrics = compute_metrics(np.vstack(val_trues), np.vstack(val_probs))
            val_auc = val_metrics["macro_roc_auc"]
            val_auc_safe = -1.0 if np.isnan(val_auc) else val_auc

            elapsed = time.time() - t0
            print(f"Epoch {epoch:02d}/{epochs} ({elapsed:.1f}s, {len(train_ds)/max(elapsed,1e-6):.1f} img/s) | "
                  f"TrainLoss={train_loss:.4f} | ValLoss={val_loss:.4f} | ValAUC={val_auc:.4f}")

            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_roc_auc": val_auc,
                "val_macro_pr_auc": val_metrics["macro_pr_auc"],
                "val_macro_f1": val_metrics["macro_f1"],
            })
            pd.DataFrame(history).to_csv(history_csv_path, index=False)

            if mlflow:
                mlflow.log_metrics({
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_macro_roc_auc": 0.0 if np.isnan(val_auc) else val_auc,
                    "val_macro_pr_auc": 0.0 if np.isnan(val_metrics["macro_pr_auc"]) else val_metrics["macro_pr_auc"],
                    "val_macro_f1": 0.0 if np.isnan(val_metrics["macro_f1"]) else val_metrics["macro_f1"],
                }, step=epoch)

            state = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "epoch": epoch,
                "best_score": max(best_score, val_auc_safe),
                "config": cfg,
                "class_names": STANDARD_DISEASES,
                "seed": seed,
                "model_name": model_name,
                "is_pilot": is_pilot,
            }
            torch.save(state, last_ckpt_path)

            if val_auc_safe >= best_score:
                best_score = val_auc_safe
                no_improve = 0
                torch.save(state, best_ckpt_path)
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"Early stopping at epoch {epoch} (best ValAUC={best_score:.4f}).")
                    break

        if device.type == "cuda":
            print(f"Peak GPU Memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

        pd.DataFrame(history).to_csv(ckpt_dir / "history.csv", index=False)
        if mlflow:
            mlflow.log_param("checkpoint_path", str(best_ckpt_path))


# ============================================================================
# SECTION 7: EVALUATE STAGE
# ============================================================================

@torch.no_grad()
def _predict_loader(model: nn.Module, loader: DataLoader, device: torch.device, autocast_fn) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, trues = [], []
    for x, y in tqdm(loader, desc="Predicting", leave=False):
        x = x.to(device, non_blocking=True)
        with autocast_fn():
            logits = model(x)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        trues.append(y.numpy())
    return np.vstack(trues), np.vstack(probs)


def stage_evaluate(
    cfg: Dict[str, Any],
    paths: Dict[str, Path],
    dry_run: bool = False,
    limit_images: Optional[int] = None,
) -> None:
    print("=" * 72)
    print("STAGE 6: EVALUATE MODELS ON VALIDATION (THRESHOLDS) & TEST")
    print("=" * 72)

    proc_dir = paths["processed_dir"]
    masks_dir = paths["masks_dir"]
    out_dir = paths["outputs_dir"] / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    val_csv = proc_dir / "val.csv"
    test_csv = proc_dir / "test.csv"
    if not val_csv.exists() or not test_csv.exists():
        raise FileNotFoundError("Missing val.csv or test.csv. Run `prepare` first.")

    available_models = [
        m for m in ("baseline", "anatomical")
        if (paths["checkpoints_dir"] / m / "best.pt").exists()
    ]
    if not available_models:
        raise FileNotFoundError("No trained checkpoints found in checkpoints/{baseline,anatomical}/best.pt.")

    if dry_run:
        print(f"[DRY-RUN] Ready to evaluate models: {available_models}")
        return

    seed = int(cfg.get("training", {}).get("seed", 42))
    device = resolve_device(cfg)
    batch_size = resolve_batch_size(cfg, "batch_size", device)
    num_workers = resolve_num_workers(cfg)
    _, _, autocast_fn = get_amp_tools(cfg, device)
    img_size = int(cfg.get("data", {}).get("image_size", 224))

    df_val = pd.read_csv(val_csv)
    df_test = pd.read_csv(test_csv)
    is_pilot = False
    if limit_images is not None:
        df_val, p1 = apply_patient_limit(df_val, max(8, limit_images // 3), seed=seed)
        df_test, p2 = apply_patient_limit(df_test, max(8, limit_images // 3), seed=seed)
        is_pilot = p1 or p2

    mask_idx_df = pd.read_csv(masks_dir / "mask_index.csv") if "anatomical" in available_models else None
    mm_path = (masks_dir / "masks_224.dat") if "anatomical" in available_models else None

    comparison_rows = []
    per_disease_rows = []
    roc_curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    pr_curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for m_name in available_models:
        ckpt = torch.load(paths["checkpoints_dir"] / m_name / "best.pt", map_location=device, weights_only=False)
        dropout = float(cfg.get("training", {}).get(f"dropout_{m_name}", 0.3))
        model = DenseNet121Classifier(num_classes=len(STANDARD_DISEASES), dropout=dropout, pretrained=False).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

        val_ds = ChestXrayDualModeDataset(df_val, mode=m_name, img_size=img_size, is_train=False, memmap_path=mm_path, mask_index_df=mask_idx_df)
        test_ds = ChestXrayDualModeDataset(df_test, mode=m_name, img_size=img_size, is_train=False, memmap_path=mm_path, mask_index_df=mask_idx_df)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        val_true, val_prob = _predict_loader(model, val_loader, device, autocast_fn)
        thrs = tune_thresholds_on_val(val_true, val_prob)
        thr_dict = {d: float(thrs[i]) for i, d in enumerate(STANDARD_DISEASES)}
        with open(out_dir / f"thresholds_{m_name}.json", "w", encoding="utf-8") as f:
            json.dump(thr_dict, f, indent=2)

        test_true, test_prob = _predict_loader(model, test_loader, device, autocast_fn)
        m_def = compute_metrics(test_true, test_prob, None)
        m_tun = compute_metrics(test_true, test_prob, thrs)

        # Save per-sample predictions
        pred_df = df_test[["Image Index", "Patient ID", "Finding Labels"]].copy()
        for i, d in enumerate(STANDARD_DISEASES):
            pred_df[f"true_{d}"] = test_true[:, i]
            pred_df[f"prob_{d}"] = test_prob[:, i]
            pred_df[f"pred_{d}"] = (test_prob[:, i] >= thrs[i]).astype(int)
        pred_df.to_csv(out_dir / f"test_predictions_{m_name}.csv", index=False)

        tag = "pilot, experimental" if (is_pilot or ckpt.get("is_pilot", False)) else "full"
        comparison_rows.append({
            "model": m_name,
            "run_scope": tag,
            "macro_roc_auc": m_tun["macro_roc_auc"],
            "macro_pr_auc": m_tun["macro_pr_auc"],
            "macro_f1_default_0.5": m_def["macro_f1"],
            "macro_f1_val_tuned": m_tun["macro_f1"],
            "macro_precision_tuned": m_tun["macro_precision"],
            "macro_recall_tuned": m_tun["macro_recall"],
            "macro_specificity_tuned": m_tun["macro_specificity"],
        })

        for d in STANDARD_DISEASES:
            pc = m_tun["per_class"][d]
            per_disease_rows.append({"model": m_name, "disease": d, "threshold": thr_dict[d], **pc})

        if m_tun["undefined_notes"]:
            print(f"[{m_name}] Undefined metrics note: {m_tun['undefined_notes']}")

        # Aggregate micro ROC / PR curves for plotting
        if len(np.unique(test_true)) >= 2:
            fpr, tpr, _ = roc_curve(test_true.ravel(), test_prob.ravel())
            prec_c, rec_c, _ = precision_recall_curve(test_true.ravel(), test_prob.ravel())
            roc_curves[m_name] = (fpr, tpr)
            pr_curves[m_name] = (rec_c, prec_c)

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(out_dir / "model_comparison.csv", index=False)
    pd.DataFrame(per_disease_rows).to_csv(out_dir / "per_disease_metrics.csv", index=False)

    print("\n=== Model Comparison ===")
    print(comp_df.to_string(index=False))

    # Plots: ROC, PR, Loss curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for m_name, (fpr, tpr) in roc_curves.items():
        axes[0].plot(fpr, tpr, label=m_name)
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("Micro-Averaged ROC Curve")
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR"); axes[0].legend()

    for m_name, (rec_c, prec_c) in pr_curves.items():
        axes[1].plot(rec_c, prec_c, label=m_name)
    axes[1].set_title("Micro-Averaged PR Curve")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].legend()
    plt.tight_layout()
    plt.savefig(out_dir / "roc_pr_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for m_name in available_models:
        hist_file = paths["checkpoints_dir"] / m_name / "history.csv"
        if hist_file.exists():
            hdf = pd.read_csv(hist_file)
            ax.plot(hdf["epoch"], hdf["train_loss"], label=f"{m_name} train")
            ax.plot(hdf["epoch"], hdf["val_loss"], "--", label=f"{m_name} val")
    ax.set_title("Training & Validation Loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curves.png", dpi=150)
    plt.close(fig)


# ============================================================================
# SECTION 8: EXPLAIN STAGE (GRAD-CAM, OCCLUSION, OPTIONAL CAPTUM IG)
# ============================================================================

def compute_gradcam(model: DenseNet121Classifier, x_tensor: torch.Tensor, target_class: int, device: torch.device) -> np.ndarray:
    """Computes Grad-CAM from the final DenseNet block (non-inplace ReLU avoids hook errors)."""
    model.eval()
    x_in = x_tensor.unsqueeze(0).to(device).requires_grad_(True)
    raw_feats = model.backbone.features(x_in)
    acts = F.relu(raw_feats, inplace=False)
    acts.retain_grad()
    pooled = F.adaptive_avg_pool2d(acts, (1, 1)).flatten(1)
    logits = model.backbone.classifier(pooled)
    score = logits[0, target_class]
    model.zero_grad(set_to_none=True)
    score.backward()
    grads = acts.grad[0]
    fmap = acts.detach()[0]

    weights = grads.mean(dim=(1, 2))
    cam = torch.relu((weights[:, None, None] * fmap).sum(dim=0)).cpu().numpy()
    _, hh, ww = x_tensor.shape
    cam = cv2.resize(cam, (ww, hh))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam


@torch.no_grad()
def compute_occlusion_sensitivity(
    model: DenseNet121Classifier,
    x_tensor: torch.Tensor,
    target_class: int,
    device: torch.device,
    patch_size: int = 32,
    stride: int = 16,
) -> np.ndarray:
    model.eval()
    _, h, w = x_tensor.shape
    base_prob = float(torch.sigmoid(model(x_tensor.unsqueeze(0).to(device)))[0, target_class].item())
    sens = np.zeros((h, w), dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.float32)

    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            occ = x_tensor.clone()
            occ[:, y:y + patch_size, x:x + patch_size] = 0.0
            p = float(torch.sigmoid(model(occ.unsqueeze(0).to(device)))[0, target_class].item())
            drop = max(0.0, base_prob - p)
            sens[y:y + patch_size, x:x + patch_size] += drop
            counts[y:y + patch_size, x:x + patch_size] += 1.0

    sens /= np.maximum(counts, 1.0)
    return (sens - sens.min()) / (sens.max() - sens.min() + 1e-8)


def stage_explain(
    cfg: Dict[str, Any],
    paths: Dict[str, Path],
    dry_run: bool = False,
    limit_images: Optional[int] = None,
) -> None:
    print("=" * 72)
    print("STAGE 7: EXPLAINABILITY AUDIT (GRAD-CAM, OCCLUSION, OPTIONAL CAPTUM)")
    print("=" * 72)
    print("[NOTE] Attribution maps are auditing tools for shortcut detection, not clinical reasoning.")

    eval_dir = paths["outputs_dir"] / "evaluation"
    exp_dir = paths["outputs_dir"] / "explainability"
    exp_dir.mkdir(parents=True, exist_ok=True)
    test_csv = paths["processed_dir"] / "test.csv"
    masks_dir = paths["masks_dir"]

    available_models = [
        m for m in ("baseline", "anatomical")
        if (paths["checkpoints_dir"] / m / "best.pt").exists() and (eval_dir / f"test_predictions_{m}.csv").exists()
    ]
    if not available_models:
        raise FileNotFoundError("Missing checkpoints or test predictions. Run `train` and `evaluate` first.")

    if dry_run:
        print(f"[DRY-RUN] Ready to explain models: {available_models}")
        return

    captum_available = importlib.util.find_spec("captum") is not None
    if captum_available:
        from captum.attr import IntegratedGradients
        print("Captum detected: Integrated Gradients enabled.")
    else:
        print("Captum not installed: skipping Integrated Gradients (Grad-CAM + Occlusion active).")

    device = resolve_device(cfg)
    img_size = int(cfg.get("data", {}).get("image_size", 224))
    seed = int(cfg.get("training", {}).get("seed", 42))
    df_test = pd.read_csv(test_csv)
    if limit_images is not None:
        df_test, _ = apply_patient_limit(df_test, max(8, limit_images // 3), seed=seed)

    # Use first available model's predictions to select shared TP/FP/FN indices
    ref_preds = pd.read_csv(eval_dir / f"test_predictions_{available_models[0]}.csv")
    df_test = df_test[df_test["Image Index"].isin(ref_preds["Image Index"])].reset_index(drop=True)
    ref_preds = ref_preds.set_index("Image Index").loc[df_test["Image Index"]].reset_index()

    max_diseases = int(cfg.get("explainability", {}).get("max_diseases", 3))
    patch_sz = int(cfg.get("explainability", {}).get("occlusion_patch_size", 32))
    stride = int(cfg.get("explainability", {}).get("occlusion_stride", 16))

    # Pick diseases with at least 1 positive sample in df_test
    target_diseases = [d for d in STANDARD_DISEASES if df_test[d].sum() > 0][:max_diseases]
    if not target_diseases:
        target_diseases = STANDARD_DISEASES[:1]

    mask_idx_df = pd.read_csv(masks_dir / "mask_index.csv") if "anatomical" in available_models else None
    mm_path = (masks_dir / "masks_224.dat") if "anatomical" in available_models else None

    for m_name in available_models:
        ckpt = torch.load(paths["checkpoints_dir"] / m_name / "best.pt", map_location=device, weights_only=False)
        dropout = float(cfg.get("training", {}).get(f"dropout_{m_name}", 0.3))
        model = DenseNet121Classifier(num_classes=len(STANDARD_DISEASES), dropout=dropout, pretrained=False).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        ds = ChestXrayDualModeDataset(df_test, mode=m_name, img_size=img_size, is_train=False, memmap_path=mm_path, mask_index_df=mask_idx_df)

        for disease in target_diseases:
            d_idx = STANDARD_DISEASES.index(disease)
            y_t = ref_preds[f"true_{disease}"].values
            y_p = ref_preds[f"pred_{disease}"].values

            outcomes = {
                "TP": np.where((y_t == 1) & (y_p == 1))[0],
                "FP": np.where((y_t == 0) & (y_p == 1))[0],
                "FN": np.where((y_t == 1) & (y_p == 0))[0],
            }
            save_sub = exp_dir / m_name / disease
            save_sub.mkdir(parents=True, exist_ok=True)

            for tag, indices in outcomes.items():
                if len(indices) == 0:
                    continue
                idx = int(indices[0])
                x_t, _ = ds[idx]
                img_id = str(df_test.loc[idx, "Image Index"])

                cam = compute_gradcam(model, x_t, d_idx, device)
                occ = compute_occlusion_sensitivity(model, x_t, d_idx, device, patch_size=patch_sz, stride=stride)

                with Image.open(df_test.loc[idx, "image_path"]) as im:
                    orig_gray = np.array(im.convert("L").resize((img_size, img_size)), dtype=np.float32) / 255.0

                ncols = 5 if (m_name == "anatomical" or captum_available) else 3
                fig, ax = plt.subplots(1, ncols, figsize=(3.5 * ncols, 3.5))
                ax[0].imshow(orig_gray, cmap="gray"); ax[0].set_title(f"{tag}: {Path(img_id).stem}")
                ax[1].imshow(orig_gray, cmap="gray"); ax[1].imshow(cam, cmap="jet", alpha=0.45); ax[1].set_title("Grad-CAM")
                ax[2].imshow(orig_gray, cmap="gray"); ax[2].imshow(occ, cmap="hot", alpha=0.45); ax[2].set_title("Occlusion")

                col_i = 3
                if m_name == "anatomical" and col_i < ncols:
                    ax[col_i].imshow(x_t[1].numpy(), cmap="gray"); ax[col_i].set_title("Lung Mask")
                    col_i += 1
                    if col_i < ncols:
                        ax[col_i].imshow(x_t[2].numpy(), cmap="gray"); ax[col_i].set_title("Heart Mask")
                        col_i += 1
                if captum_available and col_i < ncols:
                    ig = IntegratedGradients(model)
                    attr = ig.attribute(x_t.unsqueeze(0).to(device), target=d_idx, n_steps=16)
                    ig_map = attr.abs().sum(dim=1).squeeze(0).detach().cpu().numpy()
                    ig_map = (ig_map - ig_map.min()) / (ig_map.max() - ig_map.min() + 1e-8)
                    ax[col_i].imshow(orig_gray, cmap="gray"); ax[col_i].imshow(ig_map, cmap="viridis", alpha=0.5); ax[col_i].set_title("Captum IG")

                for a in ax:
                    a.axis("off")
                plt.tight_layout()
                plt.savefig(save_sub / f"{tag}_{Path(img_id).stem}.png", dpi=140)
                plt.close(fig)

    print(f"Explainability artifacts saved under: {exp_dir}")


# ============================================================================
# SECTION 9: CLI ENTRY POINT
# ============================================================================

def stage_all(
    cfg: Dict[str, Any],
    paths: Dict[str, Path],
    dry_run: bool = False,
    limit_images: Optional[int] = None,
    download: bool = False,
) -> None:
    proc_dir = paths["processed_dir"]
    masks_dir = paths["masks_dir"]
    ckpts_dir = paths["checkpoints_dir"]
    eval_dir = paths["outputs_dir"] / "evaluation"
    exp_dir = paths["outputs_dir"] / "explainability"

    if not (proc_dir / "image_index.json").exists():
        stage_validate(cfg, paths, dry_run=dry_run, download=download)
    else:
        print("[SKIP] validate: image_index.json already exists.")

    if not (proc_dir / "test.csv").exists():
        stage_prepare(cfg, paths, dry_run=dry_run)
    else:
        print("[SKIP] prepare: splits already exist.")

    if not (proc_dir / "train_reduced.csv").exists():
        stage_sample(cfg, paths, dry_run=dry_run)
    else:
        print("[SKIP] sample: train_reduced.csv already exists.")

    if not (masks_dir / "mask_index.csv").exists() or not (masks_dir / "masks_224.dat").exists():
        stage_segment(cfg, paths, dry_run=dry_run, limit_images=limit_images)
    else:
        print("[SKIP] segment: mask cache already exists.")

    for m_name in ("baseline", "anatomical"):
        if not (ckpts_dir / m_name / "best.pt").exists():
            stage_train(cfg, paths, model_name=m_name, dry_run=dry_run, limit_images=limit_images)
        else:
            print(f"[SKIP] train ({m_name}): best.pt already exists.")

    if not (eval_dir / "model_comparison.csv").exists():
        stage_evaluate(cfg, paths, dry_run=dry_run, limit_images=limit_images)
    else:
        print("[SKIP] evaluate: model_comparison.csv already exists.")

    if not any(exp_dir.glob("*/*/*.png")):
        stage_explain(cfg, paths, dry_run=dry_run, limit_images=limit_images)
    else:
        print("[SKIP] explain: explainability maps already exist.")


def main() -> None:
    parser = argparse.ArgumentParser(description="ChestX-ray14 Generalization Pipeline")
    parser.add_argument(
        "stage",
        choices=["validate", "prepare", "sample", "segment", "train", "evaluate", "explain", "all"],
        help="Pipeline stage to execute",
    )
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--model", type=str, choices=["baseline", "anatomical"], default="baseline", help="Model for train stage")
    parser.add_argument("--dry-run", action="store_true", help="Verify config and paths only")
    parser.add_argument("--limit-images", type=int, default=None, help="Patient-level pilot image limit")
    parser.add_argument("--resume", action="store_true", help="Resume training from last.pt")
    parser.add_argument("--download", action="store_true", help="Download selected batches during validate if missing")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = base_dir / cfg_path
    cfg = load_config(cfg_path)
    paths = resolve_paths(cfg, base_dir)

    if args.stage == "validate":
        stage_validate(cfg, paths, dry_run=args.dry_run, download=args.download)
    elif args.stage == "prepare":
        stage_prepare(cfg, paths, dry_run=args.dry_run)
    elif args.stage == "sample":
        stage_sample(cfg, paths, dry_run=args.dry_run)
    elif args.stage == "segment":
        stage_segment(cfg, paths, dry_run=args.dry_run, limit_images=args.limit_images)
    elif args.stage == "train":
        stage_train(cfg, paths, model_name=args.model, dry_run=args.dry_run, limit_images=args.limit_images, resume=args.resume)
    elif args.stage == "evaluate":
        stage_evaluate(cfg, paths, dry_run=args.dry_run, limit_images=args.limit_images)
    elif args.stage == "explain":
        stage_explain(cfg, paths, dry_run=args.dry_run, limit_images=args.limit_images)
    elif args.stage == "all":
        stage_all(cfg, paths, dry_run=args.dry_run, limit_images=args.limit_images, download=args.download)


if __name__ == "__main__":
    main()
