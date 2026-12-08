import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image

from pipeline import (
    ChestXrayDualModeDataset,
    DenseNet121Classifier,
    STANDARD_DISEASES,
    build_patient_disjoint_splits,
    compute_metrics,
    encode_finding_labels,
    sample_train_patients,
)


def test_label_encoding_and_no_finding():
    nf = encode_finding_labels("No Finding")
    assert nf.shape == (14,)
    assert np.all(nf == 0.0)

    multi = encode_finding_labels("Atelectasis|Effusion|Hernia")
    assert multi[STANDARD_DISEASES.index("Atelectasis")] == 1.0
    assert multi[STANDARD_DISEASES.index("Effusion")] == 1.0
    assert multi[STANDARD_DISEASES.index("Hernia")] == 1.0
    assert multi.sum() == 3.0


def test_patient_level_split_integrity():
    rows = []
    img_idx = {}
    for pid in range(1, 21):
        for k in range(2):
            name = f"img_{pid}_{k}.png"
            img_idx[name] = f"/fake/{name}"
            rows.append({
                "Image Index": name,
                "Patient ID": pid,
                "Finding Labels": "Effusion" if pid % 3 == 0 else "No Finding",
            })
    meta_df = pd.DataFrame(rows)
    official_test = {"img_1_0.png", "img_1_1.png", "img_2_0.png"}

    out = build_patient_disjoint_splits(meta_df, official_test, img_idx, val_ratio=0.2, seed=42)
    p_train = set(out[out["split"] == "train"]["Patient ID"])
    p_val = set(out[out["split"] == "val"]["Patient ID"])
    p_test = set(out[out["split"] == "test"]["Patient ID"])

    assert len(p_train & p_val) == 0
    assert len(p_train & p_test) == 0
    assert len(p_val & p_test) == 0
    assert 2 in p_test and 2 not in p_train and 2 not in p_val


def test_patient_level_sampling_and_zero_positive_pos_weight():
    rows = []
    for pid in range(1, 11):
        # Patients 1..4 have positive Atelectasis; 5..10 are negative-only
        label = "Atelectasis" if pid <= 4 else "No Finding"
        for k in range(2):
            vec = encode_finding_labels(label)
            row = {"Image Index": f"p{pid}_{k}.png", "Patient ID": pid, "Finding Labels": label, "image_path": "x", "split": "train"}
            for i, d in enumerate(STANDARD_DISEASES):
                row[d] = vec[i]
            rows.append(row)
    train_df = pd.DataFrame(rows)

    reduced, stats, pos_weights = sample_train_patients(train_df, neg_keep_ratio=0.5, seed=42, max_pos_weight=10.0)
    assert stats["pos_patients_kept"] == 4
    assert stats["neg_only_patients_kept"] == 3
    assert len(reduced) == (4 + 3) * 2
    assert pos_weights["Hernia"] == 1.0  # Safe handling for zero-positive class


def test_image_loading_and_mask_alignment(tmp_path: Path):
    img_path = tmp_path / "sample_001.png"
    Image.fromarray(np.full((64, 64), 128, dtype=np.uint8)).save(img_path)

    memmap_path = tmp_path / "masks_224.dat"
    mm = np.memmap(memmap_path, dtype=np.uint8, mode="w+", shape=(2, 2, 224, 224))
    mm[0] = 0
    mm[1, 0] = 1  # Lung mask at row_idx=1
    mm[1, 1] = 0  # Heart mask at row_idx=1
    mm.flush()

    mask_index_df = pd.DataFrame([
        {"Image Index": "other.png", "row_idx": 0, "done": 1},
        {"Image Index": "sample_001.png", "row_idx": 1, "done": 1},
    ])
    row = {"Image Index": "sample_001.png", "image_path": str(img_path)}
    for d in STANDARD_DISEASES:
        row[d] = 0.0
    df = pd.DataFrame([row])

    ds_base = ChestXrayDualModeDataset(df, mode="baseline", img_size=224, is_train=False)
    xb, yb = ds_base[0]
    assert xb.shape == (3, 224, 224)
    assert yb.shape == (14,)

    ds_anat = ChestXrayDualModeDataset(df, mode="anatomical", img_size=224, is_train=False, memmap_path=memmap_path, mask_index_df=mask_index_df)
    xa, ya = ds_anat[0]
    assert xa.shape == (3, 224, 224)
    # Masks must NEVER be intensity-normalized (remain strictly 1.0 and 0.0)
    assert torch.all(xa[1] == 1.0)
    assert torch.all(xa[2] == 0.0)


def test_models_forward_and_multilabel_loss():
    x = torch.randn(2, 3, 224, 224)
    y = torch.randint(0, 2, (2, 14)).float()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.ones(14))

    for dropout in (0.3, 0.35):
        m = DenseNet121Classifier(num_classes=14, dropout=dropout, pretrained=False)
        logits = m(x)
        assert logits.shape == (2, 14)
        loss = loss_fn(logits, y)
        assert torch.isfinite(loss)


def test_metrics_including_nan_edge_case():
    y_true = np.zeros((10, 14), dtype=np.float32)
    y_true[:5, 0] = 1.0  # Only class 0 has both 0 and 1
    y_prob = np.random.default_rng(42).uniform(0.0, 1.0, size=(10, 14)).astype(np.float32)

    res = compute_metrics(y_true, y_prob)
    assert not np.isnan(res["per_class"][STANDARD_DISEASES[0]]["roc_auc"])
    assert np.isnan(res["per_class"][STANDARD_DISEASES[1]]["roc_auc"])
    assert len(res["undefined_notes"]) == 13
