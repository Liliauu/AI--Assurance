"""Point N's sanity test: selecting any mask_mode must not change the image
tensor a dataset produces, nor the CNN-only branch's logits, versus "none" --
checked across several samples, and across every mask mode (none, raw,
hard_qc, soft, raw_residual, soft_residual). The only upstream config
difference between them is ignore_mask_qc (raw/soft/raw_residual/
soft_residual imply True, none/hard_qc leave it False) -- this confirms that
has zero effect on anything but which mask gets attached.

Needs real (here: synthetic) image/mask files on disk and a CNNViGHybrid
model, so it's a separate script from test_raw_residual_mask_mode.py's pure-
tensor graph_builder checks.

    python scripts/test_raw_residual_pipeline.py
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_loader import SkinLesionDataset  # noqa: E402
from models.cnn_vig_hybrid import CNNViGHybrid, CNNViGHybridConfig  # noqa: E402
from train_cnn_vig_hybrid import data_config  # noqa: E402

PASS, FAIL = [], []
ALL_MODES = ("none", "raw", "hard_qc", "soft", "raw_residual", "soft_residual")
IMPLIES_IGNORE_QC = {"raw", "soft", "raw_residual", "soft_residual"}


def check(name: str, condition: bool, detail: str = "") -> None:
    (PASS if condition else FAIL).append(name)
    print(f"  [{'PASS' if condition else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


root = Path(tempfile.mkdtemp(prefix="raw_residual_pipeline_"))
try:
    img_dir, mask_dir = root / "images", root / "masks"
    img_dir.mkdir(); mask_dir.mkdir()
    rng = np.random.RandomState(0)
    n_samples = 3
    rows = []
    for i in range(n_samples):
        image_id = f"img{i:03d}"
        Image.fromarray(rng.randint(0, 255, (320, 320, 3), dtype=np.uint8)).save(
            img_dir / f"{image_id}.jpg", quality=95)
        mask = np.zeros((320, 320), dtype=np.uint8)
        mask[80 + i * 10:220 + i * 10, 80:220] = 255
        Image.fromarray(mask).save(mask_dir / f"{image_id}_mask.png")
        rows.append({"image": image_id, "label": ["MEL", "NV", "BCC"][i], "sex": "female",
                    "age_approx": 40 + i, "mask_path": str(mask_dir / f"{image_id}_mask.png"),
                    "mask_quality": [0.9, 0.4, None][i]})
    df = pd.DataFrame(rows)
    csv_path = root / "train.csv"; df.to_csv(csv_path, index=False)

    class Args:
        image_dir = str(img_dir); label_col = "label"; image_id_col = "image"
        age_col = "age_approx"; sex_col = "sex"; mask_col = "mask_path"; mask_dir = None
        mask_quality_col = "mask_quality"; img_size = 320

    print("=" * 70)
    print(f"N: same image_id, every mask_mode -> identical image tensor + CNN logits ({n_samples} samples)")
    print("=" * 70)

    datasets = {}
    for mode in ALL_MODES:
        Args.ignore_mask_qc = mode in IMPLIES_IGNORE_QC
        datasets[mode] = SkinLesionDataset(data_config(str(csv_path), Args, augment=False))

    for i in range(n_samples):
        images_by_mode = {mode: datasets[mode][i]["image"] for mode in ALL_MODES}
        ref = images_by_mode["none"]
        all_equal = all(torch.equal(ref, t) for t in images_by_mode.values())
        check(f"sample {i}: image tensor identical across all {len(ALL_MODES)} mask modes", all_equal)

    torch.manual_seed(0)
    models_by_mode = {}
    for mode in ALL_MODES:
        torch.manual_seed(0)
        cfg = CNNViGHybridConfig(num_classes=3, mask_mode=mode)
        m = CNNViGHybrid(cfg, pretrained=False)
        m.eval()  # cnn_head has Dropout, stochastic in the default .training=True state
        models_by_mode[mode] = m

    same_cnn = all(
        all(torch.equal(a, b) for a, b in zip(models_by_mode["none"].stem.parameters(), m.stem.parameters()))
        for m in models_by_mode.values())
    check("CNN backbone weights identical across all mask_mode model constructions (seed control)", same_cnn)

    for i in range(n_samples):
        x = datasets["none"][i]["image"].unsqueeze(0)
        logits_by_mode = {}
        with torch.no_grad():
            for mode, m in models_by_mode.items():
                fmap = m.features(x)
                logits_by_mode[mode] = m.cnn_head(torch.flatten(m.pool(fmap), 1))
        ref = logits_by_mode["none"]
        all_equal = all(torch.equal(ref, t) for t in logits_by_mode.values())
        check(f"sample {i}: CNN-only logits identical across all {len(ALL_MODES)} mask modes", all_equal)

    print()
    print("=" * 70)
    print(f"SUMMARY: {len(PASS)} passed, {len(FAIL)} failed")
    print("=" * 70)
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)
finally:
    shutil.rmtree(root, ignore_errors=True)
