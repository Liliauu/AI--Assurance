from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from preprocess import merge_and_build_train_metadata


def _allocate_counts(total: int, train_ratio: float, val_ratio: float, test_ratio: float) -> Tuple[int, int, int]:
    if total <= 1:
        return 1, 0, 0
    if total == 2:
        return 1, 1, 0

    raw = np.array([total * train_ratio, total * val_ratio, total * test_ratio], dtype=float)
    counts = np.floor(raw).astype(int)
    remainder = total - int(counts.sum())

    if remainder > 0:
        fractional_parts = raw - counts
        order = np.argsort(-fractional_parts)
        for idx in order[:remainder]:
            counts[int(idx)] += 1

    # Make sure every split gets at least one sample when possible.
    if total >= 3 and counts[1] == 0 and counts[2] == 0:
        counts[1] = 1
        counts[0] -= 1
    elif total >= 3 and counts[2] == 0 and counts[1] > 0:
        counts[2] = 1
        counts[1] -= 1

    if counts[0] < 0:
        counts[0] = 0
    if counts[1] < 0:
        counts[1] = 0
    if counts[2] < 0:
        counts[2] = 0

    # Final safety adjustment to keep the counts summing to total.
    while int(counts.sum()) < total:
        counts[np.argmax(counts)] += 1
    while int(counts.sum()) > total:
        if counts[0] > 0:
            counts[0] -= 1
        elif counts[1] > 0:
            counts[1] -= 1
        else:
            counts[2] -= 1

    return int(counts[0]), int(counts[1]), int(counts[2])


def _grouped_stratified_split(
    frame: pd.DataFrame,
    stratify_col: str,
    group_col: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split so every row sharing the same group_col value (e.g. lesion_id) lands in
    the same split -- otherwise the same lesion's photos can straddle train/val/test
    and inflate reported performance. Rows with a missing group id are treated as
    their own singleton group rather than silently dropped or merged together."""
    group_keys = frame[group_col].astype(object).copy()
    missing = group_keys.isna()
    if missing.any():
        group_keys.loc[missing] = [f"__ungrouped_{idx}" for idx in frame.index[missing]]

    label_per_group = frame.groupby(group_keys)[stratify_col].agg(lambda s: s.mode(dropna=False).iloc[0])
    labels_per_group_count = frame.groupby(group_keys)[stratify_col].nunique(dropna=False)
    num_inconsistent = int((labels_per_group_count > 1).sum())
    if num_inconsistent > 0:
        print(
            f"[prepare_dataset] warning: {num_inconsistent} '{group_col}' group(s) have "
            f"inconsistent '{stratify_col}' values; using each group's majority label for stratification."
        )

    group_table = label_per_group.rename(stratify_col).reset_index()  # columns: [group_col, stratify_col]
    train_groups, val_groups, test_groups = stratified_split(
        group_table, stratify_col, train_ratio, val_ratio, test_ratio, seed
    )
    train_ids = set(train_groups[group_col])
    val_ids = set(val_groups[group_col])
    test_ids = set(test_groups[group_col])

    train_df = frame.loc[group_keys.isin(train_ids)].copy().reset_index(drop=True)
    val_df = frame.loc[group_keys.isin(val_ids)].copy().reset_index(drop=True)
    test_df = frame.loc[group_keys.isin(test_ids)].copy().reset_index(drop=True)
    return train_df, val_df, test_df


def stratified_split(
    frame: pd.DataFrame,
    stratify_col: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    group_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train/val/test ratios must sum to 1.0")

    if group_col and group_col in frame.columns:
        return _grouped_stratified_split(frame, stratify_col, group_col, train_ratio, val_ratio, test_ratio, seed)

    if stratify_col not in frame.columns or frame[stratify_col].isna().all():
        shuffled = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        n_total = len(shuffled)
        n_train = int(round(n_total * train_ratio))
        n_val = int(round(n_total * val_ratio))
        n_test = n_total - n_train - n_val
        train_df = shuffled.iloc[:n_train].copy()
        val_df = shuffled.iloc[n_train : n_train + n_val].copy()
        test_df = shuffled.iloc[n_train + n_val :].copy()
        return train_df, val_df, test_df

    rng = np.random.RandomState(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []

    for _, group in frame.groupby(stratify_col, dropna=False):
        indices = group.index.to_numpy()
        rng.shuffle(indices)
        n_total = len(indices)
        n_train, n_val, n_test = _allocate_counts(n_total, train_ratio, val_ratio, test_ratio)
        train_indices.extend(indices[:n_train].tolist())
        val_indices.extend(indices[n_train : n_train + n_val].tolist())
        test_indices.extend(indices[n_train + n_val : n_train + n_val + n_test].tolist())

    train_df = frame.loc[train_indices].copy().reset_index(drop=True)
    val_df = frame.loc[val_indices].copy().reset_index(drop=True)
    test_df = frame.loc[test_indices].copy().reset_index(drop=True)
    return train_df, val_df, test_df


def prepare_dataset(
    metadata_csv: str,
    image_dir: str,
    output_dir: str,
    ground_truth_csv: str | None = None,
    label_col: str = "diagnosis",
    image_id_col: str = "image_id",
    clinical_cols: Sequence[str] = ("age", "sex", "anatom_site_general"),
    ita_col: str | None = "ita",
    stratify_col: str = "label",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    group_col: Optional[str] = "lesion_id",
    mask_col: Optional[str] = None,
    mask_dir: Optional[str] = None,
    mask_available_col: Optional[str] = "mask_available",
    mask_manifest_csv: Optional[str] = None,
) -> tuple[Path, Path, Path]:
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    # merge_and_build_train_metadata only carries over columns listed in clinical_cols
    # (plus mask_path, if mask_col is set), so group_col/mask_available_col must be
    # added explicitly or they get silently dropped before stratified_split/training
    # ever see them.
    merge_clinical_cols = tuple(clinical_cols)
    if group_col and group_col not in merge_clinical_cols:
        merge_clinical_cols = merge_clinical_cols + (group_col,)
    if mask_available_col and mask_available_col not in merge_clinical_cols:
        merge_clinical_cols = merge_clinical_cols + (mask_available_col,)

    prepared_csv = output_dir_path / "prepared_metadata.csv"
    merge_and_build_train_metadata(
        metadata_csv=metadata_csv,
        image_dir=image_dir,
        ground_truth_csv=ground_truth_csv,
        output_csv=str(prepared_csv),
        label_col=label_col,
        image_id_col=image_id_col,
        clinical_cols=merge_clinical_cols,
        ita_col=ita_col,
        mask_col=mask_col,
        mask_dir=mask_dir,
    )

    frame = pd.read_csv(prepared_csv)

    # Standardize a few common column names so downstream code is stable.
    if "label" not in frame.columns and label_col in frame.columns:
        frame = frame.rename(columns={label_col: "label"})
    if "anatom_site_general" not in frame.columns and "site" in frame.columns:
        frame["anatom_site_general"] = frame["site"]
    if "site" not in frame.columns and "anatom_site_general" in frame.columns:
        frame["site"] = frame["anatom_site_general"]
    if "skin_tone" not in frame.columns and (ita_col and ita_col in frame.columns):
        frame["skin_tone"] = "unknown"

    # Masks generated by build_lesion_masks.py live in a separate manifest (image_id,
    # mask_path, mask_available, ...) rather than in the raw metadata, so join it in by
    # image id. mask_path/mask_available then ride through stratified_split and the
    # CSV writes below like any other column -- no further wiring needed.
    if mask_manifest_csv:
        manifest = pd.read_csv(mask_manifest_csv)
        manifest = manifest.rename(columns={"image_id": image_id_col})
        overlapping = [col for col in manifest.columns if col != image_id_col and col in frame.columns]
        if overlapping:
            frame = frame.drop(columns=overlapping)
        frame[image_id_col] = frame[image_id_col].astype(str)
        manifest[image_id_col] = manifest[image_id_col].astype(str)
        frame = frame.merge(manifest, on=image_id_col, how="left")

        if "qc_skin_tone" in frame.columns:
            # The raw metadata has no ita/skin_tone signal at all (ISIC2019 doesn't
            # publish one), so up to this point "skin_tone" is just an "unknown"
            # placeholder written by merge_and_build_train_metadata. qc_skin_tone is
            # a real per-image ITA measurement (build_lesion_masks.py, computed over
            # peri-lesional skin -- see preprocess.py::peri_lesional_skin_region), so
            # it should win. data_loader.py's sensitive-attribute lookup checks for a
            # "skin_tone" column *before* --sensitive-col, so leaving the placeholder
            # in place would silently shadow qc_skin_tone even if --sensitive-col were
            # passed -- overwrite it here instead of relying on that flag.
            frame["skin_tone"] = frame["qc_skin_tone"].fillna("unknown")

    frame = frame.dropna(subset=["label"]).copy()
    frame["label"] = frame["label"].astype(str)

    if "image_path" not in frame.columns:
        frame["image_path"] = frame[image_id_col].astype(str)

    if frame["image_path"].isna().all():
        image_dir_path = Path(image_dir)
        frame["image_path"] = [
            str((image_dir_path / str(image_id)).resolve()) if pd.notna(image_id) else ""
            for image_id in frame[image_id_col]
        ]

    effective_group_col = group_col
    if group_col and group_col not in frame.columns:
        print(f"[prepare_dataset] warning: group_col '{group_col}' not found in metadata; falling back to ungrouped stratified split.")
        effective_group_col = None

    train_df, val_df, test_df = stratified_split(
        frame,
        stratify_col=stratify_col,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        group_col=effective_group_col,
    )

    if effective_group_col:
        # Drop NaN before comparing: rows with a missing group id are legitimately
        # split independently as singleton groups (see _grouped_stratified_split),
        # so the *same* lesion never leaks -- but raw NaN values in Python sets
        # compare equal to themselves via an identity shortcut, so leaving them in
        # would report a spurious "overlap" of 1 whenever more than one split
        # happens to contain any row with a missing id (not an actual shared id).
        train_ids = set(train_df[effective_group_col].dropna())
        val_ids = set(val_df[effective_group_col].dropna())
        test_ids = set(test_df[effective_group_col].dropna())
        overlaps = {
            "train/val": len(train_ids & val_ids),
            "train/test": len(train_ids & test_ids),
            "val/test": len(val_ids & test_ids),
        }
        print(f"[prepare_dataset] '{effective_group_col}' overlap across splits (should be all zero): {overlaps}")

    train_csv = output_dir_path / "train.csv"
    val_csv = output_dir_path / "val.csv"
    test_csv = output_dir_path / "test.csv"

    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    print(f"Prepared metadata: {prepared_csv}")
    print(f"Train split: {train_csv} ({len(train_df)} rows)")
    print(f"Val split:   {val_csv} ({len(val_df)} rows)")
    print(f"Test split:  {test_csv} ({len(test_df)} rows)")
    return train_csv, val_csv, test_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Create train/val/test CSV splits from the prepared metadata")
    parser.add_argument("--metadata-csv", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--ground-truth-csv", default=None)
    parser.add_argument("--label-col", default="diagnosis")
    parser.add_argument("--image-id-col", default="image_id")
    parser.add_argument("--clinical-cols", nargs="+", default=["age", "sex", "anatom_site_general"])
    parser.add_argument("--ita-col", default="ita")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stratify-col", default="label")
    parser.add_argument(
        "--group-col",
        default="lesion_id",
        help="Column identifying samples that must stay together in one split (e.g. multiple photos "
        "of the same lesion). Falls back to an ungrouped split with a warning if the column is absent. "
        "Pass an empty string to disable grouping explicitly.",
    )
    parser.add_argument("--mask-col", default=None, help="Optional raw-metadata column containing lesion mask paths.")
    parser.add_argument("--mask-dir", default=None, help="Optional directory for existing lesion masks.")
    parser.add_argument(
        "--mask-available-col",
        default="mask_available",
        help="Optional raw-metadata QC column to carry through unchanged (e.g. mask_available). "
        "Pass an empty string to disable.",
    )
    parser.add_argument(
        "--mask-manifest-csv",
        default=None,
        help="Optional manifest from build_lesion_masks.py (image_id, mask_path, mask_available, ...), "
        "joined in by image id. Use this instead of --mask-col/--mask-dir when masks were generated "
        "separately rather than already referenced in the raw metadata.",
    )
    args = parser.parse_args()

    prepare_dataset(
        metadata_csv=args.metadata_csv,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        ground_truth_csv=args.ground_truth_csv,
        label_col=args.label_col,
        image_id_col=args.image_id_col,
        clinical_cols=tuple(args.clinical_cols),
        ita_col=args.ita_col,
        stratify_col=args.stratify_col,
        group_col=args.group_col or None,
        mask_col=args.mask_col,
        mask_dir=args.mask_dir,
        mask_available_col=args.mask_available_col or None,
        mask_manifest_csv=args.mask_manifest_csv,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
