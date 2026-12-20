"""
Regenerate lesion masks (DullRazor hair removal -> highlight removal -> Otsu ->
Chan-Vese refine, all from preprocess.py) for every image in a metadata CSV, and
score each mask with an objective, skin-tone-agnostic QC standard so
`mask_available` no longer depends on an undocumented/manual process.

CPU-only: does not import torch/torch_geometric, so it can run on a lightweight
CPU queue instead of tying up a GPU allocation. Processes images in parallel
across --num-workers processes (Chan-Vese refinement is the per-image bottleneck,
and every image is independent, so this scales close to linearly with cores).

Usage:
    python build_lesion_masks.py \\
        --metadata-csv path/to/raw_metadata.csv \\
        --image-dir path/to/images \\
        --output-mask-dir path/to/output/masks \\
        --output-manifest-csv path/to/output/mask_manifest.csv \\
        --num-workers 4

Safe to re-run: images already present in --output-manifest-csv are skipped, so a
job that hits its walltime can just be resubmitted. To force a true from-scratch
run, delete the manifest CSV (and, if you want the mask files cleaned up too, the
mask directory) before restarting.
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path
from typing import Set

import numpy as np
import pandas as pd
from PIL import Image

from preprocess import (
    preprocess_image_with_field,
    MIN_SKIN_TONE_PIXELS,
    MaskQCConfig,
    PreprocessConfig,
    _resolve_single_image_path,
    bucket_ita,
    compute_ita,
    peri_lesional_skin_region,
    preprocess_image,
    qc_mask_available,
    score_lesion_mask,
    score_mask_quality,
)

MANIFEST_FIELDS = [
    "image_id",
    "mask_path",
    "mask_available",
    "mask_quality",
    "area_ratio",
    "border_touch_ratio",
    "largest_component_ratio",
    "num_components",
    "qc_skin_tone",
]


@dataclass
class ImageTask:
    image_id: str
    image_dir: str
    mask_dir: str
    qc_config: MaskQCConfig
    chan_vese_iterations: int


def _process_one_image(task: ImageTask) -> dict:
    """Runs in a worker process: must not touch anything outside its arguments."""
    try:
        image_path = _resolve_single_image_path(task.image_id, Path(task.image_dir))
        image = Image.open(image_path).convert("RGB")
        cfg = PreprocessConfig(chan_vese_iterations=task.chan_vese_iterations)
        _, mask, _, field = preprocess_image_with_field(image, cfg)
        scores = score_lesion_mask(mask, field)
        available = qc_mask_available(scores, task.qc_config)

        out_mask_path = Path(task.mask_dir) / f"{task.image_id}.png"
        Image.fromarray((mask.astype(np.uint8) * 255)).save(out_mask_path)
        # ITA is meant to measure the patient's skin tone, not the lesion's own
        # color -- and not whatever border/vignette pixels are left over when
        # the mask is bad, which is why this uses a bounded peri-lesional ring
        # rather than the mask's raw complement (see peri_lesional_skin_region).
        skin_region = peri_lesional_skin_region(mask, field=field)
        if skin_region.sum() < MIN_SKIN_TONE_PIXELS:
            qc_skin_tone = "unknown"
        else:
            ita = compute_ita(image, skin_region)
            qc_skin_tone = "unknown" if ita is None else bucket_ita(ita)
        # Reuses skin_region's pixel count (no extra ring/dilation computation)
        # for the continuous, skin-tone-agnostic quality signal that rides
        # alongside the hard mask_available gate -- see score_mask_quality's
        # docstring. Same normalization as ring_pixel_ratio(mask), just without
        # recomputing peri_lesional_skin_region a second time.
        ring_ratio = float(min(skin_region.sum() / (2 * MIN_SKIN_TONE_PIXELS), 1.0))
        quality = score_mask_quality(scores, ring_ratio, task.qc_config)

        return {
            "image_id": task.image_id,
            "mask_path": str(out_mask_path.resolve()),
            "mask_available": available,
            "mask_quality": quality,
            "area_ratio": scores["area_ratio"],
            "border_touch_ratio": scores["border_touch_ratio"],
            "largest_component_ratio": scores["largest_component_ratio"],
            "num_components": scores["num_components"],
            "qc_skin_tone": qc_skin_tone,
            "error": None,
        }
    except Exception as exc:
        # A single corrupt/unreadable image must not kill a multi-hour batch job.
        return {"image_id": task.image_id, "error": str(exc)}


def _load_processed_ids(manifest_csv: Path) -> Set[str]:
    if not manifest_csv.exists():
        return set()
    existing = pd.read_csv(manifest_csv)
    return set(existing["image_id"].astype(str))


def _print_summary(manifest_csv: Path) -> None:
    frame = pd.read_csv(manifest_csv)
    if frame.empty:
        print("[build_lesion_masks] manifest is empty, nothing to summarize.")
        return

    print(f"[build_lesion_masks] total rows in manifest: {len(frame)}")
    print(f"[build_lesion_masks] overall QC pass rate: {frame['mask_available'].mean():.3f}")
    if "mask_quality" in frame.columns:
        print(f"[build_lesion_masks] overall mean mask_quality: {frame['mask_quality'].mean():.3f}")

    quantile_cols = ["area_ratio", "border_touch_ratio", "largest_component_ratio", "num_components"]
    if "mask_quality" in frame.columns:
        quantile_cols = ["mask_quality"] + quantile_cols
    print("[build_lesion_masks] metric quantiles:")
    print(frame[quantile_cols].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).to_string())

    if "qc_skin_tone" in frame.columns and frame["qc_skin_tone"].notna().any():
        by_tone = frame.groupby("qc_skin_tone")["mask_available"].agg(["mean", "count"])
        by_tone = by_tone.rename(columns={"mean": "pass_rate", "count": "n"})
        print(
            "[build_lesion_masks] QC pass rate by skin tone (ITA computed fresh from "
            "each image+mask here, independent of any skin_tone column elsewhere):"
        )
        print(by_tone.to_string())

        if "mask_quality" in frame.columns:
            # This is the first direct evidence for/against the mask-quality
            # skin-tone-disparity hypothesis, straight from the manifest -- no
            # training needed to see whether it's worth investigating further.
            quality_by_tone = frame.groupby("qc_skin_tone")["mask_quality"].agg(["mean", "median", "count"])
            quality_by_tone = quality_by_tone.rename(columns={"count": "n"})
            print("[build_lesion_masks] mask_quality by skin tone:")
            print(quality_by_tone.to_string())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regenerate lesion masks with an objective QC score.")
    parser.add_argument("--metadata-csv", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--output-mask-dir", required=True)
    parser.add_argument("--output-manifest-csv", required=True)
    parser.add_argument("--image-id-col", default="image_id")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process this many not-yet-processed images (for a quick threshold-tuning pass).",
    )
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Parallel worker processes. Match your job's core allocation (e.g. -pe smp N -> --num-workers N). "
        "Chan-Vese refinement is CPU-bound and per-image independent, so this scales close to linearly.",
    )
    parser.add_argument(
        "--chan-vese-iterations",
        type=int,
        default=PreprocessConfig().chan_vese_iterations,
        help="Lower this (e.g. 30-40) to trade mask precision for speed if the default (80) is too slow.",
    )
    parser.add_argument("--min-area-ratio", type=float, default=MaskQCConfig().min_area_ratio)
    parser.add_argument("--max-area-ratio", type=float, default=MaskQCConfig().max_area_ratio)
    parser.add_argument("--max-border-touch-ratio", type=float, default=MaskQCConfig().max_border_touch_ratio)
    parser.add_argument(
        "--min-largest-component-ratio", type=float, default=MaskQCConfig().min_largest_component_ratio
    )
    parser.add_argument(
        "--quality-weight-area", type=float, default=MaskQCConfig().quality_weight_area,
        help="Weight of area_ratio in the continuous mask_quality score (see score_mask_quality).",
    )
    parser.add_argument(
        "--quality-weight-border", type=float, default=MaskQCConfig().quality_weight_border,
        help="Weight of border_touch_ratio in the continuous mask_quality score.",
    )
    parser.add_argument(
        "--quality-weight-component", type=float, default=MaskQCConfig().quality_weight_component,
        help="Weight of largest_component_ratio in the continuous mask_quality score.",
    )
    parser.add_argument(
        "--quality-weight-ring", type=float, default=MaskQCConfig().quality_weight_ring,
        help="Weight of peri-lesional ring validity in the continuous mask_quality score.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    qc_config = MaskQCConfig(
        min_area_ratio=args.min_area_ratio,
        max_area_ratio=args.max_area_ratio,
        max_border_touch_ratio=args.max_border_touch_ratio,
        min_largest_component_ratio=args.min_largest_component_ratio,
        quality_weight_area=args.quality_weight_area,
        quality_weight_border=args.quality_weight_border,
        quality_weight_component=args.quality_weight_component,
        quality_weight_ring=args.quality_weight_ring,
    )

    image_dir = Path(args.image_dir)
    mask_dir = Path(args.output_mask_dir)
    mask_dir.mkdir(parents=True, exist_ok=True)
    manifest_csv = Path(args.output_manifest_csv)
    manifest_csv.parent.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(args.metadata_csv)
    if args.image_id_col not in metadata.columns:
        raise ValueError(f"Missing image id column: {args.image_id_col}")

    processed_ids = _load_processed_ids(manifest_csv)
    if processed_ids:
        print(f"[build_lesion_masks] resuming: {len(processed_ids)} images already in manifest, will be skipped.")

    remaining = metadata[~metadata[args.image_id_col].astype(str).isin(processed_ids)]
    if args.limit is not None:
        remaining = remaining.head(args.limit)

    if remaining.empty:
        print("[build_lesion_masks] nothing new to process.")
        _print_summary(manifest_csv)
        return

    tasks = [
        ImageTask(
            image_id=str(row[args.image_id_col]),
            image_dir=str(image_dir),
            mask_dir=str(mask_dir),
            qc_config=qc_config,
            chan_vese_iterations=args.chan_vese_iterations,
        )
        for _, row in remaining.iterrows()
    ]

    write_header = not manifest_csv.exists()
    processed_count = 0
    total = len(tasks)
    print(f"[build_lesion_masks] processing {total} images with {args.num_workers} worker(s)...", flush=True)

    with open(manifest_csv, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        if write_header:
            writer.writeheader()

        def handle_result(result: dict) -> None:
            nonlocal processed_count
            if result.get("error") is not None:
                print(f"[build_lesion_masks] WARNING: failed on image_id={result['image_id']!r}: {result['error']}", flush=True)
                return
            writer.writerow({field: result[field] for field in MANIFEST_FIELDS})
            handle.flush()
            processed_count += 1
            if processed_count % args.log_every == 0:
                print(f"[build_lesion_masks] processed {processed_count}/{total}", flush=True)

        if args.num_workers > 1:
            with mp.Pool(processes=args.num_workers) as pool:
                for result in pool.imap_unordered(_process_one_image, tasks, chunksize=4):
                    handle_result(result)
        else:
            for task in tasks:
                handle_result(_process_one_image(task))

    print(f"[build_lesion_masks] done: processed {processed_count} new images.", flush=True)
    _print_summary(manifest_csv)


if __name__ == "__main__":
    main()
