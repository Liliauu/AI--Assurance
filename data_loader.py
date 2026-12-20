from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from preprocess import bucket_age, bucket_ita, compute_ita, rgb_to_lab

try:
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TF
except Exception as exc:  # pragma: no cover - dependency guard
    transforms = None
    InterpolationMode = None
    TF = None
    _TORCHVISION_IMPORT_ERROR = exc
else:
    _TORCHVISION_IMPORT_ERROR = None


@dataclass
class DataConfig:
    metadata_csv: str
    image_dir: str
    label_col: str = "diagnosis"
    image_id_col: str = "image_id"
    # Empty by default. A study that evaluates fairness across sex must not feed
    # sex to the model as a feature, and the same argument applies to any
    # attribute the evaluation groups by. Callers that want a clinical block
    # pass the columns explicitly, e.g. ("age", "anatom_site_general").
    clinical_cols: Sequence[str] = field(default_factory=tuple)
    sensitive_col: Optional[str] = None
    ita_col: Optional[str] = "ita"
    age_col: Optional[str] = "age"
    sex_col: Optional[str] = "sex"
    mask_col: Optional[str] = None
    mask_dir: Optional[str] = None
    mask_quality_col: Optional[str] = "mask_quality"
    ignore_mask_qc: bool = False
    # A real, continuous soft-segmentation probability map, kept as a SEPARATE
    # tensor from lesion_mask ("mask_prob"/"mask_prob_available" in
    # __getitem__/collate_skin_batch) rather than overloading one ambiguous
    # tensor for both binary geometry and probability. None (default): no
    # such column, so mask_prob is never populated and callers that read it
    # (graph_builder.py's prob_geom_residual/prob_geom_quality_residual) fall
    # back to the binary lesion mask instead, explicitly logged as such --
    # see GraphBuildConfig.mask_mode. Resized with BILINEAR interpolation and
    # never thresholded (unlike mask_col's NEAREST + binarize), so continuous
    # values in [0, 1] survive resizing and augmentation intact.
    mask_prob_col: Optional[str] = None
    mask_prob_dir: Optional[str] = None
    # Mask-guided lesion ROI second view (models/cnn_vig_hybrid.py's
    # mask_mode="prob_geom_quality_roi_dual"). False (default): __getitem__
    # still returns roi_image/roi_available (zeros/False) for every mode, so
    # collate_skin_batch never needs a conditional -- but no crop, no extra
    # PIL work, and the exact same image/mask handling as every other mode.
    # roi_scale is the square-crop expansion around the lesion bounding box
    # (1.25 = 25% extra context), applied at ORIGINAL image resolution before
    # any resize -- see _lesion_roi_box / __getitem__.
    include_roi: bool = False
    roi_scale: float = 1.25
    img_size: int = 224
    augment: bool = True
    # 'legacy' reproduces the original augmentation exactly;
    # 'conservative' softens crop/rotation and drops perspective.
    augmentation_profile: str = "legacy"
    compute_ita_if_missing: bool = True
    image_extensions: Sequence[str] = (".jpg", ".jpeg", ".png")
    mask_extensions: Sequence[str] = (".png", ".jpg", ".jpeg")
    unknown_sensitive_value: str = "unknown"


def _require_torchvision() -> None:
    if transforms is None:
        raise ImportError(
            "torchvision is required for image transforms. Install torchvision to use this dataset."
        ) from _TORCHVISION_IMPORT_ERROR


AUGMENTATION_PROFILES: Dict[str, Dict[str, Any]] = {
    # The original settings, kept bit-for-bit so legacy runs reproduce.
    "legacy": {
        "crop_scale": (0.75, 1.0),
        "crop_ratio": (0.9, 1.1),
        "rotation_degrees": 30.0,
        "perspective_prob": 0.25,
        "perspective_distortion": 0.18,
        "jitter": {"brightness": 0.12, "contrast": 0.12, "saturation": 0.08, "hue": 0.02},
    },
    # Gentler geometry. A crop taking as little as 75% of the frame can remove
    # part of a peripheral lesion outright, and a perspective warp changes the
    # very border morphology -- asymmetry, irregularity -- that the diagnosis
    # depends on. Both are plausible ways for augmentation to destroy the label
    # rather than preserve it, so this profile keeps the crop close to the full
    # frame, drops perspective entirely, and softens the rotation.
    "conservative": {
        "crop_scale": (0.90, 1.0),
        "crop_ratio": (0.95, 1.05),
        "rotation_degrees": 20.0,
        "perspective_prob": 0.0,
        "perspective_distortion": 0.0,
        "jitter": {"brightness": 0.10, "contrast": 0.10, "saturation": 0.06, "hue": 0.015},
    },
}


def augmentation_profile(name: str) -> Dict[str, Any]:
    if name not in AUGMENTATION_PROFILES:
        raise ValueError(f"augmentation_profile must be one of {sorted(AUGMENTATION_PROFILES)}, got {name!r}")
    return AUGMENTATION_PROFILES[name]


def build_transforms(img_size: int = 224, augment: bool = True, profile: str = "legacy"):
    _require_torchvision()

    if augment:
        cfg = augmentation_profile(profile)
        ops = [
            transforms.RandomResizedCrop(img_size, scale=cfg["crop_scale"], ratio=cfg["crop_ratio"]),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(cfg["rotation_degrees"]),
        ]
        if cfg["perspective_prob"] > 0:
            ops.append(transforms.RandomPerspective(
                distortion_scale=cfg["perspective_distortion"], p=cfg["perspective_prob"]))
        ops += [
            transforms.ColorJitter(**cfg["jitter"]),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
        return transforms.Compose(ops)

    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def mask_to_tensor(mask: Image.Image, img_size: int = 224) -> torch.Tensor:
    _require_torchvision()
    resized = TF.resize(mask.convert("L"), [img_size, img_size], interpolation=InterpolationMode.NEAREST)
    tensor = TF.pil_to_tensor(resized).float() / 255.0
    return (tensor > 0.5).float()


def prob_map_to_tensor(prob: Image.Image, img_size: int = 224) -> torch.Tensor:
    """Continuous soft-segmentation probability map -> (1, H, W) tensor in
    [0, 1]. BILINEAR (not NEAREST) and never thresholded, unlike
    mask_to_tensor: a probability map's whole point is the continuous value,
    and resizing with NEAREST or binarizing at 0.5 would silently turn it
    back into geometry indistinguishable from an ordinary binary mask.
    """
    _require_torchvision()
    resized = TF.resize(prob.convert("L"), [img_size, img_size], interpolation=InterpolationMode.BILINEAR)
    return (TF.pil_to_tensor(resized).float() / 255.0).clamp(0.0, 1.0)


def lesion_roi_box(mask_array: np.ndarray, scale: float, width: int, height: int) -> Optional[Tuple[int, int, int, int]]:
    """Square lesion ROI box (left, top, right, bottom), in the SAME pixel
    coordinates as mask_array (i.e. the ORIGINAL image resolution -- this
    must be called before any resize, or the box describes the wrong image).

    None if the mask has no positive pixels at all (nothing to crop around).
    The box is expanded by `scale` around the lesion's own bounding box,
    forced square (side = scale * max(bbox_w, bbox_h)) so the eventual
    resize to img_size doesn't anisotropically stretch the lesion, and
    clamped to the image by SHIFTING first and shrinking only if the image
    itself is smaller than the requested side -- a lesion near the border
    keeps its full requested context instead of being asymmetrically cropped
    against just the one edge it's closest to.
    """
    ys, xs = np.nonzero(mask_array)
    if ys.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = scale * max(x1 - x0, y1 - y0)
    side = min(side, float(max(width, height)))  # never request a box bigger than the image itself
    half = side / 2.0

    left, right = cx - half, cx + half
    if left < 0:
        right -= left; left = 0.0
    if right > width:
        left -= (right - width); right = float(width)
    left = max(left, 0.0)

    top, bottom = cy - half, cy + half
    if top < 0:
        bottom -= top; top = 0.0
    if bottom > height:
        top -= (bottom - height); bottom = float(height)
    top = max(top, 0.0)

    return int(round(left)), int(round(top)), int(round(min(right, width))), int(round(min(bottom, height)))


def roi_image_to_tensor(image: Image.Image, img_size: int) -> torch.Tensor:
    """Deterministic resize + ImageNet normalize for the ROI second view --
    no random geometric augmentation of its own. The ROI's role is to be a
    different, higher-effective-resolution VIEW of the lesion the mask
    already located; co-augmenting a crop that lives in a different
    coordinate frame from the full image's own independently-sampled
    RandomResizedCrop would need a second, coupled set of sampled parameters
    for no clear benefit to the one-factor question this experiment asks
    (does the zoom itself help), so v1 keeps the ROI path deterministic in
    both the augment=True and augment=False cases.
    """
    _require_torchvision()
    resized = TF.resize(image.convert("RGB"), [img_size, img_size], interpolation=InterpolationMode.BILINEAR)
    tensor = TF.to_tensor(resized)
    return TF.normalize(tensor, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))


_MASK_AVAILABLE_TRUE_VALUES = {"1", "true", "t", "yes", "y"}
_MASK_AVAILABLE_FALSE_VALUES = {"0", "false", "f", "no", "n"}


def parse_mask_available(value: Any) -> Optional[bool]:
    """Robustly parse a QC ``mask_available`` cell into True/False/None (unknown)."""
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return bool(value)

    text = str(value).strip().lower()
    if text in ("", "nan", "none", "na", "null"):
        return None
    if text in _MASK_AVAILABLE_TRUE_VALUES:
        return True
    if text in _MASK_AVAILABLE_FALSE_VALUES:
        return False
    return None


def parse_mask_quality(value: Any) -> Optional[float]:
    """Coerce a manifest ``mask_quality`` cell to a float in [0, 1], or None if
    missing/unparseable (caller decides the default -- see SkinLesionDataset.__init__)."""
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(parsed):
        return None
    return max(0.0, min(1.0, parsed))


class PairedImageMaskTransform:
    """Apply matching geometry to an image, a lesion mask, and (optionally) a
    soft-segmentation probability map.

    Every geometric operation is sampled once and applied to all tensors
    present -- bilinear for the image and the probability map, nearest for
    the binary mask -- so all of them stay in exact pixel correspondence.
    Photometric jitter touches the image only. This pairing is what makes the
    mask-derived region/residual features annotate the CNN cells they are
    meant to annotate, and it is preserved unchanged across augmentation
    profiles; only the strength of the geometry varies.

    The probability map is deliberately never binarized or nearest-resized:
    unlike the mask, its continuous value in [0, 1] IS the signal (see
    data_loader.py's mask_prob_col / prob_map_to_tensor).
    """

    def __init__(self, img_size: int = 224, augment: bool = True,
                 profile: str = "legacy", area_log: Optional[List[float]] = None) -> None:
        _require_torchvision()
        self.img_size = img_size
        self.augment = augment
        self.profile_name = profile
        self.profile = augmentation_profile(profile)
        self.color_jitter = transforms.ColorJitter(**self.profile["jitter"])
        # Optional diagnostic sink: post-augmentation lesion area as a fraction
        # of the frame, appended per call. Used by the augmentation audit to
        # measure how often a crop removes the lesion; None disables it, which
        # is the default so training pays nothing for it.
        self.area_log = area_log

    def __call__(
        self, image: Image.Image, mask: Image.Image, prob: Optional[Image.Image] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        image = image.convert("RGB")
        mask = mask.convert("L")
        prob = prob.convert("L") if prob is not None else None
        cfg = self.profile

        if self.augment:
            i, j, h, w = transforms.RandomResizedCrop.get_params(
                image,
                scale=cfg["crop_scale"],
                ratio=cfg["crop_ratio"],
            )
            image = TF.resized_crop(
                image, i, j, h, w, [self.img_size, self.img_size],
                interpolation=InterpolationMode.BILINEAR,
            )
            mask = TF.resized_crop(
                mask, i, j, h, w, [self.img_size, self.img_size],
                interpolation=InterpolationMode.NEAREST,
            )
            if prob is not None:
                prob = TF.resized_crop(
                    prob, i, j, h, w, [self.img_size, self.img_size],
                    interpolation=InterpolationMode.BILINEAR,
                )

            if torch.rand(()) < 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
                if prob is not None:
                    prob = TF.hflip(prob)
            if torch.rand(()) < 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)
                if prob is not None:
                    prob = TF.vflip(prob)

            degrees = cfg["rotation_degrees"]
            angle = float(torch.empty(1).uniform_(-degrees, degrees).item())
            image = TF.rotate(image, angle, interpolation=InterpolationMode.BILINEAR)
            mask = TF.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)
            if prob is not None:
                prob = TF.rotate(prob, angle, interpolation=InterpolationMode.BILINEAR)

            if cfg["perspective_prob"] > 0 and torch.rand(()) < cfg["perspective_prob"]:
                startpoints, endpoints = transforms.RandomPerspective.get_params(
                    image.width, image.height,
                    distortion_scale=cfg["perspective_distortion"],
                )
                image = TF.perspective(
                    image, startpoints, endpoints, interpolation=InterpolationMode.BILINEAR,
                )
                mask = TF.perspective(
                    mask, startpoints, endpoints, interpolation=InterpolationMode.NEAREST,
                )
                if prob is not None:
                    prob = TF.perspective(
                        prob, startpoints, endpoints, interpolation=InterpolationMode.BILINEAR,
                    )

            image = self.color_jitter(image)  # photometric: image only, mask/prob untouched
        else:
            image = TF.resize(image, [self.img_size, self.img_size], interpolation=InterpolationMode.BILINEAR)
            mask = TF.resize(mask, [self.img_size, self.img_size], interpolation=InterpolationMode.NEAREST)
            if prob is not None:
                prob = TF.resize(prob, [self.img_size, self.img_size], interpolation=InterpolationMode.BILINEAR)

        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(image_tensor, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        mask_tensor = (TF.pil_to_tensor(mask).float() / 255.0 > 0.5).float()
        if self.area_log is not None:
            self.area_log.append(float(mask_tensor.mean()))
        prob_tensor = ((TF.pil_to_tensor(prob).float() / 255.0).clamp(0.0, 1.0)
                      if prob is not None else None)
        return image_tensor, mask_tensor, prob_tensor


class ClinicalEncoder:
    """Small fit-on-train metadata encoder for numeric and categorical columns."""

    def __init__(self, frame: pd.DataFrame, columns: Sequence[str]) -> None:
        self.columns = [col for col in columns if col in frame.columns]
        self.numeric_stats: Dict[str, Tuple[float, float]] = {}
        self.category_maps: Dict[str, Dict[str, int]] = {}

        for col in self.columns:
            numeric = pd.to_numeric(frame[col], errors="coerce")
            non_null_ratio = float(numeric.notna().mean()) if len(frame) else 0.0
            if non_null_ratio > 0.8:
                mean = float(numeric.mean()) if numeric.notna().any() else 0.0
                std = float(numeric.std()) if numeric.notna().any() else 1.0
                self.numeric_stats[col] = (mean, std if std > 1e-6 else 1.0)
            else:
                values = sorted(str(v).lower() for v in frame[col].fillna("unknown").unique())
                self.category_maps[col] = {value: idx for idx, value in enumerate(values)}

        self.output_dim = len(self.numeric_stats) + sum(len(v) + 1 for v in self.category_maps.values())

    def encode_row(self, row: pd.Series) -> torch.Tensor:
        pieces: List[float] = []
        for col in self.columns:
            if col in self.numeric_stats:
                mean, std = self.numeric_stats[col]
                value = pd.to_numeric(row.get(col, np.nan), errors="coerce")
                value = mean if pd.isna(value) else float(value)
                pieces.append((value - mean) / std)
            elif col in self.category_maps:
                mapping = self.category_maps[col]
                one_hot = [0.0] * (len(mapping) + 1)
                raw_value = str(row.get(col, "unknown")).lower()
                one_hot[mapping.get(raw_value, len(mapping))] = 1.0
                pieces.extend(one_hot)

        if not pieces:
            return torch.zeros(0, dtype=torch.float32)
        return torch.tensor(pieces, dtype=torch.float32)


def restore_clinical_encoder(state: Dict[str, Any]) -> ClinicalEncoder:
    """Rebuild a training-fitted ClinicalEncoder from a checkpoint's saved state.

    Every evaluation path must use this rather than letting SkinLesionDataset
    fit a fresh encoder on the split it is handed. Refitting has two failure
    modes and the quiet one is worse:

      * the categorical width changes whenever the evaluation split is missing
        one value of a column, which mismatches the projector the checkpoint was
        trained with and raises;
      * the width happens to agree but ``sorted(unique(values))`` produces a
        different ordering, so every one-hot slot silently means something else.
        Nothing raises, the numbers look plausible, and they are wrong.

    The encoder is reconstructed field by field rather than re-running
    __init__, which would need the training frame that is no longer available.
    """
    encoder = ClinicalEncoder.__new__(ClinicalEncoder)
    encoder.columns = list(state["columns"])
    encoder.numeric_stats = {k: tuple(v) for k, v in state["numeric_stats"].items()}
    encoder.category_maps = {k: dict(v) for k, v in state["category_maps"].items()}
    encoder.output_dim = int(state["output_dim"])
    return encoder


class SkinLesionDataset(Dataset):
    """
    ISIC/HAM10000-style dataset for skin lesion classification.
    
    Expects metadata_csv to be a pre-built train_metadata.csv with columns:
      - image_id
      - label (diagnosis)
      - age, sex, anatom_site_general (optional clinical metadata)
      - skin_tone (precomputed categorical)
      - image_path (relative or absolute path to image file)
      - mask_path (optional, relative or absolute lesion mask path)
    """

    def __init__(
        self,
        config: DataConfig,
        transform=None,
        label_to_index: Optional[Dict[str, int]] = None,
        sensitive_to_index: Optional[Dict[str, int]] = None,
        age_group_to_index: Optional[Dict[str, int]] = None,
        sex_to_index: Optional[Dict[str, int]] = None,
        clinical_encoder: Optional[ClinicalEncoder] = None,
    ) -> None:
        self.config = config
        self.metadata = pd.read_csv(config.metadata_csv)
        self.image_dir = Path(config.image_dir)
        self.mask_dir = Path(config.mask_dir) if config.mask_dir else None
        self.mask_prob_dir = Path(config.mask_prob_dir) if config.mask_prob_dir else None
        self.transform = transform or build_transforms(
            config.img_size, config.augment,
            getattr(config, "augmentation_profile", "legacy"))
        self.paired_transform = (
            None if transform is not None
            else PairedImageMaskTransform(
                config.img_size, config.augment,
                getattr(config, "augmentation_profile", "legacy"))
        )

        # A QC-provided mask_available column, when present, overrides path-based mask resolution.
        self.has_mask_available_col = "mask_available" in self.metadata.columns
        if self.has_mask_available_col:
            self.metadata["_mask_available_qc"] = self.metadata["mask_available"].apply(parse_mask_available)

        # Continuous mask_quality (from build_lesion_masks.py's manifest, merged in by
        # prepare_dataset.py) rides alongside the boolean QC gate above. Default is 1.0
        # for a row with no quality signal at all (old manifests / hand-provided masks
        # with no QC), and 0.0 when QC explicitly failed and quality is missing --
        # matches qc_mask_available's own verdict rather than silently trusting an
        # unscored mask.
        quality_col = config.mask_quality_col
        self.has_mask_quality_col = bool(quality_col) and quality_col in self.metadata.columns
        if self.has_mask_quality_col:
            parsed_quality = self.metadata[quality_col].apply(parse_mask_quality)
        else:
            parsed_quality = pd.Series([None] * len(self.metadata), index=self.metadata.index)

        def _default_quality(index: int) -> float:
            if self.has_mask_available_col:
                qc_value = parse_mask_available(self.metadata.at[index, "mask_available"])
                if qc_value is False:
                    return 0.0
            return 1.0

        self.metadata["_mask_quality"] = [
            value if value is not None else _default_quality(idx)
            for idx, value in zip(self.metadata.index, parsed_quality)
        ]
        # Independent of _mask_quality's own fallback above (which every
        # EXISTING mode -- hard_qc/soft -- already depends on and must keep
        # exactly as is): True wherever the quality value was itself missing
        # or unparseable at the source row, regardless of what _mask_quality
        # ended up defaulting to. Exists so a caller that must NOT silently
        # treat a missing quality score as 1.0 (mask_mode="soft_residual",
        # see graph_builder.py) can tell "genuinely measured 1.0" apart from
        # "defaulted to 1.0" after the fact -- information _mask_quality's
        # single float column has already thrown away by this point.
        self.metadata["_mask_quality_missing"] = parsed_quality.isna()

        # Validate required columns
        if config.label_col not in self.metadata.columns:
            raise ValueError(f"Missing label column: {config.label_col}")
        if config.image_id_col not in self.metadata.columns:
            raise ValueError(f"Missing image id column: {config.image_id_col}")

        # Build label mappings
        labels = self.metadata[config.label_col].astype(str)
        self.label_to_index = label_to_index or {label: idx for idx, label in enumerate(sorted(labels.unique()))}
        self.index_to_label = {idx: label for label, idx in self.label_to_index.items()}
        unknown_labels = sorted(set(labels.unique()) - set(self.label_to_index))
        if unknown_labels:
            raise ValueError(
                "Metadata contains labels that are absent from the training label mapping: "
                + ", ".join(unknown_labels)
            )

        # Validation/test datasets must use the encoder fitted on the training split.
        existing_clinical_cols = [col for col in config.clinical_cols if col in self.metadata.columns]
        self.clinical_encoder = clinical_encoder or ClinicalEncoder(self.metadata, existing_clinical_cols)

        # Extract or build sensitive values.
        # An explicit sensitive_col takes precedence. Previously a "skin_tone"
        # column in the CSV won regardless, so passing --sensitive-col sex was
        # silently ignored on any split carrying skin_tone and the evaluation
        # reported tone groups under the name of whatever was asked for.
        sensitive_values: List[str] = []
        if config.sensitive_col and config.sensitive_col in self.metadata.columns:
            sensitive_values = self.metadata[config.sensitive_col].fillna(config.unknown_sensitive_value).astype(str).tolist()
        elif config.sensitive_col:
            raise ValueError(
                f"sensitive_col={config.sensitive_col!r} was requested but is not a column of "
                f"{config.metadata_csv}. Available: {sorted(self.metadata.columns)[:12]}...")
        elif "skin_tone" in self.metadata.columns:
            sensitive_values = self.metadata["skin_tone"].fillna(config.unknown_sensitive_value).astype(str).tolist()
        elif config.ita_col and config.ita_col in self.metadata.columns:
            ita_values = pd.to_numeric(self.metadata[config.ita_col], errors="coerce")
            sensitive_values = [
                bucket_ita(float(value)) if not pd.isna(value) else config.unknown_sensitive_value
                for value in ita_values
            ]
        else:
            sensitive_values = [config.unknown_sensitive_value] * len(self.metadata)

        self.metadata["_sensitive_value"] = sensitive_values
        self.sensitive_to_index = sensitive_to_index or {
            value: idx for idx, value in enumerate(sorted(pd.Series(sensitive_values).astype(str).unique()))
        }
        self.index_to_sensitive = {idx: value for value, idx in self.sensitive_to_index.items()}

        # Age/sex are evaluation-only fairness attributes (age additionally feeds SNNL
        # pruning when requested): derived the same way as sensitive_values above, but
        # kept separate from it since the sampler/pruning default still keys on skin_tone.
        if config.age_col and config.age_col in self.metadata.columns:
            age_numeric = pd.to_numeric(self.metadata[config.age_col], errors="coerce")
            age_group_values = [
                bucket_age(float(value)) if not pd.isna(value) else config.unknown_sensitive_value
                for value in age_numeric
            ]
        else:
            age_group_values = [config.unknown_sensitive_value] * len(self.metadata)

        self.metadata["_age_group_value"] = age_group_values
        self.age_group_to_index = age_group_to_index or {
            value: idx for idx, value in enumerate(sorted(pd.Series(age_group_values).astype(str).unique()))
        }
        self.index_to_age_group = {idx: value for value, idx in self.age_group_to_index.items()}

        if config.sex_col and config.sex_col in self.metadata.columns:
            sex_values = self.metadata[config.sex_col].fillna(config.unknown_sensitive_value).astype(str).str.lower().tolist()
        else:
            sex_values = [config.unknown_sensitive_value] * len(self.metadata)

        self.metadata["_sex_value"] = sex_values
        self.sex_to_index = sex_to_index or {
            value: idx for idx, value in enumerate(sorted(pd.Series(sex_values).astype(str).unique()))
        }
        self.index_to_sex = {idx: value for value, idx in self.sex_to_index.items()}

    @property
    def clinical_dim(self) -> int:
        return self.clinical_encoder.output_dim

    @property
    def num_classes(self) -> int:
        return len(self.label_to_index)

    def _resolve_image_path(self, image_id: str, image_path: Optional[str] = None) -> Path:
        """
        Resolve image path from image_id or image_path column.
        If image_path is provided (from CSV), use it; otherwise search for image_id.
        """
        # If image_path column exists and is not empty, use it
        if image_path and str(image_path).lower() != "nan":
            full_path = self.image_dir / str(image_path)
            if full_path.exists():
                return full_path

        # Fall back to searching by image_id
        raw = Path(image_id)
        candidates: List[Path] = []

        if raw.suffix:
            candidates.append(self.image_dir / raw.name)
        else:
            candidates.extend(self.image_dir / f"{image_id}{ext}" for ext in self.config.image_extensions)
            candidates.append(self.image_dir / image_id)

        for candidate in candidates:
            if candidate.exists():
                return candidate

        raise FileNotFoundError(f"No image file found for image_id={image_id!r} in {self.image_dir}")

    def _candidate_mask_columns(self) -> List[str]:
        candidates = [self.config.mask_col] if self.config.mask_col else []
        candidates.extend(["mask_path", "lesion_mask_path", "segmentation_path", "segmentation_mask_path"])
        return [col for col in candidates if col and col in self.metadata.columns]

    def _resolve_mask_path(self, image_id: str, row: pd.Series) -> Optional[Path]:
        raw_values: List[str] = []
        for col in self._candidate_mask_columns():
            raw = row.get(col)
            if raw is not None and not pd.isna(raw) and str(raw).strip():
                raw_values.append(str(raw))

        candidates: List[Path] = []
        bases = [base for base in (self.mask_dir, self.image_dir) if base is not None]
        for raw_value in raw_values:
            raw_path = Path(raw_value)
            if raw_path.is_absolute():
                candidates.append(raw_path)
            for base in bases:
                candidates.append(base / raw_path)

        if self.mask_dir is not None:
            raw_id = Path(image_id)
            stem = raw_id.stem if raw_id.suffix else image_id
            for ext in self.config.mask_extensions:
                candidates.append(self.mask_dir / f"{stem}_mask{ext}")
                candidates.append(self.mask_dir / f"{stem}{ext}")

        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def _resolve_mask_prob_path(self, row: pd.Series) -> Optional[Path]:
        """Explicit-column-only, unlike _resolve_mask_path: a probability map
        is an opt-in, newly-introduced input, so there is no fuzzy fallback
        list of candidate column names and no image_id-based filename
        inference -- if config.mask_prob_col is not set, or the row's value
        for it is empty, there is simply no probability map for this row.
        """
        col = self.config.mask_prob_col
        if not col or col not in self.metadata.columns:
            return None
        raw = row.get(col)
        if raw is None or pd.isna(raw) or not str(raw).strip():
            return None

        raw_path = Path(str(raw))
        bases = [base for base in (self.mask_prob_dir, self.mask_dir, self.image_dir) if base is not None]
        candidates: List[Path] = [raw_path] if raw_path.is_absolute() else []
        candidates.extend(base / raw_path for base in bases)
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def __len__(self) -> int:
        return len(self.metadata)

    def _row_mask_qc(self, row: pd.Series) -> Optional[bool]:
        """True/False if the CSV's mask_available column decides this row, else None (no opinion)."""
        if not self.has_mask_available_col:
            return None
        value = row["_mask_available_qc"]
        if value is None or pd.isna(value):
            return None
        return bool(value)

    @staticmethod
    def _qc_disallows_mask(qc_value: Optional[bool]) -> bool:
        """True only when QC explicitly marks the row mask_available=False."""
        return qc_value is not None and not qc_value

    def __getitem__(self, index: int) -> Dict[str, Any]:
        row = self.metadata.iloc[index]
        image_id = str(row[self.config.image_id_col])

        # Try to use image_path from CSV if available
        image_path_from_csv = row.get("image_path", None) if "image_path" in self.metadata.columns else None
        image_path = self._resolve_image_path(image_id, image_path_from_csv)
        image = Image.open(image_path).convert("RGB")

        # QC verdict of False must short-circuit all path-based resolution/rediscovery,
        # unless the caller explicitly opted into seeing raw (possibly QC-failing)
        # masks via ignore_mask_qc -- used by GraphBuilder's "raw"/"soft" mask modes,
        # which want the real mask plus a continuous mask_quality confidence signal
        # instead of a hard zero-out.
        qc_value = self._row_mask_qc(row)
        # The project's existing, already-defined QC verdict, exposed as its
        # own field independent of ignore_mask_qc -- True unless the CSV's
        # mask_available column explicitly says False (same definition
        # _qc_disallows_mask already uses everywhere else; no new QC rule).
        # Consumed only by models/cnn_vig_hybrid.py's ROI dual-view fusion
        # gate (mask_mode="prob_geom_quality_roi_dual"): under
        # ignore_mask_qc=True (which that mode sets), a QC-failing mask is
        # still LOADED and cropped for descriptive/quality-weighted use
        # elsewhere, but the ROI branch must not treat it as a trustworthy
        # localisation instruction -- this field is what lets it tell the
        # difference. Costs nothing extra: qc_value is already computed
        # unconditionally on the line above.
        mask_qc_pass = not self._qc_disallows_mask(qc_value)
        mask = None
        if self.config.ignore_mask_qc or not self._qc_disallows_mask(qc_value):
            mask_path = self._resolve_mask_path(image_id, row)
            if mask_path is not None:
                try:
                    mask = Image.open(mask_path).convert("L")
                except (FileNotFoundError, OSError):
                    mask = None

        # Independent of the binary mask and its own QC verdict -- a probability
        # map is a separate, newly-introduced, always-opt-in tensor (see
        # DataConfig.mask_prob_col / _resolve_mask_prob_path). When
        # mask_prob_col is unset (the default), prob is always None here, which
        # collapses every branch below to exactly the pre-existing behaviour.
        prob_path = self._resolve_mask_prob_path(row)
        prob = None
        if prob_path is not None:
            try:
                prob = Image.open(prob_path).convert("L")
            except (FileNotFoundError, OSError):
                prob = None

        mask_available = mask is not None
        mask_prob_available = prob is not None
        prob_tensor: Optional[torch.Tensor] = None

        # ROI must be computed HERE, before anything below resizes `image` --
        # `image` and `mask` are still at their original, on-disk resolution
        # at this point. Cropping from a resized 320x320 image would not
        # recover any lesion detail the resize already destroyed, which is
        # the entire point of this second view (see lesion_roi_box /
        # roi_image_to_tensor docstrings).
        roi_available = False
        roi_tensor: Optional[torch.Tensor] = None
        # THREE evaluation-only diagnostic scalars -- none of them is ever
        # read by the model or the loss (see collate_skin_batch: they flow
        # into evaluate()'s degenerate-vs-normal subgroup breakdown only).
        # All NaN whenever roi_available is False.
        #   roi_bbox_area_ratio: the LESION's own raw bounding-box area /
        #     whole-image area -- descriptive only (how big is the lesion
        #     itself), NOT what is actually fed to the model.
        #   roi_crop_area_ratio: the FINAL crop's area / whole-image area,
        #     i.e. (box[2]-box[0])*(box[3]-box[1]) for the exact `box`
        #     returned by lesion_roi_box and passed to image.crop(box) two
        #     lines below -- square conversion + roi_scale expansion +
        #     boundary shift/clamp all already applied. This is the
        #     authoritative "is the ROI actually just the full image again"
        #     signal (a real-data audit found a bbox that looks modest can
        #     still expand to a near-full-image crop after these steps) --
        #     evaluate()'s degenerate/normal split and
        #     scripts/roi_occupancy_report.py both key off this field, via
        #     the same lesion_roi_box call, so there is exactly one
        #     definition of "final crop" in the whole codebase.
        #   roi_magnification = 1/sqrt(roi_crop_area_ratio): the crop's
        #     linear zoom factor over the full-image view (area-ratio based
        #     rather than a side-length ratio, since the final box need not
        #     be exactly square once boundary clamping has shrunk it in only
        #     one dimension -- see lesion_roi_box's docstring). ~1.0 = no
        #     effective zoom, ~2.0 = roughly 2x linear zoom.
        roi_bbox_area_ratio = float("nan")
        roi_crop_area_ratio = float("nan")
        roi_magnification = float("nan")
        if self.config.include_roi and mask is not None:
            mask_array = np.asarray(mask) > 127
            if mask_array.shape == (image.height, image.width):
                box = lesion_roi_box(mask_array, self.config.roi_scale, image.width, image.height)
                if box is not None:
                    roi_tensor = roi_image_to_tensor(image.crop(box), self.config.img_size)
                    roi_available = True
                    ys, xs = np.nonzero(mask_array)
                    bbox_w = int(xs.max()) - int(xs.min()) + 1
                    bbox_h = int(ys.max()) - int(ys.min()) + 1
                    image_area = float(image.width * image.height)
                    roi_bbox_area_ratio = (bbox_w * bbox_h) / image_area
                    crop_area = (box[2] - box[0]) * (box[3] - box[1])
                    roi_crop_area_ratio = crop_area / image_area
                    roi_magnification = (1.0 / math.sqrt(roi_crop_area_ratio)
                                         if roi_crop_area_ratio > 0 else float("nan"))
            # A shape mismatch between the mask and its own image (a data
            # problem, not a config one) falls back to roi_available=False
            # for this row rather than crashing the whole batch -- the same
            # graceful-degradation the rest of this method already applies to
            # an unreadable/missing mask file.
        if roi_tensor is None:
            if self.config.include_roi:
                # Placeholder only -- roi_available=False makes its content
                # irrelevant (the fusion gate in models/cnn_vig_hybrid.py
                # multiplies the whole ROI contribution by roi_available).
                # Reusing a deterministic resize of the full image avoids a
                # second, degenerate crop for the "no mask this row" case.
                roi_tensor = roi_image_to_tensor(image, self.config.img_size)
            else:
                # include_roi=False (every mode except prob_geom_quality_roi_
                # dual): no PIL work at all for a tensor nothing will ever
                # read -- a bare zero tensor costs nothing and keeps every
                # other mode's per-sample cost exactly what it was before
                # this feature existed.
                roi_tensor = torch.zeros((3, self.config.img_size, self.config.img_size), dtype=torch.float32)

        if mask is not None or prob is not None:
            if self.paired_transform is not None:
                # A placeholder never leaves this function: if the binary mask
                # itself is absent, mask_tensor is overwritten with zeros right
                # below regardless of what the paired transform computed for it.
                paired_mask = mask if mask is not None else Image.new("L", image.size, 0)
                image_tensor, mask_tensor, prob_tensor = self.paired_transform(image, paired_mask, prob)
                if not mask_available:
                    mask_tensor = torch.zeros((1, self.config.img_size, self.config.img_size), dtype=torch.float32)
            else:
                image_tensor = self.transform(image)
                mask_tensor = (mask_to_tensor(mask, self.config.img_size) if mask_available
                              else torch.zeros((1, self.config.img_size, self.config.img_size), dtype=torch.float32))
                if mask_prob_available:
                    prob_tensor = prob_map_to_tensor(prob, self.config.img_size)
        else:
            image_tensor = self.transform(image)
            mask_tensor = torch.zeros((1, self.config.img_size, self.config.img_size), dtype=torch.float32)

        if prob_tensor is None:
            prob_tensor = torch.zeros((1, self.config.img_size, self.config.img_size), dtype=torch.float32)

        label_name = str(row[self.config.label_col])
        sensitive_name = str(row["_sensitive_value"])
        age_group_name = str(row["_age_group_value"])
        sex_name = str(row["_sex_value"])

        return {
            "image": image_tensor,
            "lesion_mask": mask_tensor,
            "mask_available": torch.tensor(mask_available, dtype=torch.bool),
            "mask_quality": torch.tensor(float(row["_mask_quality"]), dtype=torch.float32),
            "mask_quality_missing": torch.tensor(bool(row["_mask_quality_missing"]), dtype=torch.bool),
            "mask_prob": prob_tensor,
            "mask_prob_available": torch.tensor(mask_prob_available, dtype=torch.bool),
            "roi_image": roi_tensor,
            "roi_available": torch.tensor(roi_available, dtype=torch.bool),
            "roi_bbox_area_ratio": torch.tensor(roi_bbox_area_ratio, dtype=torch.float32),
            "roi_crop_area_ratio": torch.tensor(roi_crop_area_ratio, dtype=torch.float32),
            "roi_magnification": torch.tensor(roi_magnification, dtype=torch.float32),
            "mask_qc_pass": torch.tensor(mask_qc_pass, dtype=torch.bool),
            "clinical": self.clinical_encoder.encode_row(row),
            "label": torch.tensor(self.label_to_index[label_name], dtype=torch.long),
            "sensitive": torch.tensor(self.sensitive_to_index.get(sensitive_name, 0), dtype=torch.long),
            "age_group": torch.tensor(self.age_group_to_index.get(age_group_name, 0), dtype=torch.long),
            "sex_attr": torch.tensor(self.sex_to_index.get(sex_name, 0), dtype=torch.long),
            "image_id": image_id,
            "label_name": label_name,
            "sensitive_name": sensitive_name,
            "age_group_name": age_group_name,
            "sex_name": sex_name,
        }

    def mask_qc_summary(self, verbose: bool = True) -> Dict[str, int]:
        """Diagnostic counts for mask QC handling. Checks path resolution only, does not open images."""
        total = len(self.metadata)
        qc_disabled = 0
        loaded_true = 0
        loaded_false = 0

        for _, row in self.metadata.iterrows():
            qc_value = self._row_mask_qc(row)
            if self._qc_disallows_mask(qc_value):
                qc_disabled += 1
                # Must mirror __getitem__'s gating exactly: under ignore_mask_qc=True
                # a QC-disabled row still attempts path resolution and can end up
                # mask_available=True, same as any other row below.
                if not self.config.ignore_mask_qc:
                    loaded_false += 1
                    continue
            image_id = str(row[self.config.image_id_col])
            resolved = self._resolve_mask_path(image_id, row)
            if resolved is not None:
                loaded_true += 1
            else:
                loaded_false += 1

        summary = {
            "total_rows": total,
            "qc_disabled_rows": qc_disabled,
            "loaded_mask_available_true": loaded_true,
            "loaded_mask_available_false": loaded_false,
        }
        if "_mask_quality" in self.metadata.columns:
            summary["mean_mask_quality"] = float(self.metadata["_mask_quality"].mean())
            summary["median_mask_quality"] = float(self.metadata["_mask_quality"].median())
        if verbose:
            quality_suffix = ""
            if "mean_mask_quality" in summary:
                quality_suffix = (
                    f" mean_mask_quality={summary['mean_mask_quality']:.3f}"
                    f" median_mask_quality={summary['median_mask_quality']:.3f}"
                )
            print(
                f"[mask QC] total={summary['total_rows']} "
                f"qc_disabled={summary['qc_disabled_rows']} "
                f"mask_available=True:{summary['loaded_mask_available_true']} "
                f"mask_available=False:{summary['loaded_mask_available_false']}"
                f"{quality_suffix}"
            )
        return summary


SAMPLING_MODES = ("natural", "class_balanced", "class_balanced_sqrt", "diagnosis_tone_balanced")


def make_group_weights(
    labels: Sequence[int],
    sensitive: Sequence[int],
    mode: str = "class_balanced",
    exclude_group: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """Per-sample sampling weights under one of four regimes.

    ``natural``
        Returns None; the caller shuffles instead. The empirical distribution is
        left alone.

    ``class_balanced``
        ``w_i = 1 / n_{y_i}``. Every diagnosis receives equal total mass and the
        tone composition inside a diagnosis is left at its natural proportions.
        This is the default: ISIC 2019's diagnosis imbalance is severe enough
        that it has to be handled, but balancing the joint diagnosis x tone cell
        is a much stronger intervention than the classification task needs.

    ``class_balanced_sqrt``
        ``w_i = 1 / sqrt(n_{y_i})``. A tempered version that moves part of the
        way towards balance without letting a 239-image class match a
        12,875-image one in expected draws.

    ``diagnosis_tone_balanced``
        ``w_i = 1 / (n_{y_i,s_i} K_{y_i})``, equalising every diagnosis x tone
        cell. This is a fairness-specific intervention, not a neutral
        preprocessing choice: with 40 dark-MEL images and 1,500 very-light-MEL
        images it gives the 40 the same expected draws as the 1,500, so those
        images are revisited roughly 37 times more often per epoch. That is a
        strong prior towards memorising rare cells, and it is applied here only
        when the tone-balanced regime is itself the object of study.

    ``exclude_group`` names the index of the unmeasured ("unknown") bucket. It
    is never dropped from training -- that would discard the images the mask
    pipeline fails on, which is the population this project is about -- but it
    is kept out of the group-balancing structure, because it is a measurement
    failure rather than a demographic group and the fairness metrics exclude it
    on exactly that reasoning. Concretely, under ``diagnosis_tone_balanced``
    those samples fall back to ``1 / n_y``: they keep their natural share within
    the label and are never oversampled for happening to form a small cell.
    """
    if mode not in SAMPLING_MODES:
        raise ValueError(f"sampling mode must be one of {SAMPLING_MODES}, got {mode!r}")
    if mode == "natural":
        return None

    y = [int(v) for v in labels]
    label_counts: Dict[int, int] = {}
    for v in y:
        label_counts[v] = label_counts.get(v, 0) + 1

    if mode == "class_balanced":
        return torch.tensor([1.0 / max(label_counts[v], 1) for v in y], dtype=torch.double)
    if mode == "class_balanced_sqrt":
        return torch.tensor([1.0 / math.sqrt(max(label_counts[v], 1)) for v in y], dtype=torch.double)

    # ---- diagnosis_tone_balanced --------------------------------------------
    sg = [int(v) for v in sensitive]
    measured = [g != exclude_group for g in sg] if exclude_group is not None else [True] * len(sg)

    cell_counts: Dict[Tuple[int, int], int] = {}
    groups_per_label: Dict[int, set] = {}
    measured_per_label: Dict[int, int] = {}
    for label, group, ok in zip(y, sg, measured):
        if not ok:
            continue
        cell_counts[(label, group)] = cell_counts.get((label, group), 0) + 1
        groups_per_label.setdefault(label, set()).add(group)
        measured_per_label[label] = measured_per_label.get(label, 0) + 1

    weights = []
    for label, group, ok in zip(y, sg, measured):
        n_y = max(label_counts[label], 1)
        if not ok or label not in groups_per_label:
            # unmeasured tone, or a label with no measured samples at all:
            # class-balanced only.
            weights.append(1.0 / n_y)
            continue
        k_y = len(groups_per_label[label])
        n_ys = max(cell_counts[(label, group)], 1)
        share = measured_per_label[label] / n_y      # natural measured share of the label
        weights.append(share / (k_y * n_ys))
    return torch.tensor(weights, dtype=torch.double)


def build_balanced_sampler(
    dataset: SkinLesionDataset,
    mode: str = "class_balanced",
    generator: Optional[torch.Generator] = None,
) -> Optional[WeightedRandomSampler]:
    """WeightedRandomSampler for the given regime, or None for ``natural``."""
    if mode == "natural":
        return None
    labels = [dataset.label_to_index[str(v)] for v in dataset.metadata[dataset.config.label_col]]
    sensitive = [
        dataset.sensitive_to_index.get(str(v), 0)
        for v in dataset.metadata["_sensitive_value"].fillna(dataset.config.unknown_sensitive_value)
    ]
    exclude = dataset.sensitive_to_index.get(dataset.config.unknown_sensitive_value)
    weights = make_group_weights(labels, sensitive, mode=mode, exclude_group=exclude)
    if weights is None:
        return None
    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True,
        generator=generator,
    )


def seed_worker(_worker_id: int) -> None:
    """Seed Python and NumPy from the worker-specific PyTorch seed."""
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def collate_skin_batch(items: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    batch = list(items)
    return {
        "image": torch.stack([item["image"] for item in batch], dim=0),
        "lesion_mask": torch.stack([item["lesion_mask"] for item in batch], dim=0),
        "mask_available": torch.stack([item["mask_available"] for item in batch], dim=0),
        "mask_quality": torch.stack([item["mask_quality"] for item in batch], dim=0),
        "mask_quality_missing": torch.stack([item["mask_quality_missing"] for item in batch], dim=0),
        "mask_prob": torch.stack([item["mask_prob"] for item in batch], dim=0),
        "mask_prob_available": torch.stack([item["mask_prob_available"] for item in batch], dim=0),
        "roi_image": torch.stack([item["roi_image"] for item in batch], dim=0),
        "roi_available": torch.stack([item["roi_available"] for item in batch], dim=0),
        "roi_bbox_area_ratio": torch.stack([item["roi_bbox_area_ratio"] for item in batch], dim=0),
        "roi_crop_area_ratio": torch.stack([item["roi_crop_area_ratio"] for item in batch], dim=0),
        "roi_magnification": torch.stack([item["roi_magnification"] for item in batch], dim=0),
        "mask_qc_pass": torch.stack([item["mask_qc_pass"] for item in batch], dim=0),
        "clinical": torch.stack([item["clinical"] for item in batch], dim=0),
        "label": torch.stack([item["label"] for item in batch], dim=0),
        "sensitive": torch.stack([item["sensitive"] for item in batch], dim=0),
        "age_group": torch.stack([item["age_group"] for item in batch], dim=0),
        "sex_attr": torch.stack([item["sex_attr"] for item in batch], dim=0),
        "image_id": [item["image_id"] for item in batch],
        "label_name": [item["label_name"] for item in batch],
        "sensitive_name": [item["sensitive_name"] for item in batch],
        "age_group_name": [item["age_group_name"] for item in batch],
        "sex_name": [item["sex_name"] for item in batch],
    }


def make_dataloader(
    dataset: SkinLesionDataset,
    batch_size: int = 16,
    num_workers: int = 4,
    sampling_mode: str = "class_balanced",
    shuffle: bool = True,
    generator: Optional[torch.Generator] = None,
    fair_sampling: Optional[bool] = None,
) -> DataLoader:
    """``sampling_mode`` is one of SAMPLING_MODES; see make_group_weights.

    ``fair_sampling`` is the previous boolean interface, kept so existing call
    sites keep working: True maps to the old behaviour
    (``diagnosis_tone_balanced``) and False to ``natural``.
    """
    if fair_sampling is not None:
        sampling_mode = "diagnosis_tone_balanced" if fair_sampling else "natural"
    sampler = build_balanced_sampler(dataset, mode=sampling_mode, generator=generator)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_skin_batch,
        worker_init_fn=seed_worker,
        generator=generator,
    )
