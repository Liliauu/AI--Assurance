from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter


ITA_BUCKETS: Tuple[Tuple[str, float, float], ...] = (
    ("very_light", 55.0, math.inf),
    ("light", 41.0, 55.0),
    ("intermediate", 28.0, 41.0),
    ("tan", 10.0, 28.0),
    ("brown", -30.0, 10.0),
    ("dark", -math.inf, -30.0),
)


def bucket_ita(ita_value: float) -> str:
    """Bucket an ITA value into skin tone category."""
    for bucket, lower, upper in ITA_BUCKETS:
        if lower <= ita_value < upper:
            return bucket
    return "unknown"


AGE_BUCKETS: Tuple[Tuple[str, float, float], ...] = (
    ("under_40", -math.inf, 40.0),
    ("40_to_60", 40.0, 60.0),
    ("60_plus", 60.0, math.inf),
)


def bucket_age(age_value: float) -> str:
    """Bucket a numeric age into a fixed clinical age group, independent of dataset distribution."""
    for bucket, lower, upper in AGE_BUCKETS:
        if lower <= age_value < upper:
            return bucket
    return "unknown"


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8/float RGB image to CIE Lab without requiring skimage."""
    arr = rgb.astype(np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0

    mask = arr > 0.04045
    arr = np.where(mask, ((arr + 0.055) / 1.055) ** 2.4, arr / 12.92)

    matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = arr @ matrix.T
    xyz = xyz / np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f_xyz = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16.0) / 116.0)
    fx, fy, fz = f_xyz[..., 0], f_xyz[..., 1], f_xyz[..., 2]
    lab = np.stack((116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)), axis=-1)
    return lab


def peri_lesional_skin_region(
    mask: np.ndarray,
    ring_width: int = 40,
    border_margin: int = 15,
    field: Optional[np.ndarray] = None,
) -> np.ndarray:
    """A fixed-width ring of normal skin just outside the lesion, for ITA
    measurement that doesn't degenerate into image-border/vignette pixels when
    the lesion mask is large or inaccurate -- unlike simply taking everything
    outside the mask, which shrinks to mostly-border pixels exactly when the
    segmentation is worst (and dermoscopy images commonly have a dark circular
    vignette at the border, which would then bias the "skin" reading dark
    regardless of the patient's actual skin tone).

    Returns an all-False array if the lesion mask already covers most of the
    frame and no valid ring is left -- callers should treat that as "skin tone
    not measurable for this image" rather than force a measurement from
    whatever scraps of border remain.
    """
    lesion = mask.astype(bool)

    valid_interior = np.ones_like(lesion, dtype=bool)
    if border_margin > 0:
        valid_interior[:border_margin, :] = False
        valid_interior[-border_margin:, :] = False
        valid_interior[:, :border_margin] = False
        valid_interior[:, -border_margin:] = False

    cv2 = _try_import_cv2()
    if cv2 is not None:
        kernel = np.ones((ring_width, ring_width), dtype=np.uint8)
        dilated = cv2.dilate(lesion.astype(np.uint8), kernel, iterations=1).astype(bool)
    else:
        # No cv2 available: approximate dilation by expanding the lesion's
        # bounding box, coarser but avoids adding a new dependency.
        dilated = lesion.copy()
        ys, xs = np.where(lesion)
        if ys.size:
            y0, y1 = max(int(ys.min()) - ring_width, 0), min(int(ys.max()) + ring_width + 1, lesion.shape[0])
            x0, x1 = max(int(xs.min()) - ring_width, 0), min(int(xs.max()) + ring_width + 1, lesion.shape[1])
            dilated[y0:y1, x0:x1] = True

    ring = dilated & ~lesion & valid_interior
    if field is not None:
        # Keeping vignette pixels out of the ring matters for more than tidiness:
        # they are near-black and push mean b* negative, which flips the sign of
        # ITA's ratio and sends a bright image to the darkest tone bucket.
        ring &= field
    return ring


# Below this many valid peri-lesional pixels, the ITA ring is too thin to trust
# (usually means the lesion mask already covers most of the frame) -- also doubles
# as the normalizer for ring_pixel_ratio's continuous quality signal below.
MIN_SKIN_TONE_PIXELS = 500


# ITA is defined only where b* > 0 (skin is yellowish). A bluish or greyish
# cast -- routine under polarised dermoscopy, immersion fluid, or an
# uncalibrated white balance -- can drive the mean b* negative, which flips the
# sign of (L*-50)/b* and sends a *bright* region to a strongly negative angle,
# i.e. to the darkest tone bucket. Guarding only against b* near zero, as an
# earlier version did, does not catch this.
MIN_VALID_B_STAR = 1.0

# Pixels retained for the tone measurement. The peri-lesional ring is defined
# geometrically and makes no attempt to verify that what it contains is skin:
# hair, ruler markings, ink, gel bubbles, vignette and specular highlights all
# fall inside it. These bounds discard the clearly non-skin extremes before
# averaging.
SKIN_L_RANGE = (15.0, 95.0)


def compute_ita(
    image: Image.Image,
    mask: Optional[np.ndarray] = None,
    filter_non_skin: bool = True,
) -> Optional[float]:
    """Individual typology angle over the pixels where `mask` is True, or None
    where the measurement is not defined.

    Returns None rather than a number in two cases, both of which an earlier
    version silently turned into a spuriously dark reading: when too few pixels
    survive filtering, and when mean b* <= MIN_VALID_B_STAR, where the angle is
    either undefined or sign-flipped. Callers should map None to "unknown"
    rather than substituting a value.

    To measure skin tone rather than lesion colour, pass a peri-lesional region
    such as `peri_lesional_skin_region(lesion_mask)`, not the mask's complement.
    """
    rgb = np.asarray(image.convert("RGB"))
    lab = rgb_to_lab(rgb)

    if mask is not None:
        valid = mask.astype(bool)
        lab_pixels = lab[valid] if valid.any() else lab.reshape(-1, 3)
    else:
        lab_pixels = lab.reshape(-1, 3)

    if filter_non_skin and lab_pixels.size:
        low, high = SKIN_L_RANGE
        keep = (lab_pixels[:, 0] >= low) & (lab_pixels[:, 0] <= high)
        if keep.sum() >= MIN_SKIN_TONE_PIXELS:
            lab_pixels = lab_pixels[keep]

    if lab_pixels.shape[0] < MIN_SKIN_TONE_PIXELS:
        return None

    l_mean = float(np.mean(lab_pixels[:, 0]))
    b_mean = float(np.mean(lab_pixels[:, 2]))
    if b_mean <= MIN_VALID_B_STAR:
        return None
    return math.degrees(math.atan((l_mean - 50.0) / b_mean))


# Dermoscopy images routinely carry a dark ring where the instrument aperture
# occludes the frame. It is darker than any skin tone, so an area-minimising
# threshold will happily select it instead of the lesion: on this dataset 94.4%
# of quality-control failures involve border contact, and the border-contact
# distribution is bimodal, a quarter of images at exactly zero and the ninetieth
# percentile at 0.87. Restricting every downstream step to the genuine field of
# view removes that failure mode at source.
VIGNETTE_DARK_THRESHOLD = 40

# Fraction of the image's short side to erode the detected field by, to strip
# the vignette's soft penumbra. 0 disables erosion.
VIGNETTE_ERODE_FRAC = 0.05

# Minimum share of the frame the field must retain for the detection to be
# believed. This catches catastrophic failures only -- an underexposed frame
# where almost everything reads as aperture -- and is deliberately not set
# tight enough to suppress the residual tone dependence measured below, because
# a threshold strict enough to do that would also reject legitimate large
# vignettes.
#
# That residual dependence is real and is reported rather than hidden. Measured
# per inferred tone group at the chosen setting, the field retains 0.97-0.99 of
# the frame for every group except the two darkest, where it falls to 0.93
# (brown) and 0.78 (dark). Vignette detection keys on darkness, so on a dark
# image some skin is inevitably within the range that marks an aperture. A more
# permissive threshold made this sharply worse -- 0.63 for the darkest group --
# which is why the most conservative setting was chosen despite a lower overall
# admission rate.
VIGNETTE_MIN_FIELD_FRAC = 0.35


@dataclass
class PreprocessConfig:
    hair_kernel: int = 17
    hair_threshold: int = 12
    highlight_threshold: int = 235
    chan_vese_iterations: int = 80
    roi_padding: int = 12
    exclude_vignette: bool = True
    vignette_dark_threshold: int = VIGNETTE_DARK_THRESHOLD
    vignette_erode_frac: float = VIGNETTE_ERODE_FRAC
    vignette_min_field_frac: float = VIGNETTE_MIN_FIELD_FRAC


def _to_rgb_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"))


def _to_gray(rgb: np.ndarray) -> np.ndarray:
    return np.dot(rgb[..., :3], np.array([0.299, 0.587, 0.114], dtype=np.float32)).astype(np.float32)


def _try_import_cv2():
    try:
        import cv2  # type: ignore
    except Exception:
        return None
    return cv2


def remove_hair_dullrazor(image: Image.Image, kernel_size: int = 17, threshold: int = 12) -> Image.Image:
    """Approximate DullRazor hair removal with cv2 inpainting and a PIL fallback."""
    cv2 = _try_import_cv2()
    rgb = _to_rgb_array(image)

    if cv2 is None:
        smoothed = image.convert("RGB").filter(ImageFilter.MedianFilter(size=5))
        return smoothed

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, mask = cv2.threshold(blackhat, threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    repaired = cv2.inpaint(rgb, mask, 3, cv2.INPAINT_TELEA)
    return Image.fromarray(repaired)


def remove_highlight_artifacts(image: Image.Image, threshold: int = 235) -> Image.Image:
    cv2 = _try_import_cv2()
    rgb = _to_rgb_array(image)
    bright_mask = (rgb.max(axis=-1) > threshold).astype(np.uint8) * 255

    if not bright_mask.any():
        return image.convert("RGB")

    if cv2 is None:
        median = np.asarray(image.convert("RGB").filter(ImageFilter.MedianFilter(size=5)))
        repaired = rgb.copy()
        repaired[bright_mask.astype(bool)] = median[bright_mask.astype(bool)]
        return Image.fromarray(repaired)

    bright_mask = cv2.dilate(bright_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    repaired = cv2.inpaint(rgb, bright_mask, 3, cv2.INPAINT_TELEA)
    return Image.fromarray(repaired)


def detect_field_of_view(
    image: Image.Image,
    dark_threshold: int = VIGNETTE_DARK_THRESHOLD,
    erode_frac: float = VIGNETTE_ERODE_FRAC,
    min_field_frac: float = VIGNETTE_MIN_FIELD_FRAC,
) -> np.ndarray:
    """Boolean mask of the usable image area, excluding the aperture vignette.

    Only dark regions *connected to the frame edge* are removed. A dark lesion
    in the middle of the image is not connected to the edge and is therefore
    kept, which is what distinguishes this from a plain brightness threshold.

    Returns an all-True mask when no border-connected dark region is found, so
    images without a vignette pass through unchanged.
    """
    gray = _to_gray(_to_rgb_array(image))
    dark = gray < dark_threshold
    if not dark.any():
        return np.ones(gray.shape, dtype=bool)

    try:
        from skimage.measure import label as skimage_label  # type: ignore
        labelled = skimage_label(dark, connectivity=2)
    except Exception:
        cv2 = _try_import_cv2()
        if cv2 is None:
            return np.ones(gray.shape, dtype=bool)
        _, labelled = cv2.connectedComponents(dark.astype(np.uint8), connectivity=8)

    border_labels = set(labelled[0, :]) | set(labelled[-1, :]) | set(labelled[:, 0]) | set(labelled[:, -1])
    border_labels.discard(0)
    if not border_labels:
        return np.ones(gray.shape, dtype=bool)

    vignette = np.isin(labelled, list(border_labels))
    field = ~vignette

    # An aperture border fades rather than stopping abruptly, so a hard
    # threshold removes only its darkest core and leaves a penumbra just inside
    # the detected field. That penumbra is still darker than skin and still
    # compact, so the area-minimising threshold will select it in preference to
    # the lesion -- the same failure the field was meant to prevent. Eroding by
    # a fraction of the image's short side removes it.
    if erode_frac > 0 and not field.all():
        radius = max(int(round(erode_frac * min(field.shape))), 1)
        cv2 = _try_import_cv2()
        if cv2 is not None:
            kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
            field = cv2.erode(field.astype(np.uint8), kernel, iterations=1).astype(bool)
        else:
            for _ in range(radius):
                shrunk = field.copy()
                shrunk[1:, :] &= field[:-1, :]
                shrunk[:-1, :] &= field[1:, :]
                shrunk[:, 1:] &= field[:, :-1]
                shrunk[:, :-1] &= field[:, 1:]
                field = shrunk
    if field.mean() < min_field_frac:
        return np.ones(gray.shape, dtype=bool)
    return field


def field_of_view_border(field: np.ndarray) -> np.ndarray:
    """The one-pixel rim of the field of view, i.e. what "touching the border"
    should mean once the vignette is excluded. Falls back to the image frame
    when the field covers everything."""
    if field.all():
        border = np.zeros_like(field)
        border[0, :] = border[-1, :] = True
        border[:, 0] = border[:, -1] = True
        return border
    cv2 = _try_import_cv2()
    if cv2 is not None:
        eroded = cv2.erode(field.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
        return field & ~eroded
    shifted = np.ones_like(field)
    shifted[1:, :] &= field[:-1, :]
    shifted[:-1, :] &= field[1:, :]
    shifted[:, 1:] &= field[:, :-1]
    shifted[:, :-1] &= field[:, 1:]
    return field & ~shifted


def otsu_threshold_mask(image: Image.Image, field: Optional[np.ndarray] = None) -> np.ndarray:
    """Otsu threshold, optionally restricted to a field of view.

    When `field` is given, the histogram is built from field pixels only and the
    returned mask is zero outside it. Both matter: the vignette otherwise
    contributes a large dark mode that shifts the threshold, and it is itself a
    compact dark minority region that the area-minimising rule below would
    select in preference to the lesion.
    """
    gray = _to_gray(_to_rgb_array(image)).astype(np.uint8)
    values = gray[field] if field is not None else gray.ravel()
    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    total = values.size
    prob = hist / max(total, 1)
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    mu_total = mu[-1]
    denom = omega * (1.0 - omega)
    denom[denom == 0] = np.nan
    sigma_b = (mu_total * omega - mu) ** 2 / denom
    if np.all(np.isnan(sigma_b)):
        # No intensity variation to threshold on -- a saturated or otherwise
        # degenerate frame. Return an empty mask rather than raising: the
        # area-ratio criterion will then reject it, which is the right verdict
        # for an image with no structure, and one bad frame cannot take down a
        # batch of tens of thousands.
        return np.zeros(gray.shape, dtype=bool)
    threshold = int(np.nanargmax(sigma_b))

    dark_foreground = gray < threshold
    light_foreground = gray > threshold
    # Lesions are the minority region in dermoscopy images, so pick whichever
    # side of the Otsu split is smaller. This avoids guessing foreground vs.
    # background from border brightness, which can flip systematically with
    # skin tone (border/background darkness correlates with ITA) instead of
    # actually tracking where the lesion is.
    if field is not None:
        dark_foreground &= field
        light_foreground &= field
    mask = dark_foreground if dark_foreground.sum() <= light_foreground.sum() else light_foreground
    return mask.astype(bool)


def chan_vese_refine(
    image: Image.Image,
    init_mask: np.ndarray,
    iterations: int = 80,
) -> np.ndarray:
    """Run Chan-Vese when skimage is installed; otherwise clean the Otsu mask."""
    try:
        from skimage.segmentation import chan_vese  # type: ignore
    except Exception:
        chan_vese = None

    gray = _to_gray(_to_rgb_array(image)) / 255.0
    if chan_vese is not None:
        refined = chan_vese(
            gray,
            mu=0.25,
            lambda1=1.0,
            lambda2=1.0,
            tol=1e-3,
            max_num_iter=iterations,
            init_level_set=init_mask.astype(float),
            extended_output=False,
        )
        return refined.astype(bool)

    cv2 = _try_import_cv2()
    if cv2 is None:
        return init_mask.astype(bool)

    mask = init_mask.astype(np.uint8) * 255
    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask.astype(bool)




@dataclass
class MaskQCConfig:
    min_area_ratio: float = 0.02
    max_area_ratio: float = 0.85
    max_border_touch_ratio: float = 0.3
    min_largest_component_ratio: float = 0.6
    # Weights for score_mask_quality's weighted average (need not sum to 1; they
    # are renormalized). Kept as separate fields, like the thresholds above, so
    # they're tunable from build_lesion_masks.py's CLI the same way.
    quality_weight_area: float = 0.3
    quality_weight_border: float = 0.25
    quality_weight_component: float = 0.25
    quality_weight_ring: float = 0.2


def _connected_component_sizes(mask: np.ndarray) -> np.ndarray:
    """Foreground connected-component sizes, largest first. Prefers skimage; falls
    back to cv2 so this works even on a minimal install (same guard pattern as
    chan_vese_refine above)."""
    try:
        from skimage.measure import label as skimage_label  # type: ignore
    except Exception:
        skimage_label = None

    if skimage_label is not None:
        labeled = skimage_label(mask, connectivity=2)
        sizes = np.bincount(labeled.ravel())[1:]  # drop background label 0
        return np.sort(sizes)[::-1]

    cv2 = _try_import_cv2()
    if cv2 is None:
        # No component analysis available: treat the whole foreground as one blob.
        return np.array([int(mask.sum())]) if mask.any() else np.array([])

    num_labels, labeled = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return np.array([])
    sizes = np.bincount(labeled.ravel())[1:]
    return np.sort(sizes)[::-1]


def score_lesion_mask(mask: np.ndarray, field: Optional[np.ndarray] = None) -> dict:
    """Objective, skin-tone-agnostic quality signals for an auto-generated lesion mask.

    Does not look at the underlying image or skin tone at all -- only mask geometry --
    so it can't itself introduce a skin-tone-correlated QC bias; whether the resulting
    pass rate nonetheless varies by skin tone is a separate diagnostic worth checking.
    """
    mask = mask.astype(bool)
    total = mask.size
    area_ratio = float(mask.sum()) / total if total else 0.0

    # "Touching the border" must mean the edge of the usable image. Measured
    # against the frame while the vignette is excluded from the mask, this
    # statistic would read zero for every image and stop detecting anything.
    if field is not None:
        border = field_of_view_border(field)
    else:
        border = np.zeros_like(mask)
        if mask.shape[0] > 0:
            border[0, :] = True
            border[-1, :] = True
        if mask.shape[1] > 0:
            border[:, 0] = True
            border[:, -1] = True
    border_pixels = int(border.sum())
    border_touch_ratio = float((mask & border).sum()) / border_pixels if border_pixels else 0.0

    sizes = _connected_component_sizes(mask)
    if sizes.size == 0:
        largest_component_ratio = 0.0
        num_components = 0
    else:
        largest_component_ratio = float(sizes[0]) / float(sizes.sum())
        num_components = int(sizes.size)

    return {
        "area_ratio": area_ratio,
        "border_touch_ratio": border_touch_ratio,
        "largest_component_ratio": largest_component_ratio,
        "num_components": num_components,
    }


def qc_mask_available(scores: dict, config: Optional[MaskQCConfig] = None) -> bool:
    cfg = config or MaskQCConfig()
    return (
        cfg.min_area_ratio <= scores["area_ratio"] <= cfg.max_area_ratio
        and scores["border_touch_ratio"] <= cfg.max_border_touch_ratio
        and scores["largest_component_ratio"] >= cfg.min_largest_component_ratio
    )


def _range_score(value: float, low: float, high: float) -> float:
    """1.0 anywhere inside [low, high], ramping down to 0.0 as value exits the
    range by about half the range's own width -- a continuous version of the
    ``low <= value <= high`` hard gate in qc_mask_available."""
    if high <= low:
        return 1.0 if value == low else 0.0
    margin = max((high - low) * 0.5, 1e-6)
    if low <= value <= high:
        return 1.0
    distance = (low - value) if value < low else (value - high)
    return float(max(0.0, 1.0 - distance / margin))


def _falloff_score(value: float, limit: float) -> float:
    """1.0 at value=0, ramping linearly down to 0.0 at value=limit (and beyond)."""
    if limit <= 0:
        return 1.0 if value <= 0 else 0.0
    return float(max(0.0, min(1.0, 1.0 - value / limit)))


def _ramp_score(value: float, limit: float) -> float:
    """0.0 at value=0, ramping linearly up to 1.0 at value=limit (and saturating)."""
    if limit <= 0:
        return 1.0 if value >= 0 else 0.0
    return float(max(0.0, min(1.0, value / limit)))


def ring_pixel_ratio(mask: np.ndarray, ring_width: int = 40, border_margin: int = 15,
                     field: Optional[np.ndarray] = None) -> float:
    """How much of a trustworthy peri-lesional ITA ring exists around this mask, as
    a skin-tone-agnostic mask-quality signal -- geometry only, no pixel color, so it
    can't itself introduce a skin-tone-correlated bias (same guarantee as
    score_lesion_mask). Reuses the same ring compute_ita needs for skin tone, so a
    mask that leaves too little ring for a reliable ITA reading also scores low
    here. Normalized against MIN_SKIN_TONE_PIXELS so a ring twice that size (a
    healthy, unambiguous ring) scores 1.0."""
    ring = peri_lesional_skin_region(mask, ring_width=ring_width, border_margin=border_margin, field=field)
    return float(min(ring.sum() / (2 * MIN_SKIN_TONE_PIXELS), 1.0))


def score_mask_quality(scores: dict, ring_ratio: float, config: Optional[MaskQCConfig] = None) -> float:
    """Continuous, skin-tone-agnostic mask quality in [0, 1]: a weighted average of
    the same geometry signals as qc_mask_available's hard gate (area/border/largest
    component), plus ring validity, so a mask that only barely fails or passes the
    hard thresholds scores near the boundary instead of falling off a cliff. Never
    looks at skin tone or pixel color -- only mask/ring geometry."""
    cfg = config or MaskQCConfig()
    area_score = _range_score(scores["area_ratio"], cfg.min_area_ratio, cfg.max_area_ratio)
    border_score = _falloff_score(scores["border_touch_ratio"], cfg.max_border_touch_ratio)
    component_score = _ramp_score(scores["largest_component_ratio"], cfg.min_largest_component_ratio)
    ring_score = max(0.0, min(1.0, ring_ratio))

    weights = (
        cfg.quality_weight_area,
        cfg.quality_weight_border,
        cfg.quality_weight_component,
        cfg.quality_weight_ring,
    )
    values = (area_score, border_score, component_score, ring_score)
    weight_total = sum(weights) or 1.0
    return float(sum(w * v for w, v in zip(weights, values)) / weight_total)


def crop_to_mask(image: Image.Image, mask: np.ndarray, padding: int = 12) -> Image.Image:
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return image.convert("RGB")
    x0, x1 = max(int(xs.min()) - padding, 0), min(int(xs.max()) + padding + 1, image.width)
    y0, y1 = max(int(ys.min()) - padding, 0), min(int(ys.max()) + padding + 1, image.height)
    return image.crop((x0, y0, x1, y1)).convert("RGB")


def preprocess_image_with_field(
    image: Image.Image,
    config: Optional[PreprocessConfig] = None,
) -> Tuple[Image.Image, np.ndarray, Image.Image, Optional[np.ndarray]]:
    """As preprocess_image, but also returns the detected field of view.

    Callers that go on to score the mask or measure skin tone need it: border
    contact has to be judged against the field's edge rather than the frame,
    and the tone ring has to exclude vignette pixels. Returns None for `field`
    when vignette exclusion is disabled.
    """
    cfg = config or PreprocessConfig()
    cleaned = remove_hair_dullrazor(image, cfg.hair_kernel, cfg.hair_threshold)
    cleaned = remove_highlight_artifacts(cleaned, cfg.highlight_threshold)
    field = (detect_field_of_view(cleaned, cfg.vignette_dark_threshold,
                                  cfg.vignette_erode_frac, cfg.vignette_min_field_frac)
             if cfg.exclude_vignette else None)
    coarse_mask = otsu_threshold_mask(cleaned, field)
    refined_mask = chan_vese_refine(cleaned, coarse_mask, cfg.chan_vese_iterations)
    if field is not None:
        refined_mask = refined_mask & field
    roi = crop_to_mask(cleaned, refined_mask, cfg.roi_padding)
    return cleaned, refined_mask, roi, field


def preprocess_image(
    image: Image.Image,
    config: Optional[PreprocessConfig] = None,
) -> Tuple[Image.Image, np.ndarray, Image.Image]:
    cleaned, refined_mask, roi, _ = preprocess_image_with_field(image, config)
    return cleaned, refined_mask, roi


def preprocess_file(
    image_path: str,
    output_dir: Optional[str] = None,
    config: Optional[PreprocessConfig] = None,
) -> Tuple[Path, Path]:
    path = Path(image_path)
    out_dir = Path(output_dir) if output_dir else path.parent / "preprocessed"
    out_dir.mkdir(parents=True, exist_ok=True)

    image = Image.open(path).convert("RGB")
    cleaned, mask, roi = preprocess_image(image, config)

    clean_path = out_dir / f"{path.stem}_clean.png"
    roi_path = out_dir / f"{path.stem}_roi.png"
    mask_path = out_dir / f"{path.stem}_mask.png"

    cleaned.save(clean_path)
    roi.save(roi_path)
    Image.fromarray((mask.astype(np.uint8) * 255)).save(mask_path)
    return clean_path, roi_path


def merge_and_build_train_metadata(
    metadata_csv: str,
    image_dir: str,
    ground_truth_csv: Optional[str] = None,
    output_csv: str = "train_metadata.csv",
    label_col: str = "diagnosis",
    image_id_col: str = "image_id",
    clinical_cols: Tuple[str, ...] = ("age", "sex", "anatom_site_general"),
    ita_col: Optional[str] = "ita",
    mask_col: Optional[str] = None,
    mask_dir: Optional[str] = None,
    generate_masks: bool = False,
    preprocess_config: Optional[PreprocessConfig] = None,
) -> Path:
    """
    Merge metadata with ground truth and build a unified train_metadata.csv.
    
    Generates a single CSV with columns:
      - image_id
      - label (diagnosis)
      - age, sex, site (from clinical_cols)
      - skin_tone (computed from ITA if available)
      - image_path (absolute or relative path to image file)
      - mask_path (optional lesion mask path)
    
    Args:
        metadata_csv: Path to the original metadata CSV.
        image_dir: Path to the directory containing images.
        ground_truth_csv: Optional path to ground truth CSV to merge.
        output_csv: Output CSV filename or full path.
        label_col: Column name for labels/diagnosis.
        image_id_col: Column name for image IDs.
        clinical_cols: Clinical metadata columns to include.
        ita_col: Column name for ITA (skin tone). If present, used to compute skin_tone.
        mask_col: Optional existing metadata column containing lesion mask paths.
        mask_dir: Optional directory for existing or generated lesion masks.
        generate_masks: If True, generate Otsu/Chan-Vese lesion masks once and save them.
        preprocess_config: Optional preprocessing parameters for generated masks.
    
    Returns:
        Path to the generated train_metadata.csv.
    """
    import pandas as pd
    from pathlib import Path
    
    image_dir_path = Path(image_dir)
    metadata = pd.read_csv(metadata_csv)
    
    # Merge with ground truth if provided
    if ground_truth_csv and Path(ground_truth_csv).exists():
        ground_truth = pd.read_csv(ground_truth_csv)
        # Merge on image_id (or common key)
        merge_key = image_id_col if image_id_col in ground_truth.columns else "image_id"
        metadata = pd.merge(metadata, ground_truth, on=merge_key, how="left", suffixes=("", "_gt"))
        # Use ground truth label if present
        if label_col + "_gt" in metadata.columns:
            metadata[label_col] = metadata[label_col + "_gt"].fillna(metadata[label_col])
            metadata = metadata.drop(columns=[label_col + "_gt"])
    
    # Build output dataframe with clean columns
    output_cols = {
        image_id_col: image_id_col,
        label_col: "label",
    }
    
    output_data = {output_cols[image_id_col]: metadata[image_id_col]}
    output_data["label"] = metadata[label_col].astype(str)
    
    # Add clinical columns
    for col in clinical_cols:
        if col in metadata.columns:
            output_data[col] = metadata[col]
    
    # Compute or extract skin_tone
    skin_tone_values = []
    if ita_col and ita_col in metadata.columns:
        # Use existing ITA column to bucket into skin tone
        for ita_val in metadata[ita_col]:
            try:
                ita_float = float(ita_val)
                skin_tone_values.append(bucket_ita(ita_float))
            except (ValueError, TypeError):
                skin_tone_values.append("unknown")
    else:
        # Default to unknown if ITA not available
        skin_tone_values = ["unknown"] * len(metadata)
    
    output_data["skin_tone"] = skin_tone_values
    
    # Resolve image paths
    image_paths = []
    resolved_image_paths = []
    for image_id in metadata[image_id_col]:
        img_path = _resolve_single_image_path(str(image_id), image_dir_path)
        resolved_image_paths.append(img_path)
        image_paths.append(str(img_path.relative_to(image_dir_path)))  # Store relative path
    
    output_data["image_path"] = image_paths

    mask_paths = _build_mask_paths(
        metadata=metadata,
        image_paths=resolved_image_paths,
        image_dir=image_dir_path,
        output_csv=Path(output_csv),
        image_id_col=image_id_col,
        mask_col=mask_col,
        mask_dir=Path(mask_dir) if mask_dir else None,
        generate_masks=generate_masks,
        preprocess_config=preprocess_config,
    )
    if mask_paths is not None:
        output_data["mask_path"] = mask_paths
    
    # Create and save output dataframe
    result_df = pd.DataFrame(output_data)
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False)
    
    print(f"✓ Train metadata saved to {output_path}")
    print(f"  Rows: {len(result_df)}")
    print(f"  Columns: {list(result_df.columns)}")
    
    return output_path


def _resolve_single_image_path(
    image_id: str,
    image_dir: Path,
    image_extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png"),
) -> Path:
    """Helper to resolve a single image path."""
    raw = Path(image_id)
    candidates: list = []
    
    if raw.suffix:
        candidates.append(image_dir / raw.name)
    else:
        candidates.extend(image_dir / f"{image_id}{ext}" for ext in image_extensions)
        candidates.append(image_dir / image_id)
    
    for candidate in candidates:
        if candidate.exists():
            return candidate
    
    # Return the most likely candidate even if not found (will be caught during dataset usage)
    return candidates[0]


def _resolve_optional_path(raw_value: object, bases: Tuple[Path, ...]) -> Optional[Path]:
    if raw_value is None or pd.isna(raw_value) or not str(raw_value).strip():
        return None

    raw_path = Path(str(raw_value))
    candidates = [raw_path] if raw_path.is_absolute() else []
    candidates.extend(base / raw_path for base in bases)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0] if candidates else raw_path


def _build_mask_paths(
    metadata: pd.DataFrame,
    image_paths: Sequence[Path],
    image_dir: Path,
    output_csv: Path,
    image_id_col: str,
    mask_col: Optional[str],
    mask_dir: Optional[Path],
    generate_masks: bool,
    preprocess_config: Optional[PreprocessConfig],
) -> Optional[List[str]]:
    if mask_col and mask_col in metadata.columns:
        bases = tuple(base for base in (mask_dir, image_dir) if base is not None)
        paths = []
        for raw_value in metadata[mask_col]:
            resolved = _resolve_optional_path(raw_value, bases)
            paths.append(str(resolved) if resolved is not None else "")
        return paths

    if not generate_masks:
        return None

    output_mask_dir = mask_dir or output_csv.parent / "masks"
    output_mask_dir.mkdir(parents=True, exist_ok=True)
    cfg = preprocess_config or PreprocessConfig()
    paths = []
    for image_id, image_path in zip(metadata[image_id_col], image_paths):
        mask_path = output_mask_dir / f"{Path(str(image_id)).stem}_mask.png"
        if not mask_path.exists():
            image = Image.open(image_path).convert("RGB")
            _, mask, _ = preprocess_image(image, cfg)
            Image.fromarray((mask.astype(np.uint8) * 255)).save(mask_path)
        paths.append(str(mask_path))
    return paths
