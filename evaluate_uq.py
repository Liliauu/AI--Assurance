"""Classification metrics, group fairness (PQD/DPM/EOM), and conformal
prediction utilities.

Conformal calibration and exchangeability: the validity of both
calibrate_conformal_threshold and calibrate_conformal_thresholds_by_group
rests on the calibration and test samples being exchangeable. Multiple images
of the same lesion are near-duplicates, not independent draws, so they are
not exchangeable with images from unrelated lesions -- the same reason
prepare_dataset.py splits train/val/test at the lesion_id level rather than
the image level (see its _grouped_stratified_split). --calibration-predictions
and --test-predictions must therefore come from CSVs that are themselves
lesion-disjoint (e.g. predictions on val.csv for calibration, test.csv for
evaluation, both produced by prepare_dataset.py's existing grouped split).
Never carve a calibration set out of the same CSV being evaluated by an
image-level random split -- that would put different images of one lesion on
both sides of the calibration/test boundary and break exchangeability exactly
the way an image-level train/test split would leak.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray, positive_label: int) -> Dict[str, int]:
    true_pos = y_true == positive_label
    pred_pos = y_pred == positive_label
    tp = int(np.logical_and(true_pos, pred_pos).sum())
    tn = int(np.logical_and(~true_pos, ~pred_pos).sum())
    fp = int(np.logical_and(~true_pos, pred_pos).sum())
    fn = int(np.logical_and(true_pos, ~pred_pos).sum())
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def macro_auroc(y_true: np.ndarray, probs: np.ndarray, num_classes: int) -> float:
    """One-vs-rest AUROC, macro-averaged over classes with both positives and
    negatives present.

    Implemented directly rather than via sklearn, which is not installed in the
    project environment. Uses the rank identity: AUC equals the Mann-Whitney U
    statistic normalised by the number of positive-negative pairs, with ties
    handled by average ranks.
    """
    aucs = []
    for c in range(num_classes):
        positive = y_true == c
        n_pos, n_neg = int(positive.sum()), int((~positive).sum())
        if n_pos == 0 or n_neg == 0:
            continue
        scores = probs[:, c]
        order = np.argsort(scores, kind="mergesort")
        ranks = np.empty(len(scores), dtype=float)
        ranks[order] = np.arange(1, len(scores) + 1)
        # average ranks within ties, otherwise identical scores bias the statistic
        sorted_scores = scores[order]
        i = 0
        while i < len(sorted_scores):
            j = i
            while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
                j += 1
            if j > i:
                ranks[order[i:j + 1]] = (i + j + 2) / 2.0
            i = j + 1
        auc = (ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
        aucs.append(float(auc))
    return float(np.mean(aucs)) if aucs else float("nan")


def classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    labels = list(labels) if labels is not None else sorted(np.unique(np.concatenate([yt, yp])).tolist())
    accuracy = float((yt == yp).mean()) if len(yt) else 0.0

    recalls: List[float] = []
    specificities: List[float] = []
    f1s: List[float] = []
    for label in labels:
        counts = confusion_counts(yt, yp, int(label))
        tp, tn, fp, fn = counts["tp"], counts["tn"], counts["fp"], counts["fn"]
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        specificity = tn / max(tn + fp, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        recalls.append(recall)
        specificities.append(specificity)
        f1s.append(f1)

    return {
        "accuracy": accuracy,
        "sensitivity_macro": float(np.mean(recalls)) if recalls else 0.0,
        "specificity_macro": float(np.mean(specificities)) if specificities else 0.0,
        "f1_macro": float(np.mean(f1s)) if f1s else 0.0,
    }


def build_merged_label_mapping(label_to_index: Dict[str, int],
                               merge_map: Dict[str, str]) -> Tuple[np.ndarray, Dict[str, int]]:
    """General-purpose class-merging utility: collapses one or more native
    class NAMES onto a shared merged name (merge_map[name] -> merged name;
    a name absent from merge_map maps to itself), independent of exactly
    which classes/indices a given split happens to have. Lives here (not in
    train_cnn_vig_hybrid.py or train_cnn_performance.py) because both of
    those training scripts need it and the CNN-only one deliberately shares
    nothing with the graph experiments beyond dataset/evaluation utilities.

    Returns (index_remap, merged_label_to_index):
      index_remap is a plain np.ndarray of length len(label_to_index) --
      index_remap[i] is the merged class index for native class index i, so
      an array of native predictions/labels can be remapped directly via
      index_remap[y]. merged_label_to_index is the resulting {name: index}
      map for the merged space, in alphabetical order (the same convention
      SkinLesionDataset already uses for the native space).
    """
    merged_names = sorted({merge_map.get(name, name) for name in label_to_index})
    merged_label_to_index = {name: i for i, name in enumerate(merged_names)}
    index_remap = np.zeros(len(label_to_index), dtype=np.int64)
    for name, idx in label_to_index.items():
        index_remap[idx] = merged_label_to_index[merge_map.get(name, name)]
    return index_remap, merged_label_to_index


def merge_predicted_probabilities(probs: np.ndarray, index_remap: np.ndarray,
                                  num_merged_classes: int) -> np.ndarray:
    """The ONLY correct way to turn a native-space PREDICTION into a merged-
    space one: sum each sample's per-class probabilities into their merged
    super-class BEFORE taking any argmax, then argmax in the merged space.

    Do NOT take the native argmax first and merely relabel the winner via
    index_remap[native_pred] -- that looks equivalent but is not. Worked
    example (AK+SCC -> AKIEC): a sample with P(AK)=0.30, P(SCC)=0.25,
    P(BCC)=0.35 (remainder spread over other classes) has native argmax BCC
    (0.35 is the largest single value), so relabelling the winner gives BCC
    in the merged space too. But P(AKIEC) = P(AK)+P(SCC) = 0.55 > P(BCC), so
    the correct merged-space prediction is AKIEC. The two methods agree
    whenever the native argmax winner already belongs to the merged class
    being asked about (adding another non-negative probability to an
    already-winning class cannot make it lose), so relabel-the-winner can
    only ever make a merged class's own recall/F1 look WORSE than it truly
    is, never better -- a one-directional bias, not just occasional noise.
    True labels do not have this problem (a ground-truth AK sample really is
    an AKIEC sample in the merged space, unambiguously) -- only predictions,
    which come from a distribution, need this treatment.

    probs: (N, num_native_classes) array of predicted probabilities (softmax
    output; must sum to ~1 along axis 1 for the summed merged values to mean
    "probability", though the argmax itself only needs relative ordering).
    Returns (N,) merged-space argmax predictions.
    """
    num_native = probs.shape[1]
    grouping = np.zeros((num_native, num_merged_classes), dtype=probs.dtype)
    grouping[np.arange(num_native), index_remap] = 1.0
    merged_probs = probs @ grouping
    return merged_probs.argmax(axis=-1)


# AK (actinic keratosis) and SCC (squamous cell carcinoma) merged into the
# classic HAM10000/ISIC-2018 "AKIEC" super-class for a secondary 7-class
# evaluation/checkpoint tracked ALONGSIDE each training script's native
# 8-class ISIC2019 taxonomy -- ISIC2019 is the dataset that split HAM10000's
# single AKIEC class into these two; merging them back lets results compare
# directly against 7-class literature baselines. Every other class maps to
# itself. Purely a reporting transform, computed from the SAME predictions:
# never touches training, the loss, or any native metric (including a
# script's own best.pt selection criterion, which always stays keyed on the
# native-space metric).
SEVEN_CLASS_MERGE_MAP = {"AK": "AKIEC", "SCC": "AKIEC"}


def subgroup_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    sensitive: Sequence[int],
) -> Dict[int, Dict[str, float]]:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    sg = np.asarray(sensitive)
    results: Dict[int, Dict[str, float]] = {}
    for group in sorted(np.unique(sg).tolist()):
        mask = sg == group
        results[int(group)] = classification_metrics(yt[mask], yp[mask])
    return results


def drop_unmeasured_groups(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    sensitive: Sequence[int],
    exclude_groups: Optional[Sequence[int]] = None,
):
    """Remove samples whose sensitive attribute could not be measured.

    "unknown" is not a demographic group: it marks a failed measurement. Letting
    it into a between-group statistic is meaningless -- PQD would take its
    minimum over a category that does not correspond to any population, and the
    max-min gaps would widen or narrow according to how many measurements failed.
    This matters in proportion to how often measurement fails, which for
    photometric skin-tone inference is not rare (Section on ITA validity).
    """
    yt, yp, sg = np.asarray(y_true), np.asarray(y_pred), np.asarray(sensitive)
    if not exclude_groups:
        return yt, yp, sg
    keep = ~np.isin(sg, np.asarray(list(exclude_groups)))
    return yt[keep], yp[keep], sg[keep]


# The three functions below (PQD, DPM, EOM) are retained so earlier results can
# be reproduced, but are no longer part of what fairness_summary reports. The
# reported metrics are the equalized-odds family, which states the same concern
# in Hardt et al.'s terms and separates the two error directions that PQD's
# accuracy ratio conflates.
def calc_PQD(y_true: Sequence[int], y_pred: Sequence[int], sensitive: Sequence[int]) -> float:
    """Prediction quality disparity: min subgroup accuracy / max subgroup accuracy."""
    groups = subgroup_metrics(y_true, y_pred, sensitive)
    accuracies = [metrics["accuracy"] for metrics in groups.values()]
    if not accuracies:
        return 0.0
    return min(accuracies) / max(max(accuracies), 1e-8)


def calc_DPM(y_pred: Sequence[int], sensitive: Sequence[int], positive_label: int = 1) -> float:
    """Demographic parity metric as max-min positive prediction rate gap."""
    yp = np.asarray(y_pred)
    sg = np.asarray(sensitive)
    rates = []
    for group in sorted(np.unique(sg).tolist()):
        mask = sg == group
        rates.append(float((yp[mask] == positive_label).mean()) if mask.any() else 0.0)
    return max(rates) - min(rates) if rates else 0.0


def calc_EOM(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    sensitive: Sequence[int],
    positive_label: int = 1,
) -> float:
    """Equal opportunity metric as max-min true positive rate gap.

    Groups with no ground-truth positive samples are skipped rather than
    scored as TPR=0: there is no data to evaluate the model's true-positive
    rate on them, so forcing in a 0 would read as "the model fails this
    group" when the correct reading is "this group can't be measured here".
    """
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    sg = np.asarray(sensitive)
    tprs = []
    for group in sorted(np.unique(sg).tolist()):
        mask = (sg == group) & (yt == positive_label)
        if not mask.any():
            continue
        tprs.append(float((yp[mask] == positive_label).mean()))
    return max(tprs) - min(tprs) if len(tprs) >= 2 else 0.0


def multiclass_dpm(y_pred: Sequence[int], sensitive: Sequence[int], num_classes: int) -> float:
    """Macro-averaged DPM: mean of the one-vs-rest DPM gap over every class."""
    scores = [calc_DPM(y_pred, sensitive, positive_label=c) for c in range(num_classes)]
    return float(np.mean(scores)) if scores else 0.0


def multiclass_eom(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    sensitive: Sequence[int],
    num_classes: int,
) -> float:
    """Macro-averaged EOM: mean of the one-vs-rest EOM gap over classes that have support."""
    yt = np.asarray(y_true)
    scores = [
        calc_EOM(y_true, y_pred, sensitive, positive_label=c)
        for c in range(num_classes)
        if (yt == c).any()
    ]
    return float(np.mean(scores)) if scores else 0.0


def _rates_by_group(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
    positive_label: int,
    min_support: int = 1,
):
    """Per-group TPR and FPR for one class in one-vs-rest form.

    A group contributes a TPR only if it contains at least `min_support`
    ground-truth positives for the class, and an FPR only if it contains at
    least that many negatives. A group with no positives has no measurable
    true-positive rate, and scoring it as zero would read as "the model fails
    this group" where the correct reading is "this group cannot be measured
    here" -- the same convention the rest of this module uses.
    """
    tprs, fprs = [], []
    for group in sorted(np.unique(sensitive).tolist()):
        in_group = sensitive == group
        positives = in_group & (y_true == positive_label)
        negatives = in_group & (y_true != positive_label)
        if positives.sum() >= min_support:
            tprs.append(float((y_pred[positives] == positive_label).mean()))
        if negatives.sum() >= min_support:
            fprs.append(float((y_pred[negatives] == positive_label).mean()))
    return tprs, fprs


def _gap(values) -> Optional[float]:
    """Max-min range, or None when fewer than two groups could be measured.

    Returning 0.0 for an unmeasurable class -- as this previously did -- is not
    a neutral default. Zero is the value that denotes *perfect parity*, so a
    class whose disparity could not be measured at all was being averaged in as
    though it were the fairest possible case, dragging every macro average
    downward by an amount that grows with how many classes are unmeasurable.
    On a corpus with classes as small as dermatofibroma, and with six tone
    groups to populate, that is not a rare corner. Unmeasurable now propagates
    as None and is skipped by the caller.
    """
    return max(values) - min(values) if len(values) >= 2 else None


def equalized_odds_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    sensitive: Sequence[int],
    num_classes: int,
    min_support: int = 1,
) -> Dict[str, float]:
    """The thesis fairness framework: EOpp and EOdd, one-vs-rest, macro-averaged.

    The task is 8-class and the sensitive attributes have 6 (skin tone), 3 (age)
    and 2 (sex) groups, so every criterion is applied one-versus-rest per
    diagnosis and then averaged over diagnoses. For class c and groups g, with
    TPR_g(c) = P(pred=c | true=c, g) and FPR_g(c) = P(pred=c | true!=c, g):

        dTPR(c) = max_g TPR_g(c) - min_g TPR_g(c)
        dFPR(c) = max_g FPR_g(c) - min_g FPR_g(c)

        EOpp = mean_c dTPR(c)
        EOdd = mean_c max( dTPR(c), dFPR(c) )

    EOpp is equality of opportunity: whether disease that is present is detected
    equally often across groups. EOdd takes the *worst* of the two error
    directions within each class before averaging, following the Fairlearn
    convention, so it reports the largest disparity a class actually exhibits
    rather than letting a small gap in one direction dilute a large one in the
    other. Both are gaps, so zero is parity and lower is better, and both are
    defined identically for 6, 3 and 2 groups -- one interpretation across all
    three attributes.

    Note the summation convention matters: max() is taken per class and then
    averaged, so EOdd cannot be reconstructed from macro-averaged dTPR and dFPR.
    It must be computed from predictions, which is why it is recomputed here
    rather than derived from stored summaries.

    dFPR_macro is returned as a diagnostic -- it explains which direction drives
    EOdd -- but it is not a headline metric. In an 8-class one-vs-rest
    decomposition most classes are rare, so every FPR sits near zero and its
    between-group range has little room to grow; it is not on a comparable
    scale with dTPR and must not be read against it. For the binary-attribute
    Eopp0/Eopp1/Eodd triple used by the FairPrune line of work, see
    fairprune_binary_metrics.
    """
    yt, yp, sg = np.asarray(y_true), np.asarray(y_pred), np.asarray(sensitive)
    d_tpr, per_class_odd, d_fpr = [], [], []
    n_classes_present = 0
    for c in range(num_classes):
        if not (yt == c).any():
            continue
        n_classes_present += 1
        tprs, fprs = _rates_by_group(yt, yp, sg, c, min_support)
        gt, gf = _gap(tprs), _gap(fprs)
        # A class contributes to EOpp only when at least two groups have a
        # measurable TPR, and to EOdd only when at least one of the two
        # directions is measurable. Unmeasurable classes are skipped, never
        # counted as zero.
        if gt is not None:
            d_tpr.append(gt)

        if gf is not None:
            d_fpr.append(gf)

        #EOdd only when both TPR and FPR disparities are measurable.
        if gt is not None and gf is not None:
            per_class_odd.append(max(gt, gf))
    return {
        "EOpp": float(np.mean(d_tpr)) if d_tpr else float("nan"),
        "EOdd": float(np.mean(per_class_odd)) if per_class_odd else float("nan"),
        "dFPR_macro": float(np.mean(d_fpr)) if d_fpr else float("nan"),
        # How much of the class set each average actually rests on. A macro
        # figure computed over two of eight classes is not comparable with one
        # computed over eight, and this makes that visible instead of implicit.
        "EOpp_classes": float(len(d_tpr)),
        "EOdd_classes": float(len(per_class_odd)),
        "classes_present": float(n_classes_present),
    }


def per_class_table(y_true: Sequence[int], y_pred: Sequence[int],
                    num_classes: int) -> List[Dict[str, float]]:
    """One-versus-rest confusion counts and rates, one row per class.

    An undefined rate is NaN, never zero. A class with no positives has no
    measured recall, and writing 0 there would assert that the model was asked
    and always failed, which is a different claim from not having been asked.
    Callers that need a fixed macro denominator impose it in macro_from_table,
    where the substitution is explicit and recorded.
    """
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    nan = float("nan")
    rows: List[Dict[str, float]] = []
    for c in range(num_classes):
        counts = confusion_counts(yt, yp, c)
        tp, tn, fp, fn = counts["tp"], counts["tn"], counts["fp"], counts["fn"]
        tpr = tp / (tp + fn) if tp + fn else nan
        fpr = fp / (fp + tn) if fp + tn else nan
        precision = tp / (tp + fp) if tp + fp else nan
        if tp + fn and tp + fp and precision + tpr > 0:
            f1 = 2 * precision * tpr / (precision + tpr)
        else:
            f1 = nan
        rows.append({
            "class_index": c,
            "n_positive": int(tp + fn), "n_negative": int(fp + tn),
            "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn),
            "tpr": float(tpr), "fpr": float(fpr),
            "precision": float(precision), "f1": float(f1),
        })
    return rows


def macro_from_table(rows: Sequence[Dict[str, float]], num_classes: int,
                     zero_division: float = 0.0) -> Dict[str, float]:
    """Macro averages over a denominator fixed at num_classes.

    Every class counts, including ones absent from this subgroup: an undefined
    per-class value becomes ``zero_division``. Fixing the denominator is what
    makes two subgroups comparable, since letting each average over only the
    classes it happens to contain would compare different quantities. The count
    of classes that actually had positives is returned alongside so the weight
    of the substitution stays visible.
    """
    out: Dict[str, float] = {}
    for key, name in (("precision", "macro_precision"), ("tpr", "macro_recall"),
                      ("f1", "macro_f1")):
        total = sum(zero_division if math.isnan(r[key]) else r[key] for r in rows)
        out[name] = float(total / num_classes) if num_classes else float("nan")
    # Balanced accuracy is macro recall; named separately because both appear.
    out["balanced_accuracy"] = out["macro_recall"]
    out["classes_with_positives"] = int(sum(1 for r in rows if r["n_positive"] > 0))
    return out


def micro_from_table(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Pool TP/FP/FN across classes first, then take one precision/recall/F1.

    For single-label multiclass -- one true class and one predicted class per
    sample, which is what per_class_table's one-vs-rest counts are built from
    -- this is a fixed identity, not a coincidence of this dataset: every
    correct prediction is a TP for its class and nothing else, and every
    mistake is exactly one FP (for the predicted class) and one FN (for the
    true class), so sum(TP) = sum(TP+FP) = sum(TP+FN) = the number of correct
    predictions and the total sample count respectively. Micro-precision,
    micro-recall and micro-F1 therefore all equal plain accuracy here. It is
    still computed and reported by that name, both because callers expect the
    three conventional averages side by side and because the identity is the
    kind of thing worth being able to see confirmed rather than assumed.
    """
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    if math.isnan(precision) or math.isnan(recall):
        # Undefined at the precision/recall level: no predictions or no true
        # instances at all in this subset (tp+fp==0 or tp+fn==0, i.e. n==0).
        f1 = float("nan")
    elif precision + recall == 0:
        # precision and recall are both well-defined and both exactly zero --
        # every prediction in this subset was wrong (tp==0, n>0) -- not an
        # undefined 0/0, and the harmonic-mean formula's own 0/0 here must not
        # be mistaken for that. F1 = 0 here is what keeps micro_f1 == accuracy
        # an identity without exception, including at accuracy == 0.
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"micro_precision": precision, "micro_recall": recall, "micro_f1": f1}


def weighted_from_table(rows: Sequence[Dict[str, float]],
                        zero_division: float = 0.0) -> Dict[str, float]:
    """Per-class precision/recall/F1 weighted by each class's true support.

    Unlike macro_from_table, an absent class contributes weight zero rather
    than being padded to zero_division and averaged in anyway, since there is
    nothing to weight it by; the denominator is the support actually present,
    so this is undefined (NaN) only when the subset has no labelled examples
    at all. weighted_recall is support-weighted mean recall, which reduces to
    (sum of per-class TP) / (total support) = overall accuracy -- a second
    fixed identity, distinct from micro_from_table's, worth naming so it is
    recognised rather than mistaken for a computed coincidence.
    """
    total = sum(r["n_positive"] for r in rows)
    if total == 0:
        return {"weighted_precision": float("nan"), "weighted_recall": float("nan"),
                "weighted_f1": float("nan")}
    out: Dict[str, float] = {}
    for key, name in (("precision", "weighted_precision"), ("tpr", "weighted_recall"),
                      ("f1", "weighted_f1")):
        weighted_sum = sum((zero_division if math.isnan(r[key]) else r[key]) * r["n_positive"]
                           for r in rows)
        out[name] = float(weighted_sum / total)
    return out


SEX_AVERAGED_KEYS = (
    "macro_precision", "macro_recall", "macro_f1",
    "micro_precision", "micro_recall", "micro_f1",
    "weighted_precision", "weighted_recall", "weighted_f1",
)


def average_across_sex_groups(per_sex: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Female and male computed independently (each group's own per_class_table
    -> macro/micro/weighted_from_table), then a plain unweighted mean of the
    two -- not a mean weighted by how many images each group has.

    That distinction is the entire point of grouping first: weighting by
    group size would pull the result back towards the pooled, sex-blind
    number this exists to be checked against, in proportion to whichever
    group happens to be larger. A class with zero predicted or true instances
    inside one sex group already reads as zero_division in that group's own
    macro/weighted figures (wherever the caller built per_sex from), so a
    plain mean of two group numbers is well-defined here without a separate
    missing-data case. Shared by the one-off test report and the per-epoch
    validation monitoring, so the two never drift
    into computing "sex-averaged" two different ways.
    """
    return {key: float(np.mean([per_sex["female"][key], per_sex["male"][key]]))
            for key in SEX_AVERAGED_KEYS}


def branch_metrics(y_true: np.ndarray, pred: np.ndarray, num_classes: int,
                   zero_division: float = 0.0) -> Dict[str, float]:
    """The standard bundle this project reports for one branch's hard
    predictions: accuracy, balanced accuracy (macro recall), macro/micro/
    weighted precision-recall-F1. Shared by scripts/eval_cnn_vig_hybrid_sex_
    fairness.py and evaluate_cnn_vig_hybrid_test.py so the two never compute
    "the same" number two different ways. micro_f1 equals accuracy exactly
    for single-label multiclass (pooling TP/FP/FN across classes makes
    micro-precision == micro-recall == accuracy) -- returned under its own
    name anyway rather than left implicit, for a caller that asked for it
    specifically.
    """
    rows = per_class_table(y_true, pred, num_classes)
    macro = macro_from_table(rows, num_classes, zero_division)
    micro = micro_from_table(rows)
    weighted = weighted_from_table(rows, zero_division)
    return {"n": int(len(y_true)),
           "accuracy": float((pred == y_true).mean()) if len(y_true) else float("nan"),
           "balanced_accuracy": macro["balanced_accuracy"],
           "macro_precision": macro["macro_precision"], "macro_recall": macro["macro_recall"],
           "macro_f1": macro["macro_f1"],
           "micro_precision": micro["micro_precision"], "micro_recall": micro["micro_recall"],
           "micro_f1": micro["micro_f1"],
           "weighted_precision": weighted["weighted_precision"], "weighted_recall": weighted["weighted_recall"],
           "weighted_f1": weighted["weighted_f1"],
           "classes_with_positives": macro["classes_with_positives"]}


def merged_branch_metrics(y_true: np.ndarray, logits: np.ndarray, index_remap: np.ndarray,
                          num_merged: int, zero_division: float = 0.0):
    """branch_metrics(), but in the merged (e.g. seven-class AK+SCC->AKIEC)
    label space, computed CORRECTLY: softmax the native logits, sum
    probability mass into each merged class, THEN arg-max
    (merge_predicted_probabilities) -- never by relabelling the native
    arg-max winner, which looks equivalent but systematically undercounts a
    merged class whenever its probability mass is split across more than one
    native class without any single one of them beating the true native
    winner (see merge_predicted_probabilities's own docstring for the worked
    example and why the resulting bias is one-directional).

    Returns (metrics, y_pred_merged, y_true_merged) -- the merged hard
    predictions and labels are also handed back since a caller almost always
    needs them again (per-sex breakdowns, fairness), and recomputing them
    a second time risks the two computations silently drifting apart.
    """
    probs = F.softmax(torch.from_numpy(logits), dim=-1).numpy()
    y_pred_merged = merge_predicted_probabilities(probs, index_remap, num_merged)
    y_true_merged = index_remap[y_true]
    grouping = np.zeros((probs.shape[1], num_merged), dtype=probs.dtype)
    grouping[np.arange(probs.shape[1]), index_remap] = 1.0
    merged_probs = probs @ grouping
    metrics = branch_metrics(y_true_merged, y_pred_merged, num_merged, zero_division)
    metrics["macro_auroc"] = macro_auroc(y_true_merged, merged_probs, num_merged)
    return metrics, y_pred_merged, y_true_merged


def binary_group_fairness(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    sensitive: Sequence[int],
    num_classes: int,
    group_a: int,
    group_b: int,
    min_support: int = 1,
) -> Dict[str, float]:
    """Equal-opportunity family for one binary attribute, in the literature form.

    For each class c, with rates computed one-versus-rest within each group:

        EOpp1   = (1/C) * sum_c | TPR_c^a - TPR_c^b |
        EOpp0   = (1/C) * sum_c | TNR_c^a - TNR_c^b |   ( = | FPR gap |, since TNR = 1 - FPR )
        EOdd    = (1/C) * sum_c | (TPR_c^a - TPR_c^b) + (FPR_c^a - FPR_c^b) |

    EOdd is the absolute value of the SIGNED sum, not the sum of absolute
    values. The distinction matters: where the two gaps point in opposite
    directions they partly cancel, and |dTPR| + |dFPR| is always at least
    |dTPR + dFPR|. fairprune_binary_metrics below reports the sum-of-absolutes
    variant and is kept separate for that reason.

    A class contributes only when both groups have enough support to estimate
    the rate; classes that do not are skipped rather than counted as zero, and
    the number that contributed is returned so the average is never quoted
    without it.
    """
    yt, yp, sg = np.asarray(y_true), np.asarray(y_pred), np.asarray(sensitive)
    eopp1, eopp0, eodd, used = [], [], [], []
    for c in range(num_classes):
        rates = {}
        for g in (group_a, group_b):
            in_g = sg == g
            pos, neg = in_g & (yt == c), in_g & (yt != c)
            if int(pos.sum()) < min_support or int(neg.sum()) < min_support:
                rates = None
                break
            rates[g] = (float((yp[pos] == c).mean()), float((yp[neg] == c).mean()))
        if rates is None:
            continue
        (tpr_a, fpr_a), (tpr_b, fpr_b) = rates[group_a], rates[group_b]
        d_tpr, d_fpr = tpr_a - tpr_b, fpr_a - fpr_b
        eopp1.append(abs(d_tpr))
        # |TNR_a - TNR_b| = |(1 - FPR_a) - (1 - FPR_b)| = |FPR_a - FPR_b|
        eopp0.append(abs(d_fpr))
        eodd.append(abs(d_tpr + d_fpr))
        used.append(c)
    n = len(used)
    return {
        "EOpp1": float(np.mean(eopp1)) if n else float("nan"),
        "EOpp0": float(np.mean(eopp0)) if n else float("nan"),
        "EOdd": float(np.mean(eodd)) if n else float("nan"),
        "classes_used": n,
        "classes_total": num_classes,
    }


def fairprune_binary_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    sensitive: Sequence[int],
    num_classes: int,
    min_support: int = 1,
) -> Dict[str, float]:
    """DEPRECATED. Use binary_group_fairness for anything reported.

    Its Eodd is |dTPR| + |dFPR|, the sum of the two absolute gaps. The FairPrune
    line of work defines the per-class quantity as |dTPR + dFPR|, the absolute
    value of the signed sum, which binary_group_fairness implements. The two
    coincide only when the two gaps share a sign, and this one is otherwise
    strictly larger, so reporting it beside published FairPrune-style figures
    overstates the disparity. Eopp0 and Eopp1 agree between the two functions.

    Kept because earlier result files carry the fp_* columns and would not be
    readable without it; no table in this work should use it.

    Intended for a binary attribute (sex). Applying it to the six skin-tone
    groups would put a max-min range over six groups next to published figures
    computed over two, which is not the same statistic; keep the two frameworks
    separate and label this one explicitly as the compatibility view.
    """
    yt, yp, sg = np.asarray(y_true), np.asarray(y_pred), np.asarray(sensitive)
    eopp1, eopp0, both = [], [], []
    for c in range(num_classes):
        if not (yt == c).any():
            continue
        tprs, fprs = _rates_by_group(yt, yp, sg, c, min_support)
        gt, gf = _gap(tprs), _gap(fprs)
        if gt is not None:
            eopp1.append(gt)
        if gf is not None:
            eopp0.append(gf)
        if gt is not None and gf is not None:
            both.append(gt + gf)
    return {
        "fp_Eopp0": float(np.mean(eopp0)) if eopp0 else float("nan"),
        "fp_Eopp1": float(np.mean(eopp1)) if eopp1 else float("nan"),
        "fp_Eodd": float(np.mean(both)) if both else float("nan"),
    }


def worst_group_accuracy(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    sensitive: Sequence[int],
) -> float:
    """Accuracy of the worst-served group. Higher is better, unlike the gaps."""
    groups = subgroup_metrics(y_true, y_pred, sensitive)
    accuracies = [m["accuracy"] for m in groups.values()]
    return float(min(accuracies)) if accuracies else 0.0


def fairness_summary(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    sensitive: Sequence[int],
    num_classes: int,
    exclude_groups: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    """One-shot group-fairness summary for a multi-class prediction batch.

    Returns the thesis framework:

        EOpp, EOdd            gaps -- lower is better, 0 is parity
        PQD, worst_group_acc  levels -- higher is better, PQD = 1 is parity

    plus dFPR_macro as a diagnostic. Samples whose group could not be measured
    are dropped first: that bucket is a failed measurement, not a group, and
    letting it in would allow the number of measurement failures to move the
    reported gaps.
    """
    y_true, y_pred, sensitive = drop_unmeasured_groups(y_true, y_pred, sensitive, exclude_groups)
    summary = equalized_odds_metrics(y_true, y_pred, sensitive, num_classes)
    summary["PQD"] = calc_PQD(y_true, y_pred, sensitive)
    summary["worst_group_acc"] = worst_group_accuracy(y_true, y_pred, sensitive)
    return summary


def conformal_quantile(nonconformity: torch.Tensor, alpha: float = 0.05) -> torch.Tensor:
    n = nonconformity.numel()
    if n == 0:
        raise ValueError("Calibration nonconformity scores cannot be empty.")
    rank = min(math.ceil((n + 1) * (1.0 - alpha)), n)
    sorted_scores = torch.sort(nonconformity.flatten()).values
    return sorted_scores[rank - 1]


def calibrate_conformal_threshold(
    validation_probs: torch.Tensor,
    validation_labels: torch.Tensor,
    alpha: float = 0.05,
) -> torch.Tensor:
    """Marginal calibration: one qhat pooled across all calibration samples.

    Only gives the marginal guarantee P(y in C(x)) >= 1-alpha, averaged over
    the whole calibration population. That average can hide group-level
    failure -- a predictor that over-covers one skin-tone group and
    under-covers another satisfies this exactly as well as one that treats
    every group identically. For a fairness study, prefer
    calibrate_conformal_thresholds_by_group below, which gives the
    group-conditional guarantee P(y in C(x) | group=g) >= 1-alpha for every g.
    Kept for comparison/ablation against the group-conditional version.
    """
    true_probs = validation_probs[torch.arange(validation_probs.size(0)), validation_labels.long()]
    scores = 1.0 - true_probs
    return conformal_quantile(scores, alpha)


# Mondrian / group-conditional calibration needs at least this many calibration
# samples in a group before its own qhat is trustworthy (mirrors the n<20
# "too few samples" guards used elsewhere in this project, e.g.
# diagnose_mask_bias_propagation.py::report_subset). Below this, the group
# falls back to the pooled marginal qhat rather than a rank computed from too
# few nonconformity scores.
MIN_GROUP_CALIBRATION_SIZE = 20


def calibrate_conformal_thresholds_by_group(
    validation_probs: torch.Tensor,
    validation_labels: torch.Tensor,
    validation_groups: torch.Tensor,
    alpha: float = 0.05,
    min_group_size: int = MIN_GROUP_CALIBRATION_SIZE,
) -> Dict[int, torch.Tensor]:
    """Mondrian conformal calibration: one qhat per sensitive group, computed
    only from that group's own calibration samples. This is what actually
    supports a claim of equalized coverage across skin-tone groups -- the
    marginal qhat from calibrate_conformal_threshold does not, since it can be
    satisfied by a predictor whose per-group coverage varies arbitrarily as
    long as the (sample-size-weighted) average lands at 1-alpha.

    Groups with fewer than `min_group_size` calibration samples fall back to
    the pooled marginal qhat instead of computing their own rank from too few
    nonconformity scores (an unstable, high-variance quantile estimate that
    would undermine the very guarantee this function exists to provide).
    """
    true_probs = validation_probs[torch.arange(validation_probs.size(0)), validation_labels.long()]
    scores = 1.0 - true_probs
    marginal_qhat = conformal_quantile(scores, alpha)

    thresholds: Dict[int, torch.Tensor] = {}
    for group in torch.unique(validation_groups).tolist():
        group_mask = validation_groups == group
        group_scores = scores[group_mask]
        if group_scores.numel() < min_group_size:
            thresholds[int(group)] = marginal_qhat
        else:
            thresholds[int(group)] = conformal_quantile(group_scores, alpha)
    return thresholds


def qhat_per_sample(group_qhats: Dict[int, torch.Tensor], groups: torch.Tensor) -> torch.Tensor:
    """Expand a {group: qhat} mapping into a per-sample qhat tensor aligned
    with `groups`, for use as the `qhat` argument to prediction_sets."""
    return torch.stack([group_qhats[int(group)] for group in groups.tolist()])


def prediction_sets(test_probs: torch.Tensor, qhat) -> List[List[int]]:
    """qhat may be a scalar (marginal calibration, applied to every row) or a
    tensor of shape (num_test_samples,) giving each sample its own
    group-specific threshold (from qhat_per_sample), applied per-row."""
    qhat_tensor = torch.as_tensor(qhat, dtype=test_probs.dtype, device=test_probs.device)
    threshold = 1.0 - (qhat_tensor if qhat_tensor.dim() > 0 else qhat_tensor.expand(test_probs.size(0)))
    included = test_probs >= threshold.unsqueeze(-1)
    sets: List[List[int]] = []
    for row_idx in range(included.size(0)):
        labels = torch.where(included[row_idx])[0].detach().cpu().tolist()
        if not labels:
            labels = [int(torch.argmax(test_probs[row_idx]).item())]
        sets.append([int(label) for label in labels])
    return sets


def conformal_coverage(pred_sets: Sequence[Sequence[int]], y_true: Sequence[int]) -> float:
    hits = [int(label in set_) for label, set_ in zip(y_true, pred_sets)]
    return float(np.mean(hits)) if hits else 0.0


def conformal_coverage_by_group(
    pred_sets: Sequence[Sequence[int]],
    y_true: Sequence[int],
    groups: Sequence[int],
) -> Dict[int, Dict[str, float]]:
    """Per-group coverage and mean prediction-set size -- the actual evidence
    for (or against) an "equalized coverage across skin tone" claim. Report
    this alongside the overall conformal_coverage number, never instead of it:
    a good marginal number with bad group numbers is exactly the failure mode
    group-conditional calibration exists to catch."""
    groups_arr = np.asarray(groups)
    y_true_arr = np.asarray(y_true)
    report: Dict[int, Dict[str, float]] = {}
    for group in sorted(np.unique(groups_arr).tolist()):
        mask = groups_arr == group
        group_sets = [pred_sets[i] for i in np.where(mask)[0]]
        group_labels = y_true_arr[mask]
        report[int(group)] = {
            "n": int(mask.sum()),
            "coverage": conformal_coverage(group_sets, group_labels),
            "mean_set_size": float(np.mean([len(s) for s in group_sets])) if group_sets else 0.0,
        }
    return report


def evaluate_predictions(
    y_true: Sequence[int],
    probs: torch.Tensor,
    sensitive: Sequence[int],
    num_classes: Optional[int] = None,
    exclude_groups: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    y_pred = probs.argmax(dim=-1).detach().cpu().numpy()
    metrics = classification_metrics(y_true, y_pred)
    if num_classes is None:
        num_classes = int(probs.shape[-1])
    fairness = fairness_summary(y_true, y_pred, sensitive, num_classes, exclude_groups)
    return {
        "overall": metrics,
        "subgroups": subgroup_metrics(y_true, y_pred, sensitive),
        "fairness": fairness,
    }


def load_prediction_csv(path: str) -> Dict[str, object]:
    frame = pd.read_csv(path)
    prob_cols = [col for col in frame.columns if col.startswith("prob_")]
    if not prob_cols:
        raise ValueError("Prediction CSV must contain probability columns named prob_0, prob_1, ...")
    probs = torch.tensor(frame[prob_cols].to_numpy(dtype=np.float32))
    if not torch.allclose(probs.sum(dim=1), torch.ones(probs.size(0)), atol=1e-3):
        probs = F.softmax(probs, dim=-1)
    return {
        "frame": frame,
        "probs": probs,
        "y_true": frame["y_true"].astype(int).to_numpy(),
        "sensitive": frame["sensitive"].astype(int).to_numpy(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate metrics, fairness and conformal uncertainty.")
    parser.add_argument("--test-predictions", required=True, help="CSV with y_true,sensitive,prob_* columns.")
    parser.add_argument("--calibration-predictions", default=None, help="Optional CSV for conformal calibration.")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--positive-label", type=int, default=1)
    parser.add_argument("--output-csv", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    test = load_prediction_csv(args.test_predictions)
    report = evaluate_predictions(
        test["y_true"],
        test["probs"],
        test["sensitive"],
        positive_label=args.positive_label,
    )
    print(report)

    if args.calibration_predictions:
        calibration = load_prediction_csv(args.calibration_predictions)
        calibration_labels = torch.tensor(calibration["y_true"], dtype=torch.long)
        calibration_groups = torch.tensor(calibration["sensitive"], dtype=torch.long)
        test_groups = torch.tensor(test["sensitive"], dtype=torch.long)

        # Marginal calibration (one pooled qhat): reported for comparison only.
        # This is the guarantee "coverage >= 1-alpha on average over the whole
        # test set", which a predictor with badly unequal per-group coverage
        # can still satisfy -- see calibrate_conformal_threshold's docstring.
        marginal_qhat = calibrate_conformal_threshold(calibration["probs"], calibration_labels, alpha=args.alpha)
        marginal_sets = prediction_sets(test["probs"], marginal_qhat)
        marginal_coverage = conformal_coverage(marginal_sets, test["y_true"])
        print({
            "calibration": "marginal (pooled, one qhat for all groups)",
            "qhat": float(marginal_qhat),
            "overall_coverage": marginal_coverage,
            "mean_set_size": float(np.mean([len(s) for s in marginal_sets])),
            "coverage_by_group": conformal_coverage_by_group(marginal_sets, test["y_true"], test["sensitive"]),
        })

        # Group-conditional (Mondrian) calibration: the guarantee this project
        # actually needs for a group-fairness claim -- coverage >= 1-alpha
        # *within every group*, not just on average. See
        # calibrate_conformal_thresholds_by_group's docstring.
        group_qhats = calibrate_conformal_thresholds_by_group(
            calibration["probs"], calibration_labels, calibration_groups, alpha=args.alpha,
        )
        per_sample_qhat = qhat_per_sample(group_qhats, test_groups)
        group_pred_sets = prediction_sets(test["probs"], per_sample_qhat)
        group_coverage = conformal_coverage(group_pred_sets, test["y_true"])
        print({
            "calibration": "group-conditional (Mondrian, one qhat per skin-tone group)",
            "qhat_by_group": {g: float(q) for g, q in group_qhats.items()},
            "overall_coverage": group_coverage,
            "mean_set_size": float(np.mean([len(s) for s in group_pred_sets])),
            "coverage_by_group": conformal_coverage_by_group(group_pred_sets, test["y_true"], test["sensitive"]),
        })

        if args.output_csv:
            frame = test["frame"].copy()
            frame["prediction_set_marginal"] = [";".join(map(str, labels)) for labels in marginal_sets]
            frame["prediction_set_group_conditional"] = [";".join(map(str, labels)) for labels in group_pred_sets]
            frame.to_csv(args.output_csv, index=False)

# ---------------------------------------------------------------------------
# Checkpoint / split helpers (shared by the CNN+ViG hybrid evaluation scripts)
# ---------------------------------------------------------------------------

def resolve_sex_indices(sex_to_index: Dict[str, int], female: str, male: str,
                        unknown: str) -> Dict[str, Optional[int]]:
    """Map the three sex names onto their trained codes, refusing to guess."""
    available = sorted(sex_to_index)
    missing = [name for name in (female, male) if name not in sex_to_index]
    if missing:
        raise ValueError(
            f"sex group(s) {missing} absent from the checkpoint's sex_to_index. "
            f"Available: {available}. Pass --female-name/--male-name to match."
        )
    return {"female": int(sex_to_index[female]), "male": int(sex_to_index[male]),
            "unknown": sex_to_index.get(unknown)}


def assert_test_split_unseen(ckpt: dict, test_csv: str) -> None:
    """Refuse a test CSV that the run trained or selected on.

    Cheap, and the failure it catches -- pointing --test-csv at val.csv -- looks
    like an unusually good result rather than like a mistake.
    """
    train_cfg = ckpt.get("train_config") or {}
    test_path = Path(test_csv).resolve()
    for key in ("train_csv", "val_csv"):
        used = train_cfg.get(key)
        if used and Path(used).resolve() == test_path:
            raise ValueError(
                f"--test-csv is the same file as the run's {key} ({used}). "
                "This split was used for fitting or model selection."
            )


if __name__ == "__main__":
    main()
