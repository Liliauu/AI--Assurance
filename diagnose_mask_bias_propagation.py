"""
Test whether mask quality propagates demographic (skin-tone) bias into the ViG
graph representation, by comparing a single trained model's predictions either
side of the QC boundary (`mask_available`).

Comparing a single model with itself avoids attributing to the mask pathway a
difference that is really model-to-model variation. It introduces a different
problem, however, which this script is built around: `mask_available` is
correlated with skin tone -- that correlation is the finding the study starts
from -- so the two halves contain different mixes of tone groups. EOpp, EOdd, PQD
and SNNL are all between-group statistics whose values depend on that mix
(SNNL's baseline is literally the group distribution's entropy; max-min gaps are
upward-biased when groups are small; min/max ratios are downward-biased). A raw
cross-half difference therefore confounds "the model behaves differently"
with "the groups are composed differently".

Three reports are produced, in order of how safely they can be read:

1. `group_composition` -- how each tone group divides across the boundary, plus
   each half's group entropy, which quantifies the SNNL baseline shift expected
   from composition alone.

2. `report_within_group` -- accuracy with a real mask minus accuracy without,
   computed separately WITHIN each tone group. Group composition cannot confound
   a comparison made inside a single group, so this is the confound-free
   measurement. The quantity of interest is the spread of that delta across
   groups: constant means the mask matters equally everywhere, varying means the
   mask pathway is not demographically neutral. Compare the spread against the
   same table from a mask_mode="none" checkpoint, whose region block is zero in
   both halves and whose delta therefore reflects sample difficulty alone.

3. `report_subset` -- the original cross-half fairness and SNNL comparison,
   retained for completeness and reported with its caveat attached. Overall
   accuracy is printed alongside, since ratio and range statistics can both move
   in the "fair" direction simply because a model has degraded uniformly.

Needs a trained checkpoint (format_version 2, as written by
train_prune.py::build_checkpoint).

Note that only mask_mode="none" and "hard_qc" admit this split at all: "raw" and
"soft" set ignore_mask_qc=True, so a mask loads for essentially every image and
the mask_available=0 half is empty.

Usage:
    python diagnose_mask_bias_propagation.py \\
        --checkpoint outputs/checkpoints/mask_mode_hard_qc_seed42/best.pt \\
        --csv data/processed/isic2019/split_v4_full/test.csv \\
        --image-dir $IMAGE_DIR \\
        --mask-col mask_path
"""
from __future__ import annotations

import argparse
from typing import Dict

import torch

from data_loader import (DataConfig, SkinLesionDataset, make_dataloader,
                         restore_clinical_encoder)
from evaluate_uq import fairness_summary
from graph_builder import GraphBuildConfig, GraphBuilder
from models.vig_encoder import ViGConfig, ViGEncoder
from train_prune import channel_snnl_scores, graph_from_batch, move_batch, resolve_snnl_temperature


def load_checkpoint_objects(checkpoint_path: str, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device)

    graph_builder = GraphBuilder(GraphBuildConfig(**ckpt["graph_config"]))
    graph_builder.load_state_dict(ckpt["graph_builder"])
    graph_builder.to(device).eval()

    model = ViGEncoder(ViGConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    return ckpt, graph_builder, model


def build_eval_dataset(ckpt: Dict, csv_path: str, image_dir: str, mask_col: str, img_size: int) -> SkinLesionDataset:
    base_cfg = ckpt["data_config"]
    data_cfg = DataConfig(
        metadata_csv=csv_path,
        image_dir=image_dir,
        label_col=base_cfg.get("label_col", "label"),
        image_id_col=base_cfg.get("image_id_col", "image_id"),
        clinical_cols=tuple(base_cfg.get("clinical_cols", ())),
        sensitive_col=base_cfg.get("sensitive_col"),
        ita_col=base_cfg.get("ita_col"),
        age_col=base_cfg.get("age_col"),
        sex_col=base_cfg.get("sex_col"),
        mask_col=mask_col,
        mask_dir=base_cfg.get("mask_dir"),
        # Forwarded so a checkpoint trained with --mask-mode raw/soft (which need
        # ignore_mask_qc=True to see QC-failing masks) gets evaluated on the same
        # mask visibility it was trained with, instead of silently falling back to
        # DataConfig's ignore_mask_qc=False default. Old checkpoints without these
        # keys in data_config fall back to the same defaults as before.
        ignore_mask_qc=base_cfg.get("ignore_mask_qc", False),
        mask_quality_col=base_cfg.get("mask_quality_col", "mask_quality"),
        img_size=img_size,
        augment=False,
    )
    # The clinical encoder must be the one fitted on the training split, not a
    # fresh one fitted on this CSV. Refitting either changes the feature width
    # (raising) or silently reorders the one-hot slots (not raising), and a
    # representation analysis run on a different input encoding than the model
    # was trained with measures nothing about that model.
    encoder_state = ckpt.get("clinical_encoder")
    if encoder_state is None:
        raise ValueError(
            "checkpoint has no 'clinical_encoder' block (pre format_version 2). "
            "Re-train, or evaluate with a checkpoint that carries it: refitting the "
            "encoder here would not reproduce the model's input encoding.")
    encoder = restore_clinical_encoder(encoder_state)
    expected = ckpt["graph_config"].get("clinical_dim")
    if expected is not None and expected != encoder.output_dim:
        raise ValueError(f"clinical_dim mismatch: graph built with {expected}, "
                         f"restored encoder gives {encoder.output_dim}")

    dataset = SkinLesionDataset(
        data_cfg,
        label_to_index=ckpt["label_to_index"],
        sensitive_to_index=ckpt["sensitive_to_index"],
        clinical_encoder=encoder,
    )
    if dataset.clinical_dim != encoder.output_dim:
        raise ValueError(f"clinical_dim drifted after dataset build: "
                         f"{dataset.clinical_dim} != {encoder.output_dim}")
    dataset.mask_qc_summary()
    if len(dataset) == 0:
        raise ValueError(f"{csv_path} contains no samples.")
    return dataset


@torch.no_grad()
def collect(graph_builder: GraphBuilder, model: ViGEncoder, loader, device: torch.device) -> Dict[str, torch.Tensor]:
    embeddings, sensitive, mask_available, y_true, y_pred = [], [], [], [], []
    for batch in loader:
        batch = move_batch(batch, device)
        graph = graph_from_batch(graph_builder, batch)
        output = model(graph)
        # Representation analysis probes what the decision is made from, so it
        # uses the concatenated mean+max vector the head actually receives.
        embeddings.append(output["classifier_embedding"].detach().cpu())
        sensitive.append(batch["sensitive"].detach().cpu())
        mask_available.append(batch["mask_available"].detach().cpu())
        y_true.append(batch["label"].detach().cpu())
        y_pred.append(output["logits"].argmax(dim=-1).detach().cpu())
    return {
        "embedding": torch.cat(embeddings),
        "sensitive": torch.cat(sensitive),
        "mask_available": torch.cat(mask_available).bool(),
        "y_true": torch.cat(y_true),
        "y_pred": torch.cat(y_pred),
    }


def group_composition(data: Dict[str, torch.Tensor], index_to_sensitive: Dict[int, str]) -> None:
    """Print how each skin-tone group is split across the mask_available boundary.

    This table is the reason the cross-half comparison in report_subset must be
    read with care: mask_available is correlated with skin tone (that is the
    Level-1 finding), so the two halves do not contain the same mix of groups,
    and every between-group statistic -- EOpp, EOdd, PQD, SNNL -- has a baseline
    that depends on that mix.
    """
    avail = data["mask_available"]
    sensitive = data["sensitive"]
    print("\n--- skin-tone composition of each half ---")
    print(f"  {'group':<16}{'avail=1':>9}{'avail=0':>9}{'pass rate':>11}")
    entropies = {}
    for half_name, keep in (("avail=1", avail), ("avail=0", ~avail)):
        counts = torch.bincount(sensitive[keep], minlength=len(index_to_sensitive)).float()
        proportions = counts[counts > 0] / counts.sum()
        entropies[half_name] = float(-(proportions * proportions.log()).sum())
    for index in sorted(index_to_sensitive):
        name = index_to_sensitive[index]
        n_true = int(((sensitive == index) & avail).sum())
        n_false = int(((sensitive == index) & ~avail).sum())
        total = n_true + n_false
        rate = f"{n_true / total:.3f}" if total else "--"
        print(f"  {name:<16}{n_true:>9}{n_false:>9}{rate:>11}")
    print(f"  {'group entropy H':<16}{entropies['avail=1']:>9.4f}{entropies['avail=0']:>9.4f}")
    print(f"  A difference in H alone shifts SNNL by that amount with no change in "
          f"clustering: expected shift {entropies['avail=0'] - entropies['avail=1']:+.4f}")


def _accuracy_with_se(y_true: torch.Tensor, y_pred: torch.Tensor):
    n = y_true.numel()
    if n == 0:
        return float("nan"), float("nan"), 0
    accuracy = float((y_true == y_pred).float().mean())
    standard_error = (accuracy * (1.0 - accuracy) / n) ** 0.5
    return accuracy, standard_error, n


def report_within_group(
    data: Dict[str, torch.Tensor],
    index_to_sensitive: Dict[int, str],
    min_group_size: int = 20,
) -> None:
    """Compare the two mask_available halves *within* each skin-tone group.

    The cross-half comparison in report_subset asks "which half is fairer",
    which is not answerable here: the halves differ in group composition, so
    every between-group statistic moves for reasons unrelated to the model.
    Restricting each comparison to a single group removes that confound
    entirely, and answers the question actually of interest -- whether losing
    the mask costs some groups more accuracy than others.

    Interpretation: a delta that is roughly constant across groups means the
    mask matters equally everywhere; a delta that varies across groups is the
    signature of a mask pathway that is not demographically neutral. Compare
    this spread against the same table computed for a mask_mode="none"
    checkpoint, where the region block is zero in both halves and any delta
    therefore reflects sample difficulty alone.
    """
    avail = data["mask_available"]
    sensitive = data["sensitive"]
    y_true, y_pred = data["y_true"], data["y_pred"]

    print("\n--- within-group accuracy across the QC boundary ---")
    print("  (delta = accuracy with a real mask minus accuracy without; "
          "+/- is the standard error of the difference)")
    print(f"  {'group':<16}{'acc avail=1':>14}{'acc avail=0':>14}{'delta':>18}")

    deltas = []
    for index in sorted(index_to_sensitive):
        name = index_to_sensitive[index]
        in_group = sensitive == index
        acc_t, se_t, n_t = _accuracy_with_se(y_true[in_group & avail], y_pred[in_group & avail])
        acc_f, se_f, n_f = _accuracy_with_se(y_true[in_group & ~avail], y_pred[in_group & ~avail])
        if n_t < min_group_size or n_f < min_group_size:
            print(f"  {name:<16}{'n=' + str(n_t):>14}{'n=' + str(n_f):>14}"
                  f"{'too few to compare':>18}")
            continue
        delta = acc_t - acc_f
        se_delta = (se_t ** 2 + se_f ** 2) ** 0.5
        deltas.append(delta)
        print(f"  {name:<16}{acc_t:>8.3f} (n={n_t:<4}){acc_f:>8.3f} (n={n_f:<4})"
              f"{delta:>+10.3f} +/- {se_delta:.3f}")

    if len(deltas) >= 2:
        spread = max(deltas) - min(deltas)
        mean_delta = sum(deltas) / len(deltas)
        print(f"  {'':<16}{'':>14}{'':>14}{'':>18}")
        print(f"  mean delta over comparable groups: {mean_delta:+.3f}")
        print(f"  spread (max-min) across groups:    {spread:.3f}   "
              f"<- this is the quantity to compare against the none baseline")
    else:
        print("  fewer than two groups have enough samples in both halves; "
              "no spread can be computed.")


def report_subset(
    name: str,
    data: Dict[str, torch.Tensor],
    keep: torch.Tensor,
    num_classes: int,
    snnl_temperature: float,
    exclude_groups=None,
) -> None:
    n = int(keep.sum())
    print(f"\n--- {name} (n={n}) ---")
    if n < 20:
        print("  too few samples to report anything meaningful, skipping.")
        return

    y_true = data["y_true"][keep]
    y_pred = data["y_pred"][keep]
    sensitive = data["sensitive"][keep]

    # Overall accuracy is not a between-group statistic, so unlike the fairness
    # gaps below it can be compared across halves without a composition caveat.
    # It also distinguishes a genuine fairness improvement from the artefact of a
    # model that has simply degraded uniformly: ratio and range statistics such as
    # gap statistics can look "better" simply because every group got worse together.
    accuracy, _, _ = _accuracy_with_se(y_true, y_pred)
    print(f"  overall accuracy: {accuracy:.3f}")

    if sensitive.unique().numel() < 2:
        print("  only one skin_tone group present in this subset -- fairness gap is undefined, skipping.")
    else:
        fairness = fairness_summary(
            y_true.tolist(), y_pred.tolist(), sensitive.tolist(), num_classes,
            exclude_groups=exclude_groups,
        )
        print(f"  outcome fairness: EOpp={fairness['EOpp']:.3f}  EOdd={fairness['EOdd']:.3f}  "
              f"PQD={fairness['PQD']:.3f}  (EOpp/EOdd are gaps, lower better; PQD a ratio, higher better)")

        scores = channel_snnl_scores(
            data["embedding"][keep],
            {"skin_tone": sensitive},
            {"skin_tone": 1.0},
            temperature=snnl_temperature,
        )
        print(f"  representation skin-tone clustering (SNNL): mean={scores.mean().item():.3f}  "
              f"min={scores.min().item():.3f}  (lower = representation clusters more strongly by skin_tone)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--csv", required=True, help="Val or test CSV to run the diagnostic on.")
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--mask-col", default="mask_path")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--snnl-temperature",
        default="auto",
        help="Temperature for the SNNL kernel. 'auto' (default) matches it to the median squared "
        "distance in this checkpoint's own graph embeddings; pass 10 to reproduce the previously "
        "hard-coded value for a sensitivity analysis. Resolved once over all samples and reused for "
        "both mask_available halves so their scores stay comparable.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt, graph_builder, model = load_checkpoint_objects(args.checkpoint, device)
    dataset = build_eval_dataset(ckpt, args.csv, args.image_dir, args.mask_col, args.img_size)
    loader = make_dataloader(dataset, args.batch_size, args.num_workers, fair_sampling=False, shuffle=False)

    data = collect(graph_builder, model, loader, device)
    num_classes = len(ckpt["label_to_index"])

    print(f"[diagnose_mask_bias_propagation] {len(data['y_true'])} samples total, "
          f"{int(data['mask_available'].sum())} with mask_available=True")

    # Resolve the SNNL temperature ONCE, on the full embedding, and reuse it for
    # every subset. Letting each half pick its own "auto" temperature would scale
    # the two halves' kernels differently and make their scores incomparable --
    # which would defeat the entire point of comparing them.
    snnl_temperature = resolve_snnl_temperature(data["embedding"], args.snnl_temperature)
    print(f"[diagnose_mask_bias_propagation] SNNL temperature: {snnl_temperature:.4f} "
          f"(from --snnl-temperature {args.snnl_temperature!r}, applied to every subset)")

    index_to_sensitive = {index: name for name, index in ckpt["sensitive_to_index"].items()}
    unknown_index = ckpt["sensitive_to_index"].get("unknown")
    exclude_groups = [unknown_index] if unknown_index is not None else None
    if unknown_index is not None:
        print(f"[diagnose_mask_bias_propagation] excluding unmeasured 'unknown' group "
              f"(index {unknown_index}) from fairness metrics")

    # Printed first, because it determines how everything below may be read.
    group_composition(data, index_to_sensitive)

    # The confound-free comparison: within a single tone group the composition of
    # that group is identical on both sides of the boundary by construction.
    report_within_group(data, index_to_sensitive)

    print("\n" + "=" * 72)
    print("CROSS-HALF COMPARISON -- read against the composition table above.")
    print("EOpp, EOdd, PQD and SNNL are all between-group statistics whose baseline")
    print("depends on the mix of groups present. The two halves do not share that")
    print("mix, so a difference between them is NOT evidence about the model until")
    print("the composition difference has been accounted for.")
    print("=" * 72)
    report_subset("mask_available = True  (real mask-derived region features)", data, data["mask_available"], num_classes, snnl_temperature, exclude_groups)
    report_subset("mask_available = False (region features zeroed)", data, ~data["mask_available"], num_classes, snnl_temperature, exclude_groups)
    report_subset("all samples (for reference)", data, torch.ones_like(data["mask_available"]), num_classes, snnl_temperature, exclude_groups)


if __name__ == "__main__":
    main()
