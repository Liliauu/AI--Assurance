"""
Compute the full reporting metric suite for trained checkpoints, without
retraining.

train_prune.py records accuracy, balanced accuracy and macro-F1 during
training. A clinical classification result is normally also expected to report
AUROC, sensitivity and specificity, and the fairness analysis needs per-group
recall alongside the equalized-odds gaps. All of those are functions of the
stored predictions, so they are computed here from each checkpoint rather than
by rerunning training.

Reports, per checkpoint:
  utility   -- accuracy, balanced accuracy, macro-F1, macro AUROC (one-vs-rest),
               macro sensitivity, macro specificity
  fairness  -- EOpp, EOdd, PQD, worst-group accuracy for skin tone (primary),
               and for age group
               and sex (secondary), with the unmeasured "unknown" bucket
               excluded from every group comparison
  support   -- per-group recall and count, so a gap driven by one small group
               is visible rather than hidden inside a macro average

Usage:
    python evaluate_checkpoints.py --checkpoint-root outputs/checkpoints \\
        --pattern 'fov_*' --image-dir <images> --output outputs/final_metrics.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from typing import Optional

import numpy as np
import pandas as pd
import torch

from data_loader import (DataConfig, SkinLesionDataset, make_dataloader,
                         restore_clinical_encoder)
# macro_auroc lives in evaluate_uq so that scripts with no graph model can use
# it without importing graph_builder, models.vig_encoder and train_prune. It is
# re-exported here because existing call sites import it from this module.
from evaluate_uq import (drop_unmeasured_groups, fairness_summary, macro_auroc,
                         fairprune_binary_metrics, binary_group_fairness)
from graph_builder import GraphBuildConfig, GraphBuilder
from models.vig_encoder import ViGConfig, ViGEncoder
from train_prune import graph_from_batch, move_batch

SECONDARY_ATTRS = {"skin_tone": "sensitive", "age_group": "age_group", "sex": "sex_attr"}


def sensitivity_specificity(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int):
    """Macro sensitivity (recall) and specificity, one-vs-rest."""
    sens, spec = [], []
    for c in range(num_classes):
        positive = y_true == c
        if positive.sum() == 0:
            continue
        sens.append(float((y_pred[positive] == c).mean()))
        negative = ~positive
        if negative.sum():
            spec.append(float((y_pred[negative] != c).mean()))
    return (float(np.mean(sens)) if sens else float("nan"),
            float(np.mean(spec)) if spec else float("nan"))


def resolve_test_csv(ckpt: dict, explicit: Optional[str], checkpoint_path: Path) -> tuple[str, str]:
    """Decide which CSV a checkpoint is evaluated on, in order of authority.

        1. --test-csv on the command line      -- an explicit instruction
        2. train_config["test_csv"]            -- what the run itself used
        3. test.csv beside the training CSV    -- a convention, not a record

    Guessing from the training path is only correct while the split directory
    happens to be laid out as train/val/test.csv. A run pointed at, say,
    split_v5/test_final.csv would be silently evaluated on the wrong file and
    nothing in the output would say so, which is why the recorded value is
    preferred and the resolution is reported.

    Returns (path, source) so the caller can print where it came from.
    """
    if explicit:
        return explicit, "--test-csv"
    recorded = (ckpt.get("train_config") or {}).get("test_csv")
    if recorded:
        return str(recorded), "checkpoint train_config"
    train_csv = ckpt["data_config"]["metadata_csv"]
    return str(Path(train_csv).parent / "test.csv"), "sibling of the training CSV (fallback)"


@torch.no_grad()
def collect(checkpoint_path: Path, image_dir: str, batch_size: int, num_workers: int, device,
            test_csv_override: Optional[str] = None, return_logits: bool = False):
    # Load to CPU, not to the device. The checkpoint carries the optimiser state
    # as well as the weights -- for AdamW that is roughly twice the parameter
    # count again -- and none of it is needed here. Loading it straight to the
    # GPU is what put 30 GiB on the card across fifteen runs.
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt.pop("optimizer", None)
    ckpt.pop("aligner", None)

    graph_cfg_dict = ckpt["graph_config"]
    # Fields added by the refactor default to their legacy values in the
    # dataclass, so a checkpoint saved before them reconstructs with exactly the
    # behaviour it was trained under. Say so, rather than letting a legacy run
    # be silently compared against a post-fix one.
    legacy_markers = [k for k in ("knn_direction", "knn_feature_source", "visual_token_mode")
                      if k not in graph_cfg_dict]
    if legacy_markers:
        print(f"[evaluate_checkpoints] {checkpoint_path.parent.name}: pre-refactor checkpoint "
              f"(no {', '.join(legacy_markers)}); reconstructed with legacy defaults "
              f"(query->neighbour KNN over full node features, avg+max tokens). "
              f"Not comparable with post-refactor runs.")
    graph_builder = GraphBuilder(GraphBuildConfig(**graph_cfg_dict))
    graph_builder.load_state_dict(ckpt["graph_builder"])
    graph_builder = graph_builder.to(device).eval()
    model = ViGEncoder(ViGConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()

    base = ckpt["data_config"]
    test_csv, source = resolve_test_csv(ckpt, test_csv_override, checkpoint_path)
    if not Path(test_csv).exists():
        raise FileNotFoundError(
            f"test CSV not found: {test_csv} (resolved from {source}). "
            f"Pass --test-csv to say which file this checkpoint should be evaluated on.")
    print(f"[evaluate_checkpoints] {checkpoint_path.parent.name}: evaluating on {test_csv} "
          f"(from {source})")

    # Every mapping fitted on train must be restored, not refitted on test.
    # Refitting the clinical encoder changes output_dim whenever test is missing
    # one value of a categorical column, which mismatches the node projector the
    # checkpoint was trained with; and even when the widths happen to agree the
    # category ordering differs, silently scrambling the clinical block.
    encoder_state = ckpt.get("clinical_encoder")
    if encoder_state is None:
        raise ValueError("checkpoint predates format_version 2 and has no clinical_encoder")
    encoder = restore_clinical_encoder(encoder_state)

    expected = ckpt["graph_config"].get("clinical_dim")
    if expected is not None and expected != encoder.output_dim:
        raise ValueError(
            f"clinical_dim mismatch: graph was built with {expected}, "
            f"restored encoder gives {encoder.output_dim}")

    # age_group/sex vocabularies are not stored in the checkpoint, so they are
    # refitted from the TRAIN csv rather than from test, which is what the run
    # itself did. Reading the train metadata is cheap: no images are touched.
    train_cfg = DataConfig(**{**base, "image_dir": image_dir, "augment": False})
    train_view = SkinLesionDataset(
        train_cfg,
        label_to_index=ckpt["label_to_index"],
        sensitive_to_index=ckpt["sensitive_to_index"],
        clinical_encoder=encoder,
    )

    data_cfg = DataConfig(**{**base, "metadata_csv": test_csv, "image_dir": image_dir, "augment": False})
    dataset = SkinLesionDataset(
        data_cfg,
        label_to_index=ckpt["label_to_index"],
        sensitive_to_index=ckpt["sensitive_to_index"],
        age_group_to_index=train_view.age_group_to_index,
        sex_to_index=train_view.sex_to_index,
        clinical_encoder=encoder,
    )
    if dataset.clinical_dim != encoder.output_dim:
        raise ValueError(f"clinical_dim drifted after dataset build: "
                         f"{dataset.clinical_dim} != {encoder.output_dim}")
    loader = make_dataloader(dataset, batch_size, num_workers, fair_sampling=False, shuffle=False)

    # Accumulate LOGITS, not probabilities. Softmax discards the scale, and
    # post-hoc decision rules -- logit adjustment, model fusion -- operate on the
    # pre-softmax scores. probs are derived below, so nothing downstream changes.
    logits, y_true, attrs = [], [], {k: [] for k in SECONDARY_ATTRS}
    # inference_mode is stronger than no_grad: it also stops version counters
    # and view tracking, and it makes the absence of a graph structural rather
    # than dependent on a decorator staying attached to the right function.
    with torch.inference_mode():
        for batch in loader:
            batch = move_batch(batch, device)
            out = model(graph_from_batch(graph_builder, batch))
            # Only the logits are wanted. out also carries node_embeddings, one
            # 256-vector per node per image, which would otherwise stay resident
            # until the next iteration overwrites it.
            logits.append(out["logits"].detach().to("cpu", copy=True))
            y_true.append(batch["label"].detach().to("cpu", copy=True))
            for name, key in SECONDARY_ATTRS.items():
                attrs[name].append(batch[key].detach().to("cpu", copy=True))
            del out, batch
    raw_logits = torch.cat(logits)
    result = (torch.softmax(raw_logits, dim=-1).numpy(), torch.cat(y_true).numpy(),
              {k: torch.cat(v).numpy() for k, v in attrs.items()})
    if return_logits:
        result = (*result, raw_logits.numpy())

    # Free the GPU before the next checkpoint is loaded. Without this the
    # allocator holds every model built so far: Python will collect them
    # eventually, but not before the next allocation has already failed.
    ckpt.pop("graph_builder", None)
    ckpt.pop("model", None)
    del graph_builder, model, loader, train_view
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (ckpt, *result, dataset)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", default="outputs/checkpoints")
    parser.add_argument("--pattern", default="*", help="Glob over run directories, e.g. 'fov_*'.")
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output", default="outputs/final_metrics.csv")
    parser.add_argument(
        "--test-csv",
        default=None,
        help="Evaluate every checkpoint on this CSV. Without it, each checkpoint's own "
        "train_config['test_csv'] is used, falling back to test.csv beside its training CSV. "
        "Set this only to deliberately override what the runs recorded.",
    )
    parser.add_argument(
        "--allow-multiple-architectures",
        action="store_true",
        help="Permit runs with differing architecture to be summarised, reported as one block "
        "per configuration rather than pooled. Without this the script refuses, because "
        "averaging different architectures into a single mask_mode row is silent and looks "
        "identical to the intended ablation. Use it during the R1..R7 search; never for the "
        "final mask comparison.",
    )
    parser.add_argument("--per-group-output", default="outputs/final_per_group_metrics.csv",
                        help="One row per (tone group x diagnosis) cell: n_positive, recall (TPR), "
                        "n_negative, fpr, plus the group-level accuracy. This is what explains a "
                        "macro EOpp/EOdd figure.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows, group_rows = [], []

    for run_dir in sorted(Path(args.checkpoint_root).glob(args.pattern)):
        best = run_dir / "best.pt"
        if not best.exists():
            print(f"[evaluate_checkpoints] no best.pt in {run_dir.name}, skipping")
            continue
        try:
            ckpt, probs, y_true, attrs, dataset = collect(
                best, args.image_dir, args.batch_size, args.num_workers, device,
                args.test_csv)
        except torch.cuda.OutOfMemoryError as exc:
            # An OOM leaves the allocator in a state the next run inherits, so
            # clearing here stops one failure cascading into all the rest.
            torch.cuda.empty_cache()
            print(f"[evaluate_checkpoints] {run_dir.name} OUT OF MEMORY: {exc}")
            print("[evaluate_checkpoints] retry with a smaller --batch-size, or "
                  "rerun on a less contended GPU.")
            continue
        except Exception as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[evaluate_checkpoints] {run_dir.name} FAILED: {exc}")
            continue

        num_classes = probs.shape[1]
        y_pred = probs.argmax(axis=1)
        sens, spec = sensitivity_specificity(y_true, y_pred, num_classes)
        recall_per_class = [float((y_pred[y_true == c] == c).mean()) for c in range(num_classes) if (y_true == c).any()]

        gcfg = ckpt.get("graph_config", {})
        tcfg = ckpt.get("train_config", {})
        row = {
            "run": run_dir.name,
            "seed": ckpt.get("seed"),
            "mask_mode": gcfg.get("mask_mode"),
            "grid_size": gcfg.get("grid_size"),
            "backbone_blocks": gcfg.get("backbone_trainable_blocks"),
            "use_graph_conv": ckpt.get("model_config", {}).get("use_graph_conv"),
            # Recorded so a results table can never silently mix configurations.
            "knn_direction": gcfg.get("knn_direction", "query_to_neighbour(legacy)"),
            "knn_feature_source": gcfg.get("knn_feature_source", "full(legacy)"),
            "visual_token_mode": gcfg.get("visual_token_mode", "avg_max(legacy)"),
            "feature_stage": gcfg.get("feature_stage", "layer4"),
            "sampling_mode": tcfg.get("sampling_mode", "diagnosis_tone_balanced(legacy)"),
            "augmentation_profile": tcfg.get("augmentation_profile", "legacy"),
            "vig_depth": ckpt.get("model_config", {}).get("depth", 4),
            "test_csv": resolve_test_csv(ckpt, args.test_csv, best)[0],
            "accuracy": float((y_pred == y_true).mean()),
            "balanced_accuracy": float(np.mean(recall_per_class)),
            "macro_auroc": macro_auroc(y_true, probs, num_classes),
            "sensitivity_macro": sens,
            "specificity_macro": spec,
        }
        # macro-F1, matching train_prune.py's definition
        f1s = []
        for c in range(num_classes):
            tp = int(((y_pred == c) & (y_true == c)).sum())
            prec = tp / max(int((y_pred == c).sum()), 1)
            rec = tp / max(int((y_true == c).sum()), 1)
            if (y_true == c).any() or (y_pred == c).any():
                f1s.append(2 * prec * rec / max(prec + rec, 1e-8))
        row["macro_f1"] = float(np.mean(f1s)) if f1s else float("nan")

        for name, values in attrs.items():
            mapping = {"skin_tone": dataset.sensitive_to_index,
                       "age_group": dataset.age_group_to_index,
                       "sex": dataset.sex_to_index}[name]
            unknown = mapping.get("unknown")
            exclude = [unknown] if unknown is not None else None
            fair = fairness_summary(y_true, y_pred, values, num_classes, exclude_groups=exclude)
            row.update({f"{name}_{k}": v for k, v in fair.items()})
            # Compatibility view for the FairPrune line of work, computed on the
            # binary attribute only. Reported in the comparison section and kept
            # out of the main table, so the six-group framework is not mixed
            # with figures computed over two groups.
            if name == "sex":
                yt_f, yp_f, sg_f = drop_unmeasured_groups(y_true, y_pred, values, exclude)
                # fp_* is the deprecated sum-of-absolutes form, kept so older
                # result files remain comparable. sex_lit_* is the literature
                # convention, |dTPR + dFPR| averaged over classes, computed
                # between the two named groups.
                row.update(fairprune_binary_metrics(yt_f, yp_f, sg_f, num_classes))
                idx = {k.lower(): v for k, v in dataset.sex_to_index.items()}
                if "female" in idx and "male" in idx:
                    row.update({f"sex_lit_{k}": v for k, v in binary_group_fairness(
                        yt_f, yp_f, sg_f, num_classes, idx["female"], idx["male"]).items()})

        rows.append(row)

        # One row per (tone group x diagnosis) cell on the primary attribute.
        #
        # This is the table EOpp and EOdd are actually built from. Both are
        # ranges over per-class, per-group rates, so a macro gap can only be
        # explained by looking at the individual cells: which group and which
        # diagnosis supply the maximum and the minimum, and how many positives
        # each rests on. A group-level summary cannot answer that, because it
        # has no diagnosis axis.
        #
        # Note also that P(pred == true | group) is group ACCURACY, not recall.
        # Recall is per class: P(pred = c | true = c, group). The two were
        # previously conflated under the name "recall"; both are reported here,
        # each under its own name.
        inverse = {v: k for k, v in dataset.sensitive_to_index.items()}
        label_inverse = {v: k for k, v in dataset.label_to_index.items()}
        unknown_tone = dataset.sensitive_to_index.get("unknown")
        for g in sorted(np.unique(attrs["skin_tone"]).tolist()):
            in_group = attrs["skin_tone"] == g
            group_name = inverse.get(g, str(g))
            group_acc = float((y_pred[in_group] == y_true[in_group]).mean()) if in_group.any() else float("nan")
            for c in range(num_classes):
                pos = in_group & (y_true == c)
                neg = in_group & (y_true != c)
                group_rows.append({
                    "run": run_dir.name,
                    "group": group_name,
                    # "unknown" is a failed tone measurement, not a demographic
                    # group; it is excluded from the fairness metrics and is
                    # flagged here so it is not read as one in this table either.
                    "measured_group": group_name != "unknown" if unknown_tone is not None else True,
                    "diagnosis": label_inverse.get(c, str(c)),
                    "n_positive": int(pos.sum()),
                    "n_negative": int(neg.sum()),
                    # TPR: of this group's cases of this diagnosis, how many were
                    # found. This is the quantity whose range across groups is
                    # delta_TPR for the class, and whose macro average is EOpp.
                    "recall": float((y_pred[pos] == c).mean()) if pos.any() else float("nan"),
                    # FPR: how often this diagnosis is assigned to this group's
                    # cases that are something else. Range across groups is
                    # delta_FPR, which enters EOdd.
                    "fpr": float((y_pred[neg] == c).mean()) if neg.any() else float("nan"),
                    "n_in_group": int(in_group.sum()),
                    "group_accuracy": group_acc,
                })
        print(f"[evaluate_checkpoints] {run_dir.name}: AUROC={row['macro_auroc']:.4f} "
              f"F1={row['macro_f1']:.4f} skin_tone_EOdd={row.get('skin_tone_EOdd', float('nan')):.4f}")

    if not rows:
        print("[evaluate_checkpoints] nothing evaluated.")
        return
    frame = pd.DataFrame(rows)
    # Runs evaluated on different files cannot be averaged together, and the
    # mismatch is invisible in the metrics themselves.
    if "test_csv" in frame.columns and frame["test_csv"].nunique() > 1:
        print("\n[evaluate_checkpoints] WARNING: these runs were evaluated on different test "
              "sets, so their metrics are not comparable:")
        for path, sub in frame.groupby("test_csv"):
            print(f"  {path}\n      {len(sub)} run(s): {', '.join(sorted(sub['run'])[:4])}"
                  + (" ..." if len(sub) > 4 else ""))
        print("  Pass --test-csv to evaluate all of them on one file.")
    frame.to_csv(args.output, index=False)
    pd.DataFrame(group_rows).to_csv(args.per_group_output, index=False)
    print(f"\n[evaluate_checkpoints] wrote {args.output} and {args.per_group_output}\n")

    metrics = ["accuracy", "balanced_accuracy", "macro_f1", "macro_auroc",
               "sensitivity_macro", "specificity_macro", "skin_tone_PQD",
               "skin_tone_EOpp", "skin_tone_EOdd", "skin_tone_worst_group_acc",
               "skin_tone_EOpp_classes"]
    metrics = [m for m in metrics if m in frame.columns]
    summarise_by_mask_mode(frame, metrics, allow_multiple=args.allow_multiple_architectures)


# Everything that must be identical before a set of runs can be averaged
# together. mask_mode is deliberately absent: it is the variable under study.
# seed is absent too: it is what the mean and standard deviation are taken over.
ARCHITECTURE_COLUMNS = [
    "grid_size",
    "backbone_blocks",
    "use_graph_conv",
    "knn_direction",
    "knn_feature_source",
    "visual_token_mode",
    "feature_stage",
    "sampling_mode",
    "augmentation_profile",
    "vig_depth",
]


def summarise_by_mask_mode(frame: pd.DataFrame, metrics, allow_multiple: bool = False) -> None:
    """Aggregate over seeds, refusing to average across architectures.

    A glob such as 'fov_*' can easily match a grid4 frozen run, a grid7
    fine-tuned run and a no-message-passing control at once. Grouping those by
    mask_mode alone produces a table that looks exactly like the intended
    ablation and is meaningless: the 'hard_qc' row would be the mean of three
    different models. Nothing about the output would reveal it.

    The mask-mode comparison is only interpretable when every other factor is
    held fixed, which is the whole point of the ablation, so a mixed selection
    is treated as an error rather than a formatting problem.
    """
    present = [c for c in ARCHITECTURE_COLUMNS if c in frame.columns]
    combos = frame[present].drop_duplicates()

    if len(combos) > 1 and not allow_multiple:
        lines = ["", "Selected runs span more than one architecture:"]
        for _, row in combos.iterrows():
            runs = frame[(frame[present] == row).all(axis=1)]["run"].tolist()
            desc = ", ".join(f"{c}={row[c]}" for c in present)
            lines.append(f"  - {desc}")
            lines.append(f"      {len(runs)} run(s): {', '.join(sorted(runs)[:4])}"
                         + (" ..." if len(runs) > 4 else ""))
        lines += [
            "",
            "Refusing to aggregate by mask_mode alone: the rows would average across",
            "these configurations and the result would be uninterpretable.",
            "",
            "Either narrow --pattern to a single architecture (which is what the final",
            "none/raw/hard_qc/soft comparison requires anyway), or pass",
            "--allow-multiple-architectures to get one block per configuration instead.",
        ]
        raise ValueError("\n".join(lines))

    if len(combos) > 1:
        print("NOTE: multiple architectures present; reporting them separately. These blocks")
        print("      are NOT comparable as an ablation -- only runs inside one block are.\n")
        for _, row in combos.iterrows():
            sel = frame[(frame[present] == row).all(axis=1)]
            print("=" * 78)
            print("  " + "  ".join(f"{c}={row[c]}" for c in present))
            print("=" * 78)
            print(sel.groupby("mask_mode")[metrics].agg(["mean", "std"]).round(4).to_string())
            print()
        return

    row = combos.iloc[0]
    print("architecture (identical across every run below):")
    print("  " + "  ".join(f"{c}={row[c]}" for c in present))
    seeds = sorted(frame["seed"].dropna().unique().tolist())
    print(f"seeds: {seeds}\n")
    print(frame.groupby("mask_mode")[metrics].agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()
