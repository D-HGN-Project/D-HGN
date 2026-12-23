"""Shared outer-fold evaluation for D-HGN, its controls and the baselines."""
import argparse
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

from data_loader import DHGNDataLoader
from gpu_utils import setup_gpu


METRICS = ("Accuracy", "Sensitivity", "Specificity", "Precision", "F1", "AUC")


def training_parser(description, checkpoint_root):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data_root", default="./data")
    parser.add_argument("--reference_root", type=Path,
                        help="Require identical per-group subject order to these reference CSVs")
    parser.add_argument("--groups", nargs=2, default=["EMCI", "CN"])
    parser.add_argument("--num_rois", type=int, choices=(90, 200), default=90)
    parser.add_argument("--num_timepoints", type=int, default=130)
    parser.add_argument("--window_size", type=int, default=60, help="Window length in TRs")
    parser.add_argument("--stride", type=int, default=1, help="Window step in TRs")
    parser.add_argument("--bold", action="store_true",
                        help="Derive dFC from regional BOLD arrays instead of Fisher-z MAT files")
    parser.add_argument("--delta", type=float, help="Positive dFC denominator offset (or DHGN_DELTA)")
    parser.add_argument("--clip", type=float, help="Positive post-standardization limit (or DHGN_CLIP)")
    parser.add_argument("--expect_adni_counts", action="store_true",
                        help="Require 114 CN and 104 eMCI participants after matching")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--split_seed", type=int, default=123,
                        help="Fixed partition seed, independent of training seeds")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    parser.add_argument("--num_epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--wd", "--weight_decay", type=float, default=1e-4)
    parser.add_argument("--ckpt_path", type=Path, default=Path(checkpoint_root))
    parser.add_argument("--use_cpu", action="store_true")
    parser.add_argument("--gpu_id", type=int, default=0)
    return parser


def output_path(args, root):
    """Keep the original AAL90 checkpoint paths for the default protocol."""
    path = Path(root) / "_vs_".join(args.groups)
    if (args.num_rois, args.num_timepoints, args.window_size, args.stride) != (90, 130, 60, 1):
        path /= f"roi{args.num_rois}_t{args.num_timepoints}_w{args.window_size}_s{args.stride}"
    if getattr(args, "top_k", 10) != 10:
        path /= f"k{args.top_k}"
    if args.bold:
        path /= "bold"
    if args.split_seed != 123 or args.n_folds != 5:
        path /= f"split{args.split_seed}_{args.n_folds}fold"
    return path


def prepare(args):
    if set(args.groups) not in ({"CN", "EMCI"}, {"CN", "AD"}):
        raise ValueError("Choose CN and exactly one positive group (EMCI or AD)")
    if args.num_epochs < 1 or args.patience < 1 or args.batch_size < 2 or args.n_folds < 2:
        raise ValueError("Require positive epochs/patience, batch size >= 2 and at least two folds")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Provide distinct training seeds")
    if not all(0 <= seed < 2**32 for seed in [args.split_seed, *args.seeds]):
        raise ValueError("Seeds must be unsigned 32-bit integers")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.wd) or args.wd < 0:
        raise ValueError("Invalid learning rate or weight decay")

    loader = DHGNDataLoader(
        args.data_root, delta=args.delta, clip=args.clip, num_rois=args.num_rois,
        num_timepoints=args.num_timepoints, window_size=args.window_size,
        stride=args.stride, bold=args.bold,
    )
    expected = {"CN": 114, "EMCI": 104} if args.expect_adni_counts else None
    dynamic, sc, labels, _ = loader.load_all_data(
        groups=args.groups, use_sc=True, expected_counts=expected,
        reference_root=args.reference_root,
    )
    args.delta, args.clip = loader.delta, loader.clip
    splits = make_splits(loader, labels, args.n_folds, args.split_seed)
    device = setup_gpu(use_cpu=args.use_cpu, gpu_id=args.gpu_id)
    return loader, dynamic, sc, labels, splits, device


def make_splits(loader, labels, n_folds, split_seed):
    """Replay the same train/validation/test rows for training and external inference."""
    if np.bincount(labels, minlength=2).min() < n_folds:
        raise ValueError("Every test fold must contain both classes for ROC AUC")

    # Split once. All models and training seeds reuse exactly these indices.
    splits = []
    outer = loader.data_split(labels, n_folds=n_folds, random_state=split_seed)
    for dev, test in outer:
        train, val = train_test_split(
            dev, test_size=0.10, stratify=labels[dev], random_state=split_seed
        )
        if np.unique(labels[val]).size != 2 or np.unique(labels[train]).size != 2:
            raise ValueError("Both classes are required in each training and validation split")
        splits.append((train, val, test))
    return splits


def checkpoint_path(directory, seed, fold):
    """One selected state dict per training seed and zero-based outer fold."""
    seed_dir = directory if seed == 42 else directory / f"seed_{seed}"
    return seed_dir / f"fold_{fold}_best.pth"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def learning_rate(epoch, epochs, peak):
    """One-based epoch with ten warm-up epochs, then cosine decay."""
    if epoch <= 10:
        return 1e-5 + (peak - 1e-5) * (epoch - 1) / 9
    progress = (epoch - 10) / (epochs - 10)
    return 1e-6 + (peak - 1e-6) * (1 + math.cos(math.pi * progress)) / 2


@torch.no_grad()
def positive_scores(task, model, indices):
    if hasattr(task, "fit_estimator"):
        scores = task.positive_probabilities(model, indices)
        if scores.shape != (len(indices),) or not np.isfinite(scores).all():
            raise ValueError("Expected one finite score per participant")
        return scores
    model.eval()
    logits = task.predict(model, indices)
    if logits.shape != (len(indices), 2) or not torch.isfinite(logits).all():
        raise ValueError("Expected two finite logits per participant")
    return logits.softmax(dim=1)[:, 1].cpu().numpy()


def classification_metrics(labels, scores):
    """One confusion matrix at a fixed threshold. AUC uses unrounded scores."""
    tn, fp, fn, tp = confusion_matrix(labels, scores >= 0.50, labels=[0, 1]).ravel()
    positives, negatives = scores[labels == 1, None], scores[labels == 0]
    return {
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "PairWins": int((positives > negatives).sum()),
        "PairTies": int((positives == negatives).sum()),
        "Accuracy": (tp + tn) / len(labels),
        "Sensitivity": tp / (tp + fn),
        "Specificity": tn / (tn + fp),
        "Precision": tp / (tp + fp) if tp + fp else 0.0,
        "F1": 2 * tp / (2 * tp + fp + fn),
        "AUC": roc_auc_score(labels, scores),
    }


def validation_metrics(task, model, val, val_y):
    scores = positive_scores(task, model, val)
    auc = roc_auc_score(val_y, scores)
    if not math.isfinite(auc):
        raise ValueError("Validation ROC AUC is undefined")
    return auc, float(np.mean((scores >= 0.50) == val_y))


def fit(task, model, train, train_y, val, val_y, args, path):
    """Only training and validation labels cross this boundary."""
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best_auc, best_acc, best_epoch = -math.inf, None, 0
    for epoch in range(1, args.num_epochs + 1):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(epoch, args.num_epochs, args.lr)
        model.train()
        task.train_epoch(model, optimizer, train, train_y)
        val_auc, val_acc = validation_metrics(task, model, val, val_y)
        if val_auc > best_auc:
            best_auc, best_acc, best_epoch = val_auc, val_acc, epoch
            if path is not None:
                torch.save(model.state_dict(), path)
        elif epoch - best_epoch >= args.patience:
            break
    return best_epoch, best_auc, best_acc, epoch


def evaluate(task, labels, splits, args, directory, *, validation_only=False):
    """Sweeps retain validation metrics only. Main runs score each holdout once."""
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for fold, (train, val, test) in enumerate(splits):
        for seed in args.seeds:
            set_seed(seed)
            if hasattr(task, "fit_estimator"):
                model = task.fit_estimator(train, labels[train], seed)
                best_auc, best_acc = validation_metrics(task, model, val, labels[val])
                best_epoch = last_epoch = None
            else:
                model = task.build_model().to(task.device)
                train_y = torch.as_tensor(labels[train], dtype=torch.long, device=task.device)
                path = None
                if not validation_only:
                    path = checkpoint_path(directory, seed, fold)
                    path.parent.mkdir(parents=True, exist_ok=True)
                best_epoch, best_auc, best_acc, last_epoch = fit(
                    task, model, train, train_y, val, labels[val], args, path
                )
                if path is not None:
                    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            metrics = {}
            if not validation_only:
                scores = positive_scores(task, model, test)
                metrics = classification_metrics(labels[test], scores)
            del model
            rows.append({
                "Model": task.name, "Fold": fold, "Seed": seed, "SplitSeed": args.split_seed,
                "FoldNumber": fold + 1, "NumROIs": args.num_rois, "WindowTR": args.window_size,
                "ScanTR": args.num_timepoints, "StrideTR": args.stride,
                "Windows": 1 + (args.num_timepoints - args.window_size) // args.stride,
                "Input": "BOLD" if args.bold else "FisherZ",
                "TopK": getattr(task, "top_k", None),
                "Adapter": args.mmgl_factory if task.name == "mmgl" else None,
                "TrainN": len(train), "ValN": len(val), "TestN": len(test),
                "BestEpoch": best_epoch, "LastEpoch": last_epoch, "ValAUC": best_auc,
                "ValACC": best_acc, "Delta": args.delta, "Clip": args.clip, **metrics,
            })
            print(f"{task.name} fold={fold + 1} seed={seed} epoch={best_epoch} "
                  f"val_auc={best_auc:.4f} val_acc={best_acc:.4f}")
    results = pd.DataFrame(rows)
    filename = "validation_runs.csv" if validation_only else "fold_metrics.csv"
    results.to_csv(directory / filename, index=False)
    return results


def report(evaluations, directory):
    """Equal weight per outer-fold/seed combination, with sample SD."""
    summaries = []
    for frame in evaluations:
        row = {"Model": frame["Model"].iat[0],
               "PooledAccuracy": (frame["TP"].sum() + frame["TN"].sum()) / frame["TestN"].sum()}
        for name in METRICS:
            values = frame[name]
            row[name] = values.mean()
            row[name + "_SD"] = values.std(ddof=1)
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    print(summary.to_string(index=False))
    summary.to_csv(directory / "summary.csv", index=False)
    if len(evaluations) > 1:
        pd.concat(evaluations, ignore_index=True).to_csv(directory / "all_fold_metrics.csv", index=False)
