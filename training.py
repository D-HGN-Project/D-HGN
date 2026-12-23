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
    parser.add_argument("--groups", nargs=2, default=["EMCI", "CN"])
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

    loader = DHGNDataLoader(args.data_root, delta=args.delta, clip=args.clip)
    expected = {"CN": 114, "EMCI": 104} if args.expect_adni_counts else None
    dynamic, sc, labels, _ = loader.load_all_data(
        groups=args.groups, use_sc=True, expected_counts=expected
    )
    args.delta, args.clip = loader.delta, loader.clip
    if np.bincount(labels, minlength=2).min() < args.n_folds:
        raise ValueError("Every test fold must contain both classes for ROC AUC")

    # Split once. All models and training seeds reuse exactly these indices.
    splits = []
    outer = loader.data_split(labels, n_folds=args.n_folds, random_state=args.split_seed)
    for dev, test in outer:
        train, val = train_test_split(
            dev, test_size=0.10, stratify=labels[dev], random_state=args.split_seed
        )
        if np.unique(labels[val]).size != 2 or np.unique(labels[train]).size != 2:
            raise ValueError("Both classes are required in each training and validation split")
        splits.append((train, val, test))
    device = setup_gpu(use_cpu=args.use_cpu, gpu_id=args.gpu_id)
    return loader, dynamic, sc, labels, splits, device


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
    model.eval()
    logits = task.predict(model, indices)
    if logits.shape != (len(indices), 2) or not torch.isfinite(logits).all():
        raise ValueError("Expected two finite logits per participant")
    return logits.softmax(dim=1)[:, 1].cpu().numpy()


def classification_metrics(labels, scores):
    """One confusion matrix at a fixed threshold. AUC uses unrounded scores."""
    tn, fp, fn, tp = confusion_matrix(labels, scores >= 0.50, labels=[0, 1]).ravel()
    return {
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "Accuracy": (tp + tn) / len(labels),
        "Sensitivity": tp / (tp + fn),
        "Specificity": tn / (tn + fp),
        "Precision": tp / (tp + fp) if tp + fp else 0.0,
        "F1": 2 * tp / (2 * tp + fp + fn),
        "AUC": roc_auc_score(labels, scores),
    }


def fit(task, model, train, train_y, val, val_y, args, path):
    """Only training and validation labels cross this boundary."""
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best_auc, best_epoch = -math.inf, 0
    for epoch in range(1, args.num_epochs + 1):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(epoch, args.num_epochs, args.lr)
        model.train()
        task.train_epoch(model, optimizer, train, train_y)
        val_auc = roc_auc_score(val_y, positive_scores(task, model, val))
        if not math.isfinite(val_auc):
            raise ValueError("Validation ROC AUC is undefined")
        if val_auc > best_auc:
            best_auc, best_epoch = val_auc, epoch
            torch.save(model.state_dict(), path)
        elif epoch - best_epoch >= args.patience:
            break
    return best_epoch, best_auc, epoch


def evaluate(task, labels, splits, args, directory):
    """Each outer test fold is scored once per seed, after restoring its checkpoint."""
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for fold, (train, val, test) in enumerate(splits):
        train_y = torch.as_tensor(labels[train], dtype=torch.long, device=task.device)
        for seed in args.seeds:
            set_seed(seed)
            model = task.build_model().to(task.device)
            # Keep the original single-seed path usable by the plotting scripts.
            seed_dir = directory if seed == 42 else directory / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            path = seed_dir / f"fold_{fold}_best.pth"
            best_epoch, best_auc, last_epoch = fit(
                task, model, train, train_y, val, labels[val], args, path
            )
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            scores = positive_scores(task, model, test)
            metrics = classification_metrics(labels[test], scores)
            del model
            rows.append({
                "Model": task.name, "Fold": fold, "Seed": seed, "SplitSeed": args.split_seed,
                "TrainN": len(train), "ValN": len(val), "TestN": len(test),
                "BestEpoch": best_epoch, "LastEpoch": last_epoch, "ValAUC": best_auc,
                "Delta": args.delta, "Clip": args.clip, **metrics,
            })
            print(f"{task.name} fold={fold} seed={seed} epoch={best_epoch} "
                  f"val_auc={best_auc:.4f} test_auc={metrics['AUC']:.4f}")
    results = pd.DataFrame(rows)
    results.to_csv(directory / "fold_metrics.csv", index=False)
    return results


def report(evaluations, directory):
    """Equal weight per outer-fold/seed combination, with sample SD."""
    summaries = []
    for frame in evaluations:
        row = {"Model": frame["Model"].iat[0]}
        for name in METRICS:
            values = frame[name]
            row[name] = values.mean()
            row[name + "_SD"] = values.std(ddof=1)
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    print(summary.to_string(index=False))
    summary.to_csv(directory / "summary.csv", index=False)
