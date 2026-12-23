"""Evaluate existing ADNI D-HGN checkpoints on an independent MiND cohort."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data_loader import DHGNDataLoader
from dhgn_model import create_dhgn_model
from gpu_utils import setup_gpu
from mind_data import load_mind
from mind_inference import FrozenADNIReference
from training import METRICS, checkpoint_path, classification_metrics, make_splits, set_seed


SEEDS = (42, 123, 2024)
FOLDS = range(5)
MEASURES = (*METRICS, "BalancedAccuracy")


def read_run(directory):
    """Read the configuration used by train_dhgn.py, never select models on MiND."""
    run = pd.read_csv(directory / "fold_metrics.csv", float_precision="round_trip")
    expected = {(s, f) for s in SEEDS for f in FOLDS}
    if len(run) != len(expected) or set(zip(run.Seed, run.Fold)) != expected:
        raise ValueError("Need exactly five folds for each of seeds 42, 123 and 2024")
    for name, value in {"Model": "D-HGN", "NumROIs": 90, "ScanTR": 130, "WindowTR": 60,
                        "StrideTR": 1, "Windows": 71, "TopK": 10}.items():
        if not run[name].eq(value).all():
            raise ValueError(f"Expected {name}={value} for every checkpoint")
    for name in ("Input", "SplitSeed", "Delta", "Clip"):
        if run[name].isna().any() or run[name].nunique() != 1:
            raise ValueError(f"Inconsistent {name} across checkpoints")
    if not pd.api.types.is_integer_dtype(run.SplitSeed) or not 0 <= run.SplitSeed.iat[0] < 2**32:
        raise ValueError("Expected an unsigned 32-bit split seed")
    if run.Input.iat[0] not in ("FisherZ", "BOLD"):
        raise ValueError("Unknown ADNI input type")
    for seed, fold in sorted(expected):
        path = checkpoint_path(directory, seed, fold)
        if not path.is_file():
            raise FileNotFoundError(path)
    return run


@torch.inference_mode()
def predict_fold(path, adni_fc, adni_sc, train, mind_fc, mind_sc, batch_size):
    """Keep only one model on the device. Labels are not inputs to this function."""
    device = adni_fc.device
    model = create_dhgn_model()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    reference = FrozenADNIReference(model.to(device), adni_fc, adni_sc, train, batch_size)
    scores = []
    for fc, sc in zip(mind_fc, mind_sc, strict=True):
        scores.append(reference.predict_one(
            torch.as_tensor(fc, device=device).unsqueeze(0),
            torch.as_tensor(sc, device=device).unsqueeze(0),
        ))
    return torch.stack(scores).double().cpu().numpy()


def seed_metrics(y, scores):
    """Audit exact equality on the five-model mean, without rounding or a tolerance."""
    stats = classification_metrics(y, scores)
    pairs = int((y == 1).sum() * (y == 0).sum())
    wins, ties = stats["PairWins"], stats["PairTies"]
    pair_auc = (wins + 0.5 * ties) / pairs
    # Tolerance here checks two AUC calculations, never individual score ties.
    if abs(pair_auc - stats["AUC"]) > 1e-12:
        raise ValueError("Pairwise AUC differs from ROC AUC")
    stats.update(
        BalancedAccuracy=(stats["Sensitivity"] + stats["Specificity"]) / 2,
        PairTotal=pairs, PairLosses=pairs - wins - ties, PairTieRate=ties / pairs,
        UniqueScores=np.unique(scores).size, ExactZero=int((scores == 0).sum()),
        ExactOne=int((scores == 1).sum()),
    )
    return stats


def bootstrap_intervals(y, scores):
    """Stratified participant bootstrap of the mean over seeds, with models fixed."""
    rng = np.random.default_rng(42)
    pos, neg = scores[:, y == 1], scores[:, y == 0]
    p, n = pos.shape[1], neg.shape[1]
    # Each row holds participant multiplicities for one resample, shared across seeds.
    wp = rng.multinomial(p, np.full(p, 1 / p), size=10_000)
    wn = rng.multinomial(n, np.full(n, 1 / n), size=10_000)
    tp, tn = wp @ (pos >= 0.50).T, wn @ (neg < 0.50).T
    fp, fn = n - tn, p - tp
    wins = pos[:, :, None] > neg[:, None, :]
    ties = pos[:, :, None] == neg[:, None, :]
    # Average per-pair credits over seeds before weighting the resampled pairs.
    credit = (wins + 0.5 * ties).mean(axis=0)
    auc = ((wp @ credit) * wn).sum(axis=1) / (p * n)
    estimates = {
        "Accuracy": (tp + tn) / (p + n),
        "Sensitivity": tp / p, "Specificity": tn / n,
        "BalancedAccuracy": (tp / p + tn / n) / 2,
        "Precision": tp / np.maximum(tp + fp, 1),
        "F1": 2 * tp / (2 * tp + fp + fn),
    }
    means = {name: values.mean(axis=1) for name, values in estimates.items()}
    means["AUC"] = auc
    return {name: np.percentile(values, [2.5, 97.5]) for name, values in means.items()}


def report(y, predictions, directory, save_scores):
    """Rows of predictions are aligned by [seed, fold, participant]."""
    if predictions.shape != (len(SEEDS), len(FOLDS), len(y)):
        raise ValueError("Expected a complete five-fold prediction array per seed")
    if not np.isfinite(predictions).all() or (predictions < 0).any() or (predictions > 1).any():
        raise ValueError("Expected finite positive-class probabilities in [0, 1]")
    scores = predictions.mean(axis=1, dtype=np.float64)
    metrics = pd.DataFrame([
        {"Seed": seed, **seed_metrics(y, row)} for seed, row in zip(SEEDS, scores)
    ])
    intervals = bootstrap_intervals(y, scores)
    summary = pd.DataFrame([
        {"Metric": name, "Mean": metrics[name].mean(), "SD": metrics[name].std(ddof=1),
         "CI025": intervals[name][0], "CI975": intervals[name][1]}
        for name in MEASURES
    ])
    directory.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(directory / "mind_by_seed.csv", index=False)
    summary.to_csv(directory / "mind_summary.csv", index=False)
    if save_scores:
        blocks = []
        for i, seed in enumerate(SEEDS):
            frame = pd.DataFrame(predictions[i].T, columns=[f"Fold{f}" for f in FOLDS])
            frame.insert(0, "Seed", seed)
            frame.insert(1, "ManifestRow", np.arange(1, len(y) + 1))
            frame["MeanProbability"] = scores[i]
            frame["PredictedMCI"] = (scores[i] >= 0.50).astype(int)
            blocks.append(frame)
        pd.concat(blocks, ignore_index=True).to_csv(
            directory / "mind_probabilities.csv", index=False, float_format="%.17g"
        )
    print(metrics.to_string(index=False))
    print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=Path, default=Path("data"), help="Original ADNI inputs")
    parser.add_argument("--reference_root", type=Path,
                        help="Cross-check ADNI subject order against the archived training CSVs")
    parser.add_argument("--run_dir", type=Path, default=Path("checkpoints/dhgn/EMCI_vs_CN"),
                        help="Main training directory containing fold_metrics.csv")
    parser.add_argument("--mind_csv", required=True, type=Path, help="Final paired MiND manifest")
    parser.add_argument("--expect_mind_counts", action="store_true", help="Require 55 CN and 41 MCI")
    parser.add_argument("--batch_size", type=int, default=16, help="ADNI encoder batch size only")
    parser.add_argument("--use_cpu", action="store_true")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--output_dir", type=Path, default=Path("analysis_results/mind"))
    parser.add_argument("--save_scores", action="store_true", help="Write private per-row scores")
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.glob("mind_*.csv")):
        parser.error("Choose a fresh --output_dir to avoid mixing external evaluations")
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")
    group_dirs = [s for s in args.run_dir.resolve().parts if s in ("EMCI_vs_CN", "CN_vs_EMCI")]
    if len(group_dirs) != 1:
        parser.error("Keep the original EMCI_vs_CN or CN_vs_EMCI directory in --run_dir")
    run = read_run(args.run_dir)
    loader = DHGNDataLoader(args.data_root, delta=run.Delta.iat[0], clip=run.Clip.iat[0],
                            bold=run.Input.iat[0] == "BOLD")
    dynamic, sc, labels, _ = loader.load_all_data(
        groups=group_dirs[0].split("_vs_"), expected_counts={"CN": 114, "EMCI": 104},
        reference_root=args.reference_root,
    )
    splits = make_splits(loader, labels, len(FOLDS), int(run.SplitSeed.iat[0]))
    for fold, split in enumerate(splits):
        sizes = run.loc[run.Fold == fold, ["TrainN", "ValN", "TestN"]].to_numpy()
        if not (sizes == [len(idx) for idx in split]).all():
            raise ValueError(f"ADNI split sizes differ from the run for fold {fold}")

    mind_fc, mind_sc, y = load_mind(args.mind_csv, loader, expect_counts=args.expect_mind_counts)
    device = setup_gpu(use_cpu=args.use_cpu, gpu_id=args.gpu_id)
    adni_fc, adni_sc = torch.as_tensor(dynamic, device=device), torch.as_tensor(sc, device=device)
    predictions = np.empty((len(SEEDS), len(FOLDS), len(y)), dtype=np.float64)
    for i, seed in enumerate(SEEDS):
        set_seed(seed)
        for fold, (train, _, _) in enumerate(splits):
            predictions[i, fold] = predict_fold(
                checkpoint_path(args.run_dir, seed, fold), adni_fc, adni_sc, train,
                mind_fc, mind_sc, args.batch_size,
            )
    report(y, predictions, args.output_dir, args.save_scores)


if __name__ == "__main__":
    main()
