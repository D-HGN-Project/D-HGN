"""Collect validation-only sensitivity curves using the shared checkpoint rule."""
from copy import copy
from pathlib import Path

import pandas as pd
import torch

from train_baseline import make_baseline, resolve_mmgl
from train_dhgn import PopulationTask
from training import evaluate, output_path, prepare, training_parser


WINDOWS = tuple(range(20, 121, 10))
NEIGHBORS = tuple(range(2, 21, 2))


def summarize(runs, directory):
    """Average seeds first and compute sample SD across equal-weight fold means."""
    run_keys = ["Sweep", "Setting", "Model"]
    fold_keys = run_keys + ["FoldNumber"]
    if runs.duplicated(fold_keys + ["Seed"]).any():
        raise ValueError("Duplicate fold/seed evaluation")
    folds = runs.groupby(fold_keys, as_index=False).agg(
        Seeds=("Seed", "size"), ValACC=("ValACC", "mean")
    )
    points = folds.groupby(run_keys, as_index=False).agg(
        Folds=("FoldNumber", "size"), ValACC=("ValACC", "mean"), FoldSD=("ValACC", "std")
    )
    points["ValACCPercent"] = 100 * points["ValACC"]
    points["FoldSDpp"] = 100 * points["FoldSD"]
    runs.to_csv(directory / "validation_runs.csv", index=False)
    folds.to_csv(directory / "validation_by_fold.csv", index=False)
    points.to_csv(directory / "validation_summary.csv", index=False)
    print(points.to_string(index=False))


def collect(args, k_values, models, directory, factory):
    """For one window length, share the input cohort and partition across all settings."""
    loader, dynamic, sc, labels, splits, device = prepare(args)
    frames = []
    for k in k_values:
        if not 0 < k < len(labels):
            raise ValueError("Each K must be positive and smaller than the cohort")
        args.top_k = k
        setting = k if args.sweep == "k" else args.window_size
        for name in models:
            if name == "dhgn":
                task = PopulationTask(
                    None, torch.as_tensor(dynamic, device=device), torch.as_tensor(sc, device=device),
                    torch.as_tensor(loader.non_imaging_data, device=device), args,
                )
            else:
                task = make_baseline(name, loader, dynamic, sc, device, args, factory)
            output = directory / f"{setting:03d}" / name
            frame = evaluate(task, labels, splits, args, output, validation_only=True)
            frames.append(frame.assign(Sweep=args.sweep, Setting=setting))
            del task
    return frames


def main():
    parser = training_parser("ADNI validation sensitivity", "./checkpoints/sensitivity")
    parser.add_argument("--sweep", choices=("k", "window"), required=True)
    parser.add_argument("--models", nargs="+", choices=("dhgn", "mmgl", "stgcn", "bilstm", "multiview_ref"))
    parser.add_argument("--mmgl_factory", help="External MMGL adapter as module:callable")
    args = parser.parse_args()
    if (args.window_size, args.stride, args.num_timepoints, args.num_rois) != (60, 1, 130, 90):
        parser.error("Use AAL90, 130 TRs, stride 1 and the 60-TR reference for these sweeps")
    if args.sweep == "k":
        if (args.models and args.models != ["dhgn"]) or args.mmgl_factory:
            parser.error("The K sweep is specific to D-HGN")
        windows, neighbors, models = (60,), NEIGHBORS, ("dhgn",)
    else:
        windows, neighbors = WINDOWS, (10,)
        models = args.models or (["dhgn", "stgcn", "bilstm"] + (["mmgl"] if args.mmgl_factory else []))
        if not args.bold and "{window}" not in args.data_root:
            parser.error("Use --bold or a separate precomputed data root per length containing {window}")
    if len(set(models)) != len(models):
        parser.error("Specify each model once")
    factory = resolve_mmgl(args.mmgl_factory) if "mmgl" in models else None
    directory = output_path(args, args.ckpt_path) / args.sweep
    frames = []
    for window in windows:
        current = copy(args)
        current.window_size = window
        current.data_root = args.data_root.replace("{window}", str(window))
        if current.reference_root is None and "{window}" in args.data_root:
            current.reference_root = Path(args.data_root.replace("{window}", str(windows[0])))
        frames.extend(collect(current, neighbors, models, directory, factory))
    summarize(pd.concat(frames, ignore_index=True), directory)


if __name__ == "__main__":
    main()
