"""Fit all three modalities on matched folds, including the full reference model."""
from train_dhgn import run_population


if __name__ == "__main__":
    run_population([None, "fMRI-only", "DTI-only"], "modality")
