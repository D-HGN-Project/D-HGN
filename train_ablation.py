"""Evaluate the full model and seven controls with identical folds and seeds."""
from train_dhgn import run_population


ABLATION_VARIANTS = [
    None, "w/o Attention", "w/o SC", "w/o SC + Attention",
    "fMRI-only", "w/o Graph", "DTI-only", "w/o Spatial",
]


if __name__ == "__main__":
    run_population(ABLATION_VARIANTS, "ablation")
