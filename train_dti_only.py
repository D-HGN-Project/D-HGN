"""Evaluate projected structural features on the structural population graph."""
from train_dhgn import run_population


if __name__ == "__main__":
    run_population(["DTI-only"], "dti_only")
