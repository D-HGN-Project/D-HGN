# D-HGN: Dynamic Hierarchical Graph Network

This repository contains the implementation of **D-HGN**, a structure-constrained dynamic hierarchical graph network for early mild cognitive impairment (eMCI) classification using rs-fMRI dynamic functional connectivity and DTI structural connectivity.

## Overview

D-HGN integrates two complementary neuroimaging modalities:

- **Dynamic imaging pathway:** extracts subject-level dynamic functional representations from sliding-window rs-fMRI dynamic functional connectivity sequences.
- **Structural connectivity pathway:** encodes DTI-derived white matter structural connectivity and constructs an anatomically constrained population graph.
- **Population graph classifier:** propagates dynamic functional embeddings across structurally similar subjects for eMCI/CN classification.

The code also includes baseline models, ablation experiments, unimodal comparison scripts, and visualization utilities for model interpretability.

## Repository Structure

```text
D-HGN/
├── baseline_models.py              # Traditional sequence/GNN baseline models
├── data_loader.py                  # rs-fMRI dFC and DTI SC data loader
├── dhgn_model.py                   # Main D-HGN model
├── gpu_utils.py                    # GPU setup helpers
├── dynamic_imaging_pathway.py      # Dynamic imaging pathway for dFC feature extraction
├── population_graph_classifier.py  # Structure-constrained population graph classifier
├── structural_connectivity_pathway.py # DTI structural connectivity pathway
├── population_baselines.py        # Population graph reference models
├── training.py                    # Shared split, selection and metric routines
├── train_sensitivity.py           # Validation-only K and window sweeps
├── evaluate_mind.py              # External MiND evaluation and paired score audit
├── mind_inference.py             # Frozen ADNI graph and one-way queries
├── mind_data.py                  # MiND regional time series and paired connectivity
├── train_dhgn.py                   # Main D-HGN training script
├── train_baseline.py               # Baseline model training script
├── train_ablation.py               # Ablation study script
├── train_dti_only.py               # DTI-only comparison script
├── train_modality_comparison.py    # fMRI/DTI/multimodal comparison script
├── visualize_biomarkers.py         # Biomarker and connectivity visualization
├── visualize_sparsification.py     # Population graph sparsification visualization
├── visualize_tsne.py               # Embedding visualization
├── plot_*.py                       # Figure-generation utilities
├── data/                           # Dataset placeholder; ADNI data are not included
├── checkpoints/                    # Model checkpoint output directory
└── analysis_results/               # Visualization output directory
```

## Installation

Create a Python environment and install dependencies:

```bash
conda create -n dhgn python=3.10 -y
conda activate dhgn
pip install -r requirements.txt
```

Install the PyTorch and PyTorch Geometric versions that match your CUDA environment. For example, please follow the official installation instructions for `torch`, `torchvision`, and `torch-geometric`.

## Data preparation

ADNI images and participant-level files are excluded. Use one data root per atlas. The main analysis uses AAL90. Each group has one CSV and one directory.

```text
data/
├── CN.csv
├── EMCI.csv
├── CN/
│   ├── GretnaDFCMatrixZ/zsub071.mat
│   ├── BOLD/sub071.npy
│   └── Final_SC_Matrices/*number_of_tracts.connectivity.mat
└── EMCI/
    ├── GretnaDFCMatrixZ/zsub100.mat
    ├── BOLD/sub100.npy
    └── Final_SC_Matrices/*number_of_tracts.connectivity.mat
```

The filenames are examples. Supply **one** functional input type and the corresponding structural matrices. Each manifest needs `subject_id` (local file ID), `Subject` (ADNI ID), `Age` and `Sex` (M/F or Male/Female). Each row must match one functional and one structural file. The loader rejects missing or ambiguous matches and duplicate participants. `--expect_adni_counts` additionally requires 114 CN and 104 eMCI. Keep the same group order, manifest row order and split seed across comparisons.

- **Precomputed dFC** uses `GretnaDFCMatrixZ`. Supply unstandardized Fisher-z values as sequential `DZStruct.W_*` matrices or a single array shaped `[windows, R, R]` or `[R, R, windows]`. The file must correspond to the requested window length and stride.
- **Regional time series** use `--bold` and `BOLD/<subject_id>.npy`. Each file contains preprocessed regional BOLD signals of shape `[130, R]` by default. The loader computes Pearson correlations and applies Fisher z for each complete window. With 130 TRs and stride 1, a window of W TRs gives 131 − W windows. At least two windows are required.
- **Structural connectivity** uses a MAT variable named `connectivity` containing symmetric streamline counts in the same ROI order as the functional input. AAL90 accepts 90 × 90 or the first 90 regions of the standard AAL116 ordering. Schaefer-200 requires 200 × 200. The loader zeros the diagonal and divides by each participant's maximum when positive.

### Set the two normalization parameters first

For each participant and connection, the loader standardizes Fisher-z values across windows using the population SD. It computes `clip((z - mean) / (SD + delta), -clip, clip)`. Both parameters must be finite and positive. They have no numeric defaults. Use the values from the configuration you intend to run. Command-line arguments take precedence over environment variables.

Run this once in the same Bash session as the examples below. The prompts work without pre-existing environment variables.

```bash
read -r -p "Positive denominator offset (delta): " DHGN_DELTA
read -r -p "Positive clipping limit (c): " DHGN_CLIP
export DHGN_DELTA DHGN_CLIP
```

PowerShell users can set the same variables and then run a training command.

```powershell
$env:DHGN_DELTA = Read-Host "Positive denominator offset (delta)"
$env:DHGN_CLIP = Read-Host "Positive clipping limit (c)"
python train_dhgn.py --data_root ./data --delta $env:DHGN_DELTA --clip $env:DHGN_CLIP --num_epochs 200 --expect_adni_counts
```

## Training and evaluation

The default configuration uses AAL90, 60 TRs, stride 1, 71 windows, K = 10 and an eMCI probability threshold of 0.50. To use a CPU, replace `--gpu_id 0` with `--use_cpu`.

```bash
python train_dhgn.py --data_root ./data --groups EMCI CN --expect_adni_counts \
  --delta "$DHGN_DELTA" --clip "$DHGN_CLIP" --n_folds 5 --seeds 42 123 2024 \
  --num_epochs 200 --patience 30 --gpu_id 0 --ckpt_path ./checkpoints/dhgn
```

Five stratified outer folds share one partition seed (`--split_seed 123` by default). Within each fold, 10% of the development set is held out for validation. The training seeds reuse those splits. D-HGN uses a transductive graph containing features of all participants, including held-out nodes. Only training labels enter the supervised loss.

Neural models use Adam, a ten-epoch warm-up and cosine decay. Validation ROC AUC selects the epoch, retaining the first maximum. Training stops after 30 consecutive epochs without improvement or at 200 epochs. For the main comparison, the selected checkpoint is restored before the outer test fold is scored. AUC uses unrounded positive-class scores.

### Ablations and modality comparisons

```bash
python train_ablation.py --data_root ./data --delta "$DHGN_DELTA" --clip "$DHGN_CLIP" --num_epochs 200
python train_dti_only.py --data_root ./data --delta "$DHGN_DELTA" --clip "$DHGN_CLIP" --num_epochs 200
python train_modality_comparison.py --data_root ./data --delta "$DHGN_DELTA" --clip "$DHGN_CLIP" --num_epochs 200
```

### Matched Schaefer-200 comparison

We trained the AAL90 model on a single NVIDIA GeForce RTX 3090 GPU and the Schaefer-200 model on a single NVIDIA A100 GPU (80 GB).

Prepare the seven-network Schaefer-200 parcellation separately for both modalities, with the same participant and parcel ordering. The training code starts from regional data. Image registration, parcellation and tractography are upstream steps. `--reference_root` checks each group's subject IDs and order against the AAL90 CSVs before training.

```bash
python train_dhgn.py --data_root ./data_schaefer200 --reference_root ./data \
  --num_rois 200 --window_size 60 --stride 1 --expect_adni_counts \
  --delta "$DHGN_DELTA" --clip "$DHGN_CLIP" --num_epochs 200
```

The default input here is precomputed dFC. Add `--bold` for regional time series. The structural input has 40,000 entries and the temporal projection has 25,600 features per window.

### MiND external evaluation

[**evaluate_mind.py**](evaluate_mind.py) implements the independent AAL90 evaluation with existing full D-HGN checkpoints. It does not fit a model or select settings on MiND. The code describes the evaluation procedure. It contains no participant records, weights or historical predictions.

#### Inputs

- Use the **original ADNI data, group order and CSV row order** from training. Point `--run_dir` to the main run directory containing `fold_metrics.csv` and all 15 selected state dicts. Keep its `EMCI_vs_CN` or `CN_vs_EMCI` path component. Seed 42 uses `fold_0_best.pth` through `fold_4_best.pth` in this directory. Seeds 123 and 2024 use their respective `seed_123/` and `seed_2024/` subdirectories.
- The entry point reads the ADNI input type, normalization parameters and split seed from the run, reuses the training split routine and checks the fold sizes. Counts alone cannot establish participant identity. Use the same scikit-learn version and pass `--reference_root` with an archived copy of the original ADNI CSVs to check subject order.
- Supply a **final, quality-controlled** MiND CSV with one matched resting-state and diffusion MRI pair per participant from the same visit. Paths are relative to the CSV unless absolute. Labels are `CN` and `MCI`. The latter is the external positive class. Use the same AAL90 ordering and structural edge definition as for ADNI. Point `sc` explicitly to the structural MAT file with a `connectivity` matrix. The manifest also accepts `ID` and `QSDR_SC` as aliases for `participant_id` and `sc`.

Example header and illustrative paths for existing dFC matrices:

```csv
participant_id,group,dfc,sc
example01,CN,example01/dFC.mat,example01/SC_QSDR_pass.mat
example02,MCI,example02/dFC.mat,example02/SC_QSDR_pass.mat
```

Use exactly one functional format throughout a manifest. [mind_data.py](mind_data.py) supports these alternatives:

| CSV column(s) | Input and processing |
| --- | --- |
| `dfc` | Precomputed, unstandardized Fisher-z matrices in `dFC.mat` (key `DFC`, shape `[71,90,90]`), already on the 3 s grid. No resampling. |
| `native_tr2` | A `native_TR2.mat` file with cleaned and filtered `TS` of shape `[230,90]` at a 2 s interval. Only `TS` is read. No second frame removal or filtering. |
| `bold`, `confounds` | A regional BOLD NPY array `[240,90]` at TR 2 s and a separate NPY array `[230,26]` (WM, CSF, Friston-24 aligned to the retained frames). Discard the first ten BOLD volumes, regress the confounds, intercept and linear trend, then apply a zero-phase 0.01–0.10 Hz band-pass filter. |

Both time-series paths resample the cleaned **regional signals** from 2 s to 3 s with `resample_poly(up=2, down=3, padtype="line")`. They retain the first 130 samples and compute 71 Fisher-z Pearson matrices using 60 samples per window (180 s) and a one-sample stride (3 s). All paths use the ADNI loader's participant-wise standardization and clipping. Spatial preprocessing, tractography, clinical grouping and cohort QC are upstream steps.

#### Frozen reference and scoring

```bash
python evaluate_mind.py --data_root ./data --run_dir ./checkpoints/dhgn/EMCI_vs_CN \
  --mind_csv ./data/mind/selected.csv --expect_mind_counts \
  --output_dir ./analysis_results/mind --gpu_id 0
```

`--expect_mind_counts` requires 55 CN and 41 MCI. Use a fresh output directory for each evaluation. The ADNI reference always requires 114 CN and 104 eMCI. `--batch_size` controls ADNI feature extraction only. Use `--use_cpu` for CPU inference.

[**FrozenADNIReference**](mind_inference.py) builds the symmetrized **218-node** reference once per checkpoint in evaluation mode. Validation and test nodes can influence the cached ADNI states. Only the current fold's **training nodes** are eligible as direct neighbors of a query. Each query selects the ten largest nonnegative structural embedding cosine similarities. Each layer reads the corresponding frozen reference layer inputs and the query's own state.

For a selected neighbor, let `w_qj` be its nonnegative cosine similarity and `d_j^R` its frozen degree including a unit self-loop. The query uses `d_q = 1 + sum_j w_qj`, incoming weights `a_qj = w_qj / sqrt(d_q * d_j^R)` and self-weight `b_q = 1 / d_q`. Unselected weights are zero. There are no reverse messages or links between queries. If all ten weights are zero the query receives only its own state.

For each seed, the score is the arithmetic mean of the five positive-class probabilities. Only classification applies the threshold of 0.50. ROC AUC compares unrounded means using strict wins and exact equality, with half credit for ties. No tolerance, binning or hard voting is used.

| Output | Contents |
| --- | --- |
| `mind_by_seed.csv` | Confusion counts, classification metrics, balanced accuracy, AUC, wins, ties, losses, pair totals, tie fractions, unique scores and endpoint counts. The 55/41 cohort gives 2,255 pairs per seed. |
| `mind_summary.csv` | Mean and sample SD across the three seed estimates. Percentile 95% intervals use 10,000 stratified participant bootstrap draws (seed 42), keeping a participant's three scores together and all models fixed. |
| `mind_probabilities.csv` | Optional with `--save_scores`. Private per-participant audit file with one-based manifest row (excluding header), seed, five fold probabilities, ensemble score and thresholded prediction. Keep it and the manifests outside version control. |

## Baselines

The following command selects the 14 Table 2 comparators available locally. Running without either `--models` or `--table2` selects the original 13 fMRI architectures, including the additional MLP, LSTM and DiffPool options.

```bash
python train_baseline.py --data_root ./data --expect_adni_counts \
  --delta "$DHGN_DELTA" --clip "$DHGN_CLIP" --num_epochs 200 \
  --models stgcn brainnetcnn gcn graphsage gat gin transformer bilstm tcn gru \
  phenotypic_pop_gcn early_fusion_gcn random_forest svm
```

The four additions below are reference implementations. Their settings describe this code. The original experiment configurations are needed to establish correspondence with historical results. Static functional features use the mean of the Fisher-z windows before across-window centering. The four methods use the upper triangle without the diagonal.

| Model | Input and implementation |
| --- | --- |
| `phenotypic_pop_gcn` | Functional node features. Edge similarity averages a Gaussian kernel on standardized age differences (bandwidth 1) and a sex-match indicator. Inspired by Parisot et al. (2018), *Spectral graph convolutions for population-based disease prediction using graph convolutional networks*. |
| `early_fusion_gcn` | Concatenated functional and structural connections as node features. Edge weights use nonnegative cosine similarity of the concatenated vectors. |
| `random_forest` | Functional connections. Scikit-learn random forest with 300 trees, square-root feature sampling and the current training seed. |
| `svm` | Functional connections. Standard scaling and an RBF SVM with C = 1 and gamma set to `scale`. Sigmoid calibration uses three stratified folds inside the training subset. |

Both population GCNs select ten other participants before symmetrization, add unit self-loops and use symmetric degree normalization. They have a 64-unit hidden layer and dropout of 0.3. The classical estimators use the same partitions, seeds, threshold and scoring code. They fit on training rows only and have no checkpoint epoch.

### External MMGL adapter

The MMGL comparator refers to Zheng et al. (2022), *Multi-modal graph learning for disease prediction*. Its original implementation and settings must be supplied separately. The optional `multiview_ref` uses two learned connectivity graphs and participant-specific fusion weights. It is a separate model and never fills the MMGL row.

For a full 15-baseline run, supply an importable Python factory as `module:callable`. The runner calls it once per fold and seed with keyword arguments `num_rois`, `num_windows` and `top_k`. It must return a fresh `torch.nn.Module`. The adapter wraps the chosen implementation and its model-specific configuration.

- `forward(dynamic_fc, sc)` receives tensors of shape `[N, T, R, R]` and `[N, R, R]`. Return `[N, 2]` logits in CN, eMCI order.
- The default loss is cross-entropy on training nodes. An adapter with auxiliary objectives can implement `training_loss(dynamic_fc, sc, train_indices, train_y)` returning a scalar loss. It receives only the training labels in index order.
- The common trainer handles optimization, validation, checkpointing and test scoring. Record the external implementation revision and its configuration with the run.

```bash
read -r -p "Installed MMGL adapter (module:callable): " MMGL_FACTORY
python train_baseline.py --data_root ./data --delta "$DHGN_DELTA" --clip "$DHGN_CLIP" \
  --table2 --mmgl_factory "$MMGL_FACTORY" --expect_adni_counts --num_epochs 200
```

## Validation sensitivity (Fig. 4)

These sweeps record validation accuracy at the epoch selected by validation AUC. They never score the outer test set. Both examples use regional BOLD arrays so that every window length is computed from the same scans.

```bash
python train_sensitivity.py --sweep k --data_root ./data --bold \
  --delta "$DHGN_DELTA" --clip "$DHGN_CLIP" --expect_adni_counts
python train_sensitivity.py --sweep window --data_root ./data --bold \
  --delta "$DHGN_DELTA" --clip "$DHGN_CLIP" --expect_adni_counts \
  --models dhgn stgcn bilstm
```

- The K sweep uses D-HGN at 60 TRs and varies K from 2 to 20 in steps of 2.
- The window sweep varies W from 20 to 120 TRs in steps of 10, fixing D-HGN at K = 10. A 130-TR window leaves one observation per connection and cannot support across-window standardization.
- For the fourth curve, use the MMGL adapter defined above. The following example uses separate precomputed roots such as `./windows/20` and `./windows/30`, each with its own manifests, dFC and SC files. The literal `{window}` is expanded by the loader entry point. Alternatively use `--data_root ./data --bold`.

```bash
python train_sensitivity.py --sweep window --data_root './windows/{window}' \
  --delta "$DHGN_DELTA" --clip "$DHGN_CLIP" --expect_adni_counts \
  --models dhgn mmgl stgcn bilstm --mmgl_factory "$MMGL_FACTORY"
```

## Reading the outputs

Use a separate `--ckpt_path` for each independent run to avoid overwriting earlier files. Nondefault ROI counts, window settings, K values, BOLD input and split settings receive separate subdirectories. No participant IDs are written to the metric files.

| Output | Interpretation |
| --- | --- |
| `fold_metrics.csv` | One row per fold and seed. `Fold` is zero-based for checkpoint filenames. `FoldNumber` is one-based for tables. `ValACC` and `ValAUC` refer to the same selected epoch for neural models. The other classification metrics use the outer test set. |
| `PairWins`, `PairTies` | `PairWins` counts pairs where the positive score is higher. `PairTies` counts equal scores. AUC equals `(PairWins + 0.5 * PairTies) / ((TP + FN) * (TN + FP))`. |
| `summary.csv`, `all_fold_metrics.csv` | The summary gives equal weight to each fold and seed combination and reports sample SD (15 evaluations by default). `PooledAccuracy` weights by test size. Multi-model runs also concatenate the per-model rows. |
| `validation_runs.csv`, `validation_by_fold.csv`, `validation_summary.csv` | Sensitivity results. Each fold first averages validation ACC over its three seeds. Each setting then averages the five fold means and takes their sample SD. `ValACCPercent` is a percentage and `FoldSDpp` is in percentage points. Other accuracies and AUCs are fractions. |

These files describe the run that produced them. Historical fold logs and checkpoints are separate artifacts.

## Visualization

The visualization scripts use the AAL90 configuration. Keep `DHGN_DELTA` and `DHGN_CLIP` set to the values used during training. These examples use the default seed-42 checkpoints.

```bash
python visualize_tsne.py
python visualize_biomarkers.py --data_root ./data --checkpoint ./checkpoints/dhgn/EMCI_vs_CN/fold_0_best.pth
```

Check the data, checkpoint and output paths in the other plotting scripts before use.

```bash
python visualize_sparsification.py
python plot_attention_weights.py
python plot_attention_aggregation.py
python plot_temporal_sensitivity.py
python plot_dumbbell.py
python plot_chord_diagram.py
```

## Citation

If you use this code, please cite the associated manuscript once it becomes available.

## License

This project is released under the license included in `LICENSE`.
