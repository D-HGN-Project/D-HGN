# Data Directory

Put the processed ADNI inputs here for the default AAL90 experiment. Use
separate roots for other atlases or precomputed window lengths. See the
[input formats and normalization parameters](../README.md#data-preparation).
Every group needs a CSV, one of the two functional inputs and structural matrices.

```text
data/
├── CN.csv
├── EMCI.csv
├── CN/GretnaDFCMatrixZ/
├── CN/BOLD/                  # Alternative with --bold
├── CN/Final_SC_Matrices/
├── EMCI/GretnaDFCMatrixZ/
├── EMCI/BOLD/                # Alternative with --bold
└── EMCI/Final_SC_Matrices/
```

For AD versus CN, provide an analogous `AD.csv` and `AD/` directory.
ADNI data are not redistributed with this repository.

