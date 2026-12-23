"""MiND AAL90 inputs for external evaluation of ADNI-trained D-HGN models."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import loadmat


def _array(data, shape, path):
    if data is None or data.shape != shape or data.dtype.kind not in "iuf":
        raise ValueError(f"{path}: expected a numeric array of shape {shape}")
    data = np.asarray(data, dtype=np.float64)
    if not np.isfinite(data).all():
        raise ValueError(f"{path}: non-finite values")
    return data


def clean_native_bold(bold_path, confounds_path):
    """Regress trend, WM, CSF and Friston-24 on the 230 retained TR=2 s samples."""
    raw = _array(np.load(bold_path, allow_pickle=False), (240, 90), bold_path)
    nuisance = _array(np.load(confounds_path, allow_pickle=False), (230, 26), confounds_path)
    design = np.column_stack((np.ones(230), np.arange(230), nuisance))
    retained = raw[10:]
    residuals = retained - design @ np.linalg.lstsq(design, retained, rcond=None)[0]
    band = signal.butter(2, [0.01, 0.10], btype="bandpass", fs=0.5, output="sos")
    return signal.sosfiltfilt(band, residuals, axis=0)


def resample_mind(ts):
    """Filtered time series at 0.5 Hz -> first 130 points at 1/3 Hz."""
    ts = _array(ts, (230, 90), "MiND native TS")
    return signal.resample_poly(ts, up=2, down=3, axis=0, padtype="line")[:130]


def mind_fisher_z(ts):
    """Reproduce the float32 Fisher-z dFC representation before standardization."""
    aligned = resample_mind(ts)
    windows = np.empty((71, 90, 90), dtype=np.float32)
    bound = 1.0 - np.finfo(np.float64).eps
    for t in range(71):
        block = aligned[t:t + 60]
        if (np.ptp(block, axis=0) == 0).any():
            raise ValueError(f"Constant regional signal in MiND window {t + 1}")
        corr = np.corrcoef(block.T)
        windows[t] = np.arctanh(np.clip(corr, -bound, bound))
    return windows


def load_mind(manifest, loader, *, expect_counts=False):
    """Load one explicit final-cohort CSV. Preserve its row order across all folds."""
    if (loader.num_rois, loader.num_timepoints, loader.window_size, loader.stride) != (90, 130, 60, 1):
        raise ValueError("MiND evaluation requires AAL90, 130 samples, W=60 and stride=1")
    manifest = Path(manifest)
    rows = pd.read_csv(manifest, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    rows.columns = rows.columns.str.strip().str.lower()
    rows = rows.rename(columns={"id": "participant_id", "qsdr_sc": "sc"})
    columns = set(rows.columns)
    modes = columns & {"dfc", "native_tr2", "bold"}
    if (not rows.columns.is_unique or not {"participant_id", "group", "sc"} <= columns
            or len(modes) != 1 or rows.empty):
        raise ValueError("Provide participant_id, group, sc and one of dfc, native_tr2 or bold")
    mode = modes.pop()
    if mode == "bold" and "confounds" not in columns:
        raise ValueError("Unfiltered BOLD requires a confounds column")
    ids = rows.participant_id.str.strip().str.casefold()
    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Each MiND participant must occur exactly once")
    groups = rows.group.str.strip().str.upper()
    if set(groups) != {"CN", "MCI"}:
        raise ValueError("MiND evaluation requires CN and MCI labels")
    if expect_counts and groups.value_counts().to_dict() != {"CN": 55, "MCI": 41}:
        raise ValueError("Expected the 55 CN and 41 MCI evaluation cohort")

    used = set()

    def source(value):
        path = (manifest.parent / value.strip()).resolve()
        if not path.is_file() or path in used:
            raise ValueError(f"Missing or reused input file: {path}")
        used.add(path)
        return path

    functional, structural = [], []
    for record in rows.to_dict("records"):
        path = source(record[mode])
        if mode == "dfc":
            # Already sampled at 3 s. Do not resample Fisher-z matrices.
            windows, _ = loader._load_dynamic_fc(path)
        else:
            if mode == "native_tr2":
                # The DFC array in native_TR2.mat uses a different window grid.
                ts = loadmat(path, variable_names=["TS"]).get("TS")
                ts = _array(ts, (230, 90), path)
            else:
                ts = clean_native_bold(path, source(record["confounds"]))
            windows, _ = loader._standardize_windows(mind_fisher_z(ts), path)
        functional.append(windows)
        structural.append(loader._load_sc_matrix(source(record["sc"])))
    return np.stack(functional), np.stack(structural), groups.eq("MCI").to_numpy(dtype=np.int64)
