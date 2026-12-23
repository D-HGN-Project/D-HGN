"""Pair regional BOLD series or Fisher-z windows with DSI Studio streamline counts."""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.sparse import issparse
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


def _read_manifest(path):
    for encoding in ("utf-8-sig", "gbk", "iso-8859-1"):
        try:
            df = pd.read_csv(path, encoding=encoding, dtype=str, keep_default_na=False)
            break
        except UnicodeDecodeError:
            continue
    df.columns = df.columns.str.strip().str.lower()
    missing = {"subject_id", "subject", "age", "sex"} - set(df.columns)
    if df.empty or missing or not df.columns.is_unique:
        raise ValueError(f"{path}: expected nonempty rows with subject_id, Subject, Age and Sex")
    return df[["subject_id", "subject", "age", "sex"]].apply(lambda col: col.str.strip())


def _local_key(subject_id):
    """Treat numeric indices and zero-padded subNNN aliases as the same local ID."""
    name = subject_id.casefold()
    match = re.fullmatch(r"(?:sub)?(\d+)", name)
    return str(int(match[1])) if match else name


def _participant_key(subject):
    # ADNI file names sometimes omit the three-digit site prefix.
    return re.sub(r"^\d{3}_(?=s_\d+$)", "", subject.casefold())


def _one_file(candidates, subject_id, modality):
    if len(candidates) != 1:
        raise ValueError(f"{subject_id}: expected one {modality} file, found {len(candidates)}")
    return candidates[0]


class DHGNDataLoader:
    def __init__(self, data_root="./data", *, delta=None, clip=None, num_rois=90,
                 num_timepoints=130, window_size=60, stride=1, bold=False):
        self.data_root = Path(data_root)
        if not all(isinstance(v, (int, np.integer)) and not isinstance(v, bool)
                   for v in (num_rois, num_timepoints, window_size, stride)):
            raise ValueError("ROI count, scan length, window size and stride must be integers")
        if num_rois not in (90, 200):
            raise ValueError("Expected 90 ROIs (AAL90) or 200 ROIs (Schaefer-200)")
        if stride < 1 or not 2 <= window_size <= num_timepoints:
            raise ValueError("Require stride >= 1 and 2 <= window_size <= num_timepoints")
        self.num_rois = num_rois
        self.num_timepoints = num_timepoints
        self.window_size = window_size
        self.stride = stride
        self.bold = bold
        self.num_windows = (self.num_timepoints - self.window_size) // self.stride + 1
        if self.num_windows < 2:
            raise ValueError("Across-window standardization requires at least two complete windows")
        self.delta = delta if delta is not None else os.getenv("DHGN_DELTA")
        self.clip = clip if clip is not None else os.getenv("DHGN_CLIP")

    def load_all_data(self, groups=("EMCI", "CN"), use_sc=True, *, expected_counts=None,
                      reference_root=None):
        """Read manifest rows in group and CSV order, requiring matched SC when requested."""
        if self.delta is None or self.clip is None:
            raise ValueError("Set delta and clip explicitly or set DHGN_DELTA and DHGN_CLIP")
        self.delta, self.clip = float(self.delta), float(self.clip)
        if not all(np.isfinite(v) and v > 0 for v in (self.delta, self.clip)):
            raise ValueError("delta and clip must be finite and positive")
        groups = tuple(groups)
        if not groups or len(set(groups)) != len(groups) or set(groups) - {"CN", "EMCI", "AD"}:
            raise ValueError("Specify distinct groups from CN, EMCI and AD")

        dynamic, structural, demographics, labels, subject_ids = [], [], [], [], []
        mean_fc = []
        seen = set()
        used_sc = set()
        counts = {}
        for group in groups:
            manifest = _read_manifest(self.data_root / f"{group}.csv")
            if reference_root is not None:
                reference = _read_manifest(Path(reference_root) / f"{group}.csv")
                if not manifest.subject.str.casefold().equals(reference.subject.str.casefold()):
                    raise ValueError(f"{group}: subject IDs or order differ from the reference cohort")
            group_dir = self.data_root / group
            functional_files = {}
            if self.bold:
                paths = (group_dir / "BOLD").glob("*.npy")
            else:
                paths = (group_dir / "GretnaDFCMatrixZ").glob("z*.mat")
            for f in paths:
                key = _local_key(f.stem if self.bold else f.stem[1:])
                functional_files.setdefault(key, []).append(f)
            local_ids = set()
            for subject_id, subject, age, sex in manifest.itertuples(index=False, name=None):
                key = _local_key(subject_id)
                participant = _participant_key(subject)
                if not key or not participant or key in local_ids or participant in seen:
                    raise ValueError(f"{group}/{subject_id}: missing or duplicate participant ID")
                seen.add(participant)
                local_ids.add(key)
                path = _one_file(functional_files.get(key, []), subject_id,
                                 "BOLD" if self.bold else "dFC")
                windows, mean = self._load_bold_fc(path) if self.bold else self._load_dynamic_fc(path)
                dynamic.append(windows)
                mean_fc.append(mean)
                if use_sc:
                    sc_path = self._sc_file(group_dir / "Final_SC_Matrices", subject_id, subject)
                    if sc_path in used_sc:
                        raise ValueError(f"{subject_id}: reused SC file {sc_path.name}")
                    used_sc.add(sc_path)
                    structural.append(self._load_sc_matrix(sc_path))
                age = float(age)
                sex = {"M": 1, "MALE": 1, "F": 0, "FEMALE": 0}.get(sex.upper())
                if not np.isfinite(age) or sex is None:
                    raise ValueError(f"{group}/{subject_id}: expected a finite Age and M/F Sex")
                demographics.append([age, sex])
                labels.append(int(group != "CN"))
                subject_ids.append(subject_id)
            counts[group] = len(local_ids)

        print(f"Loaded {len(labels)} participants: {counts}")
        if expected_counts is not None and counts != expected_counts:
            raise ValueError(f"Expected cohort {expected_counts}, found {counts}")

        # Static baselines need the mean of the Fisher-z windows before centering.
        self.mean_fc = np.stack(mean_fc)

        # The transductive demographic graph uses one age scale across its nodes.
        self.non_imaging_data = np.asarray(demographics, dtype=np.float32)
        age = self.non_imaging_data[:, 0]
        age[:] = (age - age.mean()) / (age.std() or 1.0)
        modal = np.stack(structural) if use_sc else self.non_imaging_data
        return np.stack(dynamic), modal, np.asarray(labels, dtype=np.int64), subject_ids

    def _load_bold_fc(self, path):
        """Compute Pearson correlations from preprocessed regional time series."""
        series = np.load(path, allow_pickle=False)
        shape = (self.num_timepoints, self.num_rois)
        if not isinstance(series, np.ndarray) or series.shape != shape or series.dtype.kind not in "iuf":
            raise ValueError(f"{path}: expected a real numeric BOLD array of shape {shape}")
        series = series.astype(np.float64, copy=False)
        if not np.isfinite(series).all():
            raise ValueError(f"{path}: BOLD time series must be finite")

        data = np.empty((self.num_windows, self.num_rois, self.num_rois), dtype=np.float64)
        bound = np.nextafter(1.0, 0.0)
        for t in range(self.num_windows):
            start = t * self.stride
            block = series[start:start + self.window_size]
            centered = block - block.mean(axis=0)
            norms = np.linalg.norm(centered, axis=0)
            if np.any(np.ptp(block, axis=0) == 0) or np.any(norms == 0) or not np.isfinite(norms).all():
                raise ValueError(f"{path}: undefined Pearson correlation in window {t + 1}")
            centered /= norms
            corr = centered.T @ centered
            np.fill_diagonal(corr, 0)
            # Keep atanh finite at exact +/-1 independently of the post-z-score clip.
            data[t] = np.arctanh(np.clip(corr, -bound, bound))
        return self._standardize_windows(data, path)

    def _load_dynamic_fc(self, mat_path):
        """Inputs under GretnaDFCMatrixZ are already Fisher-transformed."""
        mat = sio.loadmat(mat_path)
        if "DZStruct" in mat:
            struct = mat["DZStruct"]
            if struct.shape != (1, 1):
                raise ValueError(f"{mat_path}: expected one DZStruct per participant")
            windows = sorted(
                (int(key[2:]), key) for key in (struct.dtype.names or ()) if key.startswith("W_")
            )
            ids = [index for index, _ in windows]
            if not ids or ids[0] not in (0, 1) or ids != list(range(ids[0], ids[0] + self.num_windows)):
                raise ValueError(f"{mat_path}: expected {self.num_windows} consecutive windows")
            data = np.stack([struct[0, 0][key] for _, key in windows])
        else:
            arrays = {k: np.squeeze(v) for k, v in mat.items()
                      if not k.startswith("__") and isinstance(v, np.ndarray) and v.squeeze().ndim == 3}
            named = [arrays[k] for k in ("DFC", "dfc", "dynamic_fc", "result", "data") if k in arrays]
            candidates = named or list(arrays.values())
            if len(candidates) != 1:
                raise ValueError(f"{mat_path}: expected one Fisher-z dFC array")
            data = candidates[0]

            size = self.num_rois
            if data.shape == (size, size, size) and self.num_windows == size:
                # In a cubic array, infer the time axis from ROI-pair symmetry.
                first = np.allclose(data, data.swapaxes(1, 2), equal_nan=True)
                last = np.allclose(data, data.swapaxes(0, 1), equal_nan=True)
                if first == last:
                    raise ValueError(f"{mat_path}: ambiguous dFC axes, supply ordered DZStruct windows")
                if last:
                    data = np.moveaxis(data, -1, 0)
            elif data.shape == (size, size, self.num_windows):
                data = np.moveaxis(data, -1, 0)
        return self._standardize_windows(data, mat_path)

    def _standardize_windows(self, data, path):
        """Both sources enter here as Fisher-z values, ordered [window, ROI, ROI]."""
        size = self.num_rois
        if data.shape != (self.num_windows, size, size) or not np.isrealobj(data):
            raise ValueError(f"{path}: expected real dFC windows of shape "
                             f"{(self.num_windows, size, size)}, found {data.shape}")
        data = np.array(data, dtype=np.float64, copy=True)
        # Self-correlations have undefined Fisher z and are not input connections.
        index = np.arange(size)
        data[:, index, index] = 0
        if not np.isfinite(data).all() or not np.allclose(data, data.transpose(0, 2, 1)):
            raise ValueError(f"{path}: expected finite, symmetric dFC windows")
        # Each pair has its own mean and population SD over this participant's windows.
        mean = data.mean(axis=0)
        data = (data - mean) / (data.std(axis=0) + self.delta)
        return np.clip(data, -self.clip, self.clip).astype(np.float32), mean.astype(np.float32)

    @staticmethod
    def _sc_file(sc_dir, subject_id, subject):
        """Require an exact ID match. Never infer subject identity from file order."""
        identifier = re.escape(subject)
        suffix = _participant_key(subject)
        if suffix != subject.casefold():
            # Accept a bare S_XXXX but not the same suffix under a different site ID.
            identifier += rf"|(?<!\d\d\d_){re.escape(suffix)}"
        token = re.compile(rf"(?<![a-z0-9])(?:{identifier})(?![a-z0-9])", re.I)
        matches = [p for p in Path(sc_dir).glob("*number_of_tracts.connectivity.mat")
                   if token.search(p.name)]
        return _one_file(matches, subject_id, "SC").resolve()

    def _load_sc_matrix(self, path):
        matrix = sio.loadmat(path).get("connectivity")
        if issparse(matrix):
            matrix = matrix.toarray()
        size = self.num_rois
        valid_shapes = ((90, 90), (116, 116)) if size == 90 else ((200, 200),)
        if matrix is None or matrix.shape not in valid_shapes or not np.isrealobj(matrix):
            raise ValueError(f"{path}: expected a real structural matrix with shape in {valid_shapes}")
        counts = np.array(matrix[:size, :size], dtype=np.float32, copy=True)
        np.fill_diagonal(counts, 0)
        if not np.isfinite(counts).all() or (counts < 0).any() or not np.array_equal(counts, counts.T):
            raise ValueError(f"{path}: expected finite, nonnegative, symmetric streamline counts")
        maximum = counts.max()
        return counts / maximum if maximum > 0 else counts

    def data_split(self, labels, n_folds=5, random_state=123):
        """Return development/test indices for callers using the original interface."""
        if n_folds == 1:
            splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
        else:
            splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        return list(splitter.split(np.arange(len(labels)), labels))
