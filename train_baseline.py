"""Evaluate classifiers on the same participants and splits as D-HGN."""
from importlib import import_module

import numpy as np
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.nn import functional as F

from baseline_models import create_baseline_model
from population_baselines import create_population_baseline
from training import evaluate, output_path, prepare, report, training_parser


STATIC = ("mlp", "brainnetcnn", "gcn", "gat", "diffpool", "graphsage", "gin")
FMRI = STATIC + ("lstm", "transformer", "stgcn", "tcn", "bilstm", "gru")
POPULATION = ("phenotypic_pop_gcn", "early_fusion_gcn", "multiview_ref")
CLASSICAL = ("random_forest", "svm")
BASELINE_MODELS = FMRI + POPULATION + CLASSICAL + ("mmgl",)
TABLE2 = ("mmgl", "phenotypic_pop_gcn", "early_fusion_gcn", "stgcn", "brainnetcnn",
          "gcn", "graphsage", "gat", "gin", "transformer", "bilstm", "tcn", "gru",
          "random_forest", "svm")


class BaselineTask:
    def __init__(self, name, dynamic, mean_fc, batch_size):
        self.name = name
        self.dynamic = dynamic
        self.mean_fc = mean_fc
        self.device = dynamic.device
        self.batch_size = batch_size

    def build_model(self):
        return create_baseline_model(self.name, {"num_rois": self.dynamic.shape[-1]})

    def forward(self, model, indices):
        # Compute static features before per-edge temporal centering. Averaging
        # centered windows can otherwise collapse an entire subject's graph.
        if self.name in STATIC:
            return model(self.mean_fc[indices])
        if self.name == "stgcn":
            return model(self.dynamic[indices], modal_data=self.mean_fc[indices])
        return model(self.dynamic[indices])

    def train_epoch(self, model, optimizer, train, train_y):
        indices = torch.as_tensor(train, device=self.device)
        order = torch.randperm(len(train), device=self.device)
        batches = list(order.split(self.batch_size))
        # A singleton batch cannot estimate training BatchNorm statistics.
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2:] = [torch.cat(batches[-2:])]
        for pos in batches:
            optimizer.zero_grad(set_to_none=True)
            logits = self.forward(model, indices[pos])
            loss = F.cross_entropy(logits, train_y[pos])
            loss.backward()
            optimizer.step()

    def predict(self, model, indices):
        idx = torch.as_tensor(indices, device=self.device)
        return torch.cat([self.forward(model, batch) for batch in idx.split(self.batch_size)])


class ClassicalTask:
    """Fit once per training split. All scaling and calibration stay inside it."""

    def __init__(self, name, mean_fc):
        self.name = name
        i, j = np.triu_indices(mean_fc.shape[-1], 1)
        self.features = mean_fc[:, i, j]

    def fit_estimator(self, train, train_y, seed):
        if self.name == "random_forest":
            estimator = RandomForestClassifier(n_estimators=300, max_features="sqrt",
                                               random_state=seed, n_jobs=-1)
        else:
            if np.bincount(train_y, minlength=2).min() < 3:
                raise ValueError("SVM calibration requires at least three training cases per class")
            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
            estimator = CalibratedClassifierCV(
                make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale")),
                method="sigmoid", cv=cv, ensemble=False,
            )
        return estimator.fit(self.features[train], train_y)

    def positive_probabilities(self, model, indices):
        column = list(model.classes_).index(1)
        return model.predict_proba(self.features[indices])[:, column]


def resolve_mmgl(spec):
    """Load an explicitly supplied adapter. Never substitute a different model."""
    module, separator, attribute = (spec or "").partition(":")
    if not separator or not module or not attribute:
        raise ValueError("mmgl requires --mmgl_factory module:callable from your implementation")
    factory = getattr(import_module(module), attribute)
    if not callable(factory):
        raise TypeError("The MMGL factory must be callable")
    return factory


class GraphBaselineTask:
    """Population-level forward pass, with training-node supervision only."""

    def __init__(self, name, inputs, mmgl_factory=None):
        self.name = name
        self.inputs = inputs
        self.device = inputs[0].device
        self.top_k = 10
        self.factory = mmgl_factory
        if len(inputs[0]) <= self.top_k:
            raise ValueError("Population baselines require at least 11 participants for K=10")

    def build_model(self):
        num_rois = self.inputs[0].shape[-1]
        if self.name == "mmgl":
            model = self.factory(num_rois=num_rois, num_windows=self.inputs[0].shape[1],
                                 top_k=self.top_k)
            if not isinstance(model, torch.nn.Module):
                raise TypeError("The MMGL factory must return a torch.nn.Module")
            return model
        return create_population_baseline(self.name, num_rois)

    def predict(self, model, indices):
        return model(*self.inputs)[indices]

    def train_epoch(self, model, optimizer, train, train_y):
        optimizer.zero_grad(set_to_none=True)
        if self.name == "mmgl" and hasattr(model, "training_loss"):
            indices = torch.as_tensor(train, device=self.device)
            loss = model.training_loss(*self.inputs, indices, train_y)
        else:
            loss = F.cross_entropy(self.predict(model, train), train_y)
        loss.backward()
        optimizer.step()


def make_baseline(name, loader, dynamic, sc, device, args, mmgl_factory=None):
    if name in CLASSICAL:
        return ClassicalTask(name, loader.mean_fc)
    if name in POPULATION:
        inputs = (loader.mean_fc, sc, loader.non_imaging_data)
        return GraphBaselineTask(name, tuple(torch.as_tensor(x, device=device) for x in inputs))
    dynamic = torch.as_tensor(dynamic, device=device)
    if name == "mmgl":
        return GraphBaselineTask(name, (dynamic, torch.as_tensor(sc, device=device)), mmgl_factory)
    return BaselineTask(name, dynamic, torch.as_tensor(loader.mean_fc, device=device), args.batch_size)


def main():
    parser = training_parser("Matched baseline evaluation", "./checkpoints")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--models", nargs="+", choices=BASELINE_MODELS)
    selection.add_argument("--table2", action="store_true", help="All 15 methods, requiring an MMGL adapter")
    parser.add_argument("--mmgl_factory", help="Import path module:callable for an external MMGL model")
    args = parser.parse_args()
    models = TABLE2 if args.table2 else (args.models or FMRI)
    if len(models) != len(set(models)):
        parser.error("Specify each model once")
    factory = resolve_mmgl(args.mmgl_factory) if "mmgl" in models else None
    loader, dynamic, sc, labels, splits, device = prepare(args)
    directory = output_path(args, args.ckpt_path / "baselines")
    if args.table2:
        directory /= "table2"
    elif args.models:
        directory /= "selected"
    frames = []
    for name in models:
        task = make_baseline(name, loader, dynamic, sc, device, args, factory)
        frames.append(evaluate(task, labels, splits, args, directory / name))
        del task
    report(frames, directory)


if __name__ == "__main__":
    main()
