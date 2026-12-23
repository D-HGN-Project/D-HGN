"""Train a transductive D-HGN or a matched control on the ADNI folds."""
import numpy as np
import torch
from torch.nn import functional as F

from dhgn_model import create_dhgn_model
from training import evaluate, output_path, prepare, report, training_parser


class PopulationTask:
    def __init__(self, variant, dynamic_fc, sc, demographics, args):
        self.name = variant or "D-HGN"
        self.dynamic_fc = dynamic_fc
        self.device = dynamic_fc.device
        self.batch_size = args.batch_size
        self.top_k = None if variant in ("w/o Graph", "fMRI-only") else args.top_k
        self.modal = demographics if variant in ("w/o SC", "w/o SC + Attention") else sc
        self.config = dict(
            ablation=variant, num_rois=dynamic_fc.shape[-1], num_windows=dynamic_fc.shape[1],
            st_output_dim=192, sc_hidden_dim=96, sc_output_dim=48,
            population_hidden_dim=96, num_gnn_layers=3, top_k=args.top_k, dropout=0.3,
        )
        self.class_weights = dynamic_fc.new_tensor([0.96, 1.05])

    def build_model(self):
        return create_dhgn_model(self.config)

    def embeddings(self, model):
        # The image batches are only for feature extraction. Propagate on one
        # population graph with every subject present, including unlabeled nodes.
        return model.encode_population(self.dynamic_fc, self.modal, batch_size=self.batch_size)

    def train_epoch(self, model, optimizer, train, train_y):
        optimizer.zero_grad(set_to_none=True)
        features = self.embeddings(model)[train]
        targets = F.one_hot(train_y, num_classes=2).to(features.dtype)
        smoothed = 0.9 * targets + 0.1 / 2
        loss = F.cross_entropy(model.classify(features), smoothed, weight=self.class_weights)

        # Mix only labeled training nodes after propagation, preserving the graph.
        lam = np.random.beta(0.4, 0.4)
        perm = torch.randperm(len(train), device=self.device)
        mixed = lam * features + (1 - lam) * features[perm]
        mixed_y = lam * targets + (1 - lam) * targets[perm]
        mix_loss = F.cross_entropy(model.classify(mixed), mixed_y, weight=self.class_weights)
        (loss + 0.3 * mix_loss).backward()
        optimizer.step()

    def predict(self, model, indices):
        return model.classify(self.embeddings(model)[indices])


def run_population(variants, experiment):
    parser = training_parser(f"D-HGN {experiment}", "./checkpoints/dhgn")
    parser.add_argument("--top_k", type=int, default=10, help="Other participants per node before symmetrization")
    args = parser.parse_args()
    loader, dynamic, sc, labels, splits, device = prepare(args)
    if not 0 < args.top_k < len(labels):
        parser.error("top_k must be positive and smaller than the cohort")
    dynamic = torch.as_tensor(dynamic, device=device)
    sc = torch.as_tensor(sc, device=device)
    demographics = torch.as_tensor(loader.non_imaging_data, device=device)
    directory = output_path(args, args.ckpt_path)
    if experiment != "main":
        directory = directory / experiment

    frames = []
    for variant in variants:
        task = PopulationTask(variant, dynamic, sc, demographics, args)
        slug = task.name.replace("w/o ", "without_").replace(" + ", "_").replace(" ", "_")
        output = directory if experiment == "main" else directory / slug
        frames.append(evaluate(task, labels, splits, args, output))
    report(frames, directory)


if __name__ == "__main__":
    run_population([None], "main")
