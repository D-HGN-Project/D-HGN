"""Evaluate the supplied fMRI baselines using the same subjects and splits as D-HGN."""
import torch
from torch.nn import functional as F

from baseline_models import create_baseline_model
from training import evaluate, prepare, report, training_parser


STATIC = ("mlp", "brainnetcnn", "gcn", "gat", "diffpool", "graphsage", "gin")
BASELINE_MODELS = STATIC + ("lstm", "transformer", "stgcn", "tcn", "bilstm", "gru")


class BaselineTask:
    def __init__(self, name, dynamic, mean_fc, batch_size):
        self.name = name
        self.dynamic = dynamic
        self.mean_fc = mean_fc
        self.device = dynamic.device
        self.batch_size = batch_size

    def build_model(self):
        return create_baseline_model(self.name)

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


def main():
    parser = training_parser("Matched fMRI baseline evaluation", "./checkpoints")
    parser.add_argument("--models", nargs="+", choices=BASELINE_MODELS, default=BASELINE_MODELS)
    args = parser.parse_args()
    loader, dynamic, _, labels, splits, device = prepare(args)
    dynamic = torch.as_tensor(dynamic, device=device)
    mean_fc = torch.as_tensor(loader.mean_fc, device=device)
    directory = args.ckpt_path / "baselines" / "_vs_".join(args.groups)
    frames = []
    for name in args.models:
        task = BaselineTask(name, dynamic, mean_fc, args.batch_size)
        frames.append(evaluate(task, labels, splits, args, directory / name))
    report(frames, directory)


if __name__ == "__main__":
    main()
