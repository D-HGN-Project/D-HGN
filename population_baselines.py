"""Reference population GCNs for matched-cohort comparisons.

The multiview reference is an independent architecture, not an MMGL port.
Inputs cover the full cohort. Supervision and split selection live in the trainer.
"""
import torch
from torch import nn
from torch.nn import functional as F


def _cosine(features):
    unit = F.normalize(features, dim=1)
    return (unit @ unit.T).clamp_min(0)


def _propagation(similarity):
    """Ten other participants per row, symmetric weights and unit self-loops."""
    n = similarity.size(0)
    diagonal = torch.eye(n, device=similarity.device, dtype=torch.bool)
    candidates = similarity.masked_fill(diagonal, -torch.inf)
    # Age and sex can produce exact ties. Use a fixed label-blind ordering
    # instead of preferring earlier rows in diagnosis-grouped manifests.
    order = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(similarity.device)
    ranks = candidates[:, order].argsort(dim=1, descending=True, stable=True)
    indices = order[ranks[:, :min(10, n - 1)]]
    weights = similarity.gather(1, indices)
    directed = torch.zeros_like(similarity).scatter(1, indices, weights)
    graph = (directed + directed.T) * 0.5 + diagonal.to(similarity.dtype)
    scale = graph.sum(dim=1).rsqrt()
    return scale[:, None] * graph * scale[None, :]


class _PopulationGCN(nn.Module):
    def __init__(self, width, *, early_fusion):
        super().__init__()
        self.early_fusion = early_fusion
        self.hidden = nn.Linear(2 * width if early_fusion else width, 64)
        self.dropout = nn.Dropout(0.3)
        self.output = nn.Linear(64, 2)

    def forward(self, fc, sc, demographics):
        if self.early_fusion:
            x = torch.cat((fc, sc), dim=1)
            similarity = _cosine(x)
        else:
            x = fc
            age_z, sex = demographics.unbind(dim=1)
            age_sim = torch.exp(-0.5 * (age_z[:, None] - age_z[None, :]).square())
            sex_match = sex[:, None] == sex[None, :]
            similarity = (age_sim + sex_match.to(age_sim.dtype)) * 0.5
        graph = _propagation(similarity)
        h = self.dropout(F.relu(self.hidden(graph @ x)))
        return self.output(graph @ h)


class _LearnedView(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.ReLU())
        self.projection = nn.Linear(64, 64)

    def forward(self, x):
        features = self.encoder(x)
        graph = _propagation(_cosine(features))
        return F.relu(self.projection(graph @ features))


class _MultiviewReference(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.functional = _LearnedView(width)
        self.structural = _LearnedView(width)
        self.gate = nn.Linear(128, 2)
        self.output = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, 2))

    def forward(self, fc, sc, demographics):
        views = torch.stack((self.functional(fc), self.structural(sc)), dim=1)
        weights = self.gate(views.flatten(1)).softmax(dim=1)
        fused = (views * weights.unsqueeze(-1)).sum(dim=1)
        return self.output(fused)


class _ConnectivityInputs(nn.Module):
    """Use each unordered ROI pair once, omitting the diagonal."""

    def __init__(self, model, num_rois, use_sc):
        super().__init__()
        self.model = model
        self.use_sc = use_sc
        self.register_buffer("edges", torch.triu_indices(num_rois, num_rois, offset=1))

    def forward(self, mean_fc, sc, demographics):
        row, col = self.edges
        functional = mean_fc[:, row, col]
        structural = sc[:, row, col] if self.use_sc else None
        return self.model(functional, structural, demographics)


def create_population_baseline(name, num_rois):
    """Map mean Fisher z, subject-normalized SC and [age z, sex] to two logits."""
    width = num_rois * (num_rois - 1) // 2
    if name == "multiview_ref":
        model = _MultiviewReference(width)
    elif name in ("phenotypic_pop_gcn", "early_fusion_gcn"):
        model = _PopulationGCN(width, early_fusion=name == "early_fusion_gcn")
    else:
        raise ValueError(f"Unknown population baseline: {name}")
    return _ConnectivityInputs(model, num_rois, use_sc=name != "phenotypic_pop_gcn")
