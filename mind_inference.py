"""Inductive, one-way queries against one frozen full-cohort ADNI graph."""
import torch
from torch.nn import functional as F


class FrozenADNIReference:
    """Per-checkpoint cache. Rebuild after any change of model, seed or split."""

    @torch.inference_mode()
    def __init__(self, model, adni_fc, adni_sc, train_indices, batch_size=16):
        if model.ablation is not None or not model.use_sc or model.modal_processor.top_k != 10:
            raise ValueError("Expected the full D-HGN with a top-10 structural graph")
        if adni_fc.shape != (218, 71, 90, 90) or adni_sc.shape != (218, 90, 90):
            raise ValueError("Expected the complete ADNI AAL90 reference cohort")
        train = torch.as_tensor(train_indices, dtype=torch.long, device=adni_fc.device)
        if (train.ndim != 1 or not 10 <= len(train) < len(adni_fc)
                or train.unique().numel() != len(train)
                or train.min() < 0 or train.max() >= len(adni_fc)):
            raise ValueError("Expected distinct, in-range training indices for this fold")

        self.model = model.eval().requires_grad_(False)
        self.graph = model.population_graph_classifier
        # The regular forward path builds the symmetrized graph on ALL 218 nodes.
        # Mask only the direct query candidates, never the reference propagation.
        nodes, adjacency, _, structural = model._population_inputs(adni_fc, adni_sc, batch_size)
        layers = self.graph.propagate(nodes, adjacency)
        # Query layer l reads the reference INPUT of layer l, not its output.
        self.inputs = (nodes, *layers[:-1])
        self.train = train
        self.descriptors = F.normalize(structural[train], dim=1)
        self.degree = (adjacency + torch.eye(
            len(nodes), dtype=adjacency.dtype, device=adjacency.device
        )).sum(dim=1)

    @torch.inference_mode()
    def query_weights(self, sc):
        """Return global ADNI row indices, their normalized weights and the self-weight."""
        if sc.shape != (1, 90, 90):
            raise ValueError("Supply a single AAL90 structural matrix with a batch dimension")
        embedding = self.model.modal_processor.encoder(sc.flatten(1))
        similarity = (F.normalize(embedding, dim=1) @ self.descriptors.T).clamp_min(0)
        weights, local = similarity[0].topk(10)
        neighbors = self.train[local]
        # The ADNI degrees already include their unit loops. No reverse edges.
        query_degree = 1.0 + weights.sum()
        incoming = weights / torch.sqrt(query_degree * self.degree[neighbors])
        return neighbors, incoming, query_degree.reciprocal()

    @torch.inference_mode()
    def predict_one(self, fc, sc):
        """Return the positive-class probability for one independent MiND participant."""
        if self.model.training or fc.shape != (1, 71, 90, 90):
            raise ValueError("Expected evaluation mode and one [1, 71, 90, 90] query")
        neighbors, incoming, self_weight = self.query_weights(sc)
        x = self.model.dynamic_imaging_pathway(fc)
        outputs = []
        for i, reference in enumerate(self.inputs):
            # Bottom row of [[P_R, 0], [a_q.T, b_q]]. No writes to the ADNI cache.
            messages = incoming.unsqueeze(0) @ reference[neighbors] + self_weight * x
            x = self.graph.update_layer(i, messages, x)
            outputs.append(x)
        logits = self.model.classify(self.graph.fuse(outputs))
        return logits.softmax(dim=1)[0, 1]
