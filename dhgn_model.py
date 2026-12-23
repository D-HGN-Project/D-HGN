"""
D-HGN (Dynamic Hierarchical Graph Network) 完整模型
整合动态成像通路、SC结构连接通路和群体图分类器
支持: fMRI (DFC) + DTI (SC) 多模态融合
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from dynamic_imaging_pathway import SpatioTemporalExtractor
from structural_connectivity_pathway import SCProcessor, NonImagingProcessor
from population_graph_classifier import SimplifiedPopulationClassifier


class SimpleMLP(nn.Module):
    """Simple MLP classifier for w/o Graph ablation"""
    def __init__(self, input_dim, hidden_dim, num_classes, dropout=0.5):
        super(SimpleMLP, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
    def forward(self, x, adj=None):
        return self.fc(x)


class DHGN(nn.Module):
    """Participant features and a single full-cohort graph for each forward pass."""

    def __init__(
        self,
        num_rois=90,
        num_windows=71,
        num_classes=2,
        spatial_hidden_dim=64,
        temporal_hidden_dim=192,
        st_output_dim=192,
        use_sc=True,
        sc_hidden_dim=96,
        sc_output_dim=48,
        non_imaging_dim=2,
        non_imaging_hidden=(64, 128, 64),
        population_hidden_dim=96,
        num_gnn_layers=3,
        dropout=0.3,
        ablation=None,
        top_k=10,
        num_heads=4,
    ):
        super().__init__()
        if ablation == 'w/o fMRI':
            ablation = 'DTI-only'
        if ablation not in (None, 'w/o SC', 'w/o Attention', 'w/o SC + Attention',
                            'fMRI-only', 'w/o Graph', 'DTI-only', 'w/o Spatial'):
            raise ValueError(f"Unknown ablation: {ablation}")
        self.ablation = ablation
        self.st_output_dim = st_output_dim
        self.num_windows = num_windows
        if ablation == 'DTI-only':
            self.sc_feature_proj = nn.Sequential(
                nn.Linear(num_rois * num_rois, 512),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(512, st_output_dim),
                nn.ReLU(),
            )
        else:
            self.dynamic_imaging_pathway = SpatioTemporalExtractor(
                num_rois=num_rois,
                spatial_hidden_dim=spatial_hidden_dim,
                temporal_hidden_dim=temporal_hidden_dim,
                output_dim=st_output_dim,
                gat_heads=num_heads,
                dropout=dropout,
                ablation=ablation,
            )

        # Only instantiate encoders used by the chosen graph and node features.
        if ablation in ('w/o Graph', 'fMRI-only'):
            self.modal_processor = None
        elif ablation in ('w/o SC', 'w/o SC + Attention') or not use_sc:
            if ablation == 'DTI-only':
                raise ValueError("DTI-only requires structural connectivity")
            self.modal_processor = NonImagingProcessor(
                input_dim=non_imaging_dim, hidden_dims=non_imaging_hidden,
                dropout=dropout, top_k=top_k,
            )
        else:
            self.modal_processor = SCProcessor(
                num_rois=num_rois, hidden_dim=sc_hidden_dim,
                output_dim=sc_output_dim, dropout=dropout, top_k=top_k,
            )
        self.use_sc = isinstance(self.modal_processor, SCProcessor)

        if ablation == 'w/o Graph':
            self.population_graph_classifier = SimpleMLP(
                st_output_dim, population_hidden_dim, num_classes, dropout
            )
        else:
            self.population_graph_classifier = SimplifiedPopulationClassifier(
                input_dim=st_output_dim, hidden_dim=population_hidden_dim,
                num_layers=num_gnn_layers, num_classes=num_classes, dropout=dropout,
            )

    def _population_inputs(self, dynamic_fc, modal, batch_size, return_attention=False):
        """Batch only the functional encoder. Preserve participant order and gradients."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        attention = None
        if self.ablation == 'DTI-only':
            nodes = self.sc_feature_proj(modal.flatten(start_dim=1))
        else:
            parts, weights = [], []
            # Manifests are grouped by diagnosis. Do not use that ordering to
            # form training batches for the spatial BatchNorm layers.
            order = torch.arange(len(dynamic_fc), device=dynamic_fc.device)
            if self.training:
                order = torch.randperm(len(dynamic_fc), device=dynamic_fc.device)
            for indices in order.split(batch_size):
                chunk = dynamic_fc.index_select(0, indices)
                if return_attention:
                    features, weight = self.dynamic_imaging_pathway(chunk, return_attention=True)
                    if weight is not None:
                        weights.append(weight)
                else:
                    features = self.dynamic_imaging_pathway(chunk)
                parts.append(features)
            # Restore the SC / demographic row order before building the graph.
            inverse = order.argsort()
            nodes = torch.cat(parts, dim=0)[inverse]
            if weights:
                attention = torch.cat(weights, dim=0)[inverse]

        n = nodes.size(0)
        descriptors, adjacency = None, None
        if self.ablation == 'fMRI-only':
            # Unit self-loops are added later, giving (I + 11^T / n) / 2.
            adjacency = nodes.new_full((n, n), 1.0 / n)
        elif self.modal_processor is not None:
            if modal is None or modal.size(0) != n:
                raise ValueError("Graph inputs must cover the same participants as the node features")
            descriptors, adjacency = self.modal_processor(modal)
        return nodes, adjacency, attention, descriptors

    def encode_population(self, dynamic_fc, modal, batch_size=16, *, return_attention=False):
        """Encode all nodes before selecting the training rows for latent Mixup."""
        nodes, adjacency, attention, _ = self._population_inputs(
            dynamic_fc, modal, batch_size, return_attention
        )
        if self.ablation == 'w/o Graph':
            fused = nodes
        else:
            fused = self.population_graph_classifier.encode(nodes, adjacency)
        return (fused, attention) if return_attention else fused

    def classify(self, embeddings):
        """Use the same head for original and mixed representations."""
        if self.ablation == 'w/o Graph':
            return self.population_graph_classifier(embeddings)
        return self.population_graph_classifier.classifier(embeddings)

    def forward(self, dynamic_fc_batch, modal_batch, return_attention=False):
        if return_attention:
            fused, weights = self.encode_population(
                dynamic_fc_batch, modal_batch, return_attention=True
            )
            logits = self.classify(fused)
            return (logits, weights) if weights is not None else logits
        return self.classify(self.encode_population(dynamic_fc_batch, modal_batch))

    def get_embeddings(self, dynamic_fc_batch, modal_batch):
        """Return node features before propagation and the unnormalized adjacency."""
        nodes, adjacency, _, _ = self._population_inputs(dynamic_fc_batch, modal_batch, 16)
        return nodes, adjacency


class DHGNWithAuxiliaryLoss(DHGN):
    """Optional contrastive projection on pre-propagation node features."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.projection_head = nn.Sequential(
            nn.Linear(self.st_output_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
        )

    def forward(self, dynamic_fc_batch, modal_batch, return_aux=False):
        nodes, adjacency, _, descriptors = self._population_inputs(
            dynamic_fc_batch, modal_batch, 16
        )
        logits = self.population_graph_classifier(nodes, adjacency)
        if return_aux:
            return logits, {
                'node_features': nodes,
                'modal_features': descriptors,
                'adj_matrix': adjacency,
                'projected_features': self.projection_head(nodes),
            }
        return logits

    def compute_contrastive_loss(self, features, labels, temperature=0.5):
        """
        计算对比学习损失（同类样本拉近，异类样本推远）
        
        Args:
            features: [batch_size, feature_dim]
            labels: [batch_size]
            temperature: 温度参数
            
        Returns:
            loss: 对比损失
        """
        # 归一化特征
        features = F.normalize(features, p=2, dim=1)
        
        # 计算相似度矩阵
        similarity_matrix = torch.mm(features, features.t()) / temperature
        
        # 构建正样本mask（同类别）
        labels = labels.unsqueeze(1)
        mask_positive = (labels == labels.t()).float()
        mask_positive.fill_diagonal_(0)  # 排除自己
        
        # 构建负样本mask（不同类别）
        mask_negative = 1 - mask_positive
        mask_negative.fill_diagonal_(0)
        
        # 计算对比损失
        exp_sim = torch.exp(similarity_matrix)
        
        # 对于每个样本，计算其与所有正样本的相似度 vs 所有负样本的相似度
        positive_sim = (exp_sim * mask_positive).sum(dim=1)
        negative_sim = (exp_sim * mask_negative).sum(dim=1)
        
        # 避免除零
        loss = -torch.log(positive_sim / (positive_sim + negative_sim + 1e-8))
        loss = loss.mean()
        
        return loss


def create_dhgn_model(config=None):
    """Create the full model or a specified control with shared defaults."""
    return DHGN(**(config or {}))
