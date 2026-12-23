"""
多模态通路 (Multimodal Pathway)
支持: SC矩阵 (DTI结构连接) 或 非成像数据 (年龄+性别)
用于构建群体图的邻接矩阵
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _topk_graph(features, k, *, demographic=False):
    """Keep off-diagonal neighbours and gradients through their cosine weights."""
    if k < 1:
        raise ValueError("top_k must be positive")
    unit = F.normalize(features, p=2, dim=1)
    similarity = unit @ unit.T
    if not demographic:
        similarity = similarity.clamp_min(0)

    n = features.size(0)
    diagonal = torch.eye(n, device=features.device, dtype=torch.bool)
    weights, indices = similarity.masked_fill(diagonal, -torch.inf).topk(
        min(k, n - 1), dim=1
    )
    directed = torch.zeros_like(similarity).scatter(1, indices, weights)
    adjacency = (directed + directed.T) / 2
    if demographic:
        adjacency = adjacency.clamp_min(0)
        maximum = adjacency.max()
        adjacency = adjacency / torch.where(maximum > 0, maximum, torch.ones_like(maximum))
    return adjacency


class SCProcessor(nn.Module):
    """SC矩阵处理器 - 基于DTI结构连接矩阵计算被试相似度"""
    
    def __init__(self, num_rois=90, hidden_dim=96, output_dim=48, dropout=0.3, top_k=10):
        """
        Args:
            num_rois: ROI数量 (AAL90=90)
            hidden_dim: 隐藏层维度
            output_dim: 输出特征维度
            dropout: dropout比率
        """
        super(SCProcessor, self).__init__()
        
        self.num_rois = num_rois
        self.top_k = top_k
        self.input_dim = num_rois * num_rois  # 90*90 = 8100
        self.output_dim = output_dim
        
        # SC矩阵展平后通过MLP降维
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
            nn.LayerNorm(output_dim)
        )
        
    def forward(self, sc_batch):
        if sc_batch.ndim != 3 or sc_batch.shape[1:] != (self.num_rois, self.num_rois):
            raise ValueError("Expected one square structural matrix per participant")
        features = self.encoder(sc_batch.flatten(start_dim=1))
        return features, self.compute_topk_similarity(features)

    def compute_topk_similarity(self, features, k=None):
        return _topk_graph(features, self.top_k if k is None else k)


class NonImagingProcessor(nn.Module):
    """非成像数据处理器 (备用) - 基于年龄+性别"""

    def __init__(self,
                 input_dim=2,  # 年龄 + 性别
                 hidden_dims=(64, 128, 64),
                 dropout=0.3,
                 top_k=10):
        super(NonImagingProcessor, self).__init__()

        self.top_k = top_k
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        self.mlp = nn.Sequential(*layers)
        self.output_dim = hidden_dims[-1]

    def forward(self, non_imaging_data):
        if non_imaging_data.ndim != 2:
            raise ValueError("Expected one demographic vector per participant")
        features = self.mlp(non_imaging_data)
        return features, self.compute_topk_similarity(features)

    def compute_topk_similarity(self, features, k=None):
        return _topk_graph(features, self.top_k if k is None else k, demographic=True)


# 统一接口
def create_modal_processor(use_sc=True, **kwargs):
    """
    创建模态处理器
    Args:
        use_sc: 是否使用SC矩阵模式
    Returns:
        processor: SCProcessor 或 NonImagingProcessor
    """
    if use_sc:
        return SCProcessor(**kwargs)
    else:
        return NonImagingProcessor(**kwargs)
