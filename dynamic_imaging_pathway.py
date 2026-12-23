"""
时空特征提取器 (Spatio-Temporal Feature Extractor)
D-HGN框架的动态成像通路核心模块
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadTemporalAttention(nn.Module):
    """
    Multi-Head Attention for temporal aggregation
    每个头关注不同的时间依赖模式
    """
    def __init__(self, hidden_dim, num_heads=4, dropout=0.3):
        super(MultiHeadTemporalAttention, self).__init__()
        if num_heads < 1 or hidden_dim % num_heads:
            raise ValueError("The flattened window width must be divisible by num_heads")
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        # Query, Key, Value projections
        self.q_linear = nn.Linear(hidden_dim, hidden_dim)
        self.k_linear = nn.Linear(hidden_dim, hidden_dim)
        self.v_linear = nn.Linear(hidden_dim, hidden_dim)
        
        # Output projection
        self.out_linear = nn.Linear(hidden_dim, hidden_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
    
    def forward(self, x):
        """
        Args:
            x: [batch_size, num_windows, hidden_dim]
        Returns:
            output: [batch_size, hidden_dim]
            weights: attention weights for visualization (optional)
        """
        batch_size, num_windows, _ = x.shape
        
        # Linear projections and reshape to [batch, heads, time, head_dim]
        Q = self.q_linear(x).view(batch_size, num_windows, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_linear(x).view(batch_size, num_windows, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_linear(x).view(batch_size, num_windows, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        # [batch, heads, time, time]
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn_weights = F.softmax(scores, dim=-1)
        # Average over heads and queries to get the mass received by each key.
        avg_weights = attn_weights.mean(dim=(1, 2)).unsqueeze(-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        # [batch, heads, time, head_dim]
        attn_output = torch.matmul(attn_weights, V)
        
        # Concatenate heads
        # [batch, time, hidden_dim]
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, num_windows, self.hidden_dim)
        
        # Global pooling: average over time
        output = attn_output.mean(dim=1)  # [batch, hidden_dim]
        
        # Final projection
        output = self.out_linear(output)
        
        return output, avg_weights


class SpatioTemporalExtractor(nn.Module):
    """Project each window, aggregate over time, then embed each participant."""

    def __init__(self, num_rois=90, roi_feature_dim=90, spatial_hidden_dim=64,
                 temporal_hidden_dim=192, output_dim=192, gat_heads=4,
                 gru_layers=2, dropout=0.3, ablation=None):
        super().__init__()
        self.num_rois = num_rois
        self.output_dim = output_dim
        self.ablation = ablation
        self.use_spatial = ablation != 'w/o Spatial'
        self.use_attention = ablation not in ('w/o Attention', 'w/o SC + Attention')

        # Keep legacy constructor arguments for old plotting configurations.
        # The window width follows the actual feature map, including for other atlases.
        if self.use_spatial:
            self.spatial_extractor = nn.Sequential(
                nn.Conv1d(num_rois, 64, kernel_size=1),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Conv1d(64, 128, kernel_size=1),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.temporal_dim = 128 * num_rois
        else:
            self.temporal_dim = num_rois * num_rois

        if self.use_attention:
            self.temporal_attention = MultiHeadTemporalAttention(
                hidden_dim=self.temporal_dim, num_heads=gat_heads, dropout=dropout
            )
        self.projection = nn.Sequential(
            nn.Linear(self.temporal_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, dynamic_fc, return_attention=False):
        if dynamic_fc.ndim == 3:
            dynamic_fc = dynamic_fc.unsqueeze(0)
        if dynamic_fc.ndim != 4 or dynamic_fc.shape[-2:] != (self.num_rois, self.num_rois):
            raise ValueError("Expected dFC with shape [participants, windows, ROIs, ROIs]")

        batch, windows = dynamic_fc.shape[:2]
        maps = dynamic_fc.flatten(0, 1)
        if self.use_spatial:
            maps = self.spatial_extractor(maps)
        sequence = maps.reshape(batch, windows, self.temporal_dim)
        if self.use_attention:
            pooled, weights = self.temporal_attention(sequence)
        else:
            pooled, weights = sequence.mean(dim=1), None
        features = self.projection(pooled)
        return (features, weights) if return_attention else features


if __name__ == "__main__":
    # 测试
    print("测试Attention版特征提取器...")
    model = SpatioTemporalExtractor()
    x = torch.randn(2, 71, 90, 90) # Batch=2
    out = model(x)
    print(f"输入: {x.shape}")
    print(f"输出: {out.shape}")
