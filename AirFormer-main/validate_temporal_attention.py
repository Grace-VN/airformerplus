import torch
from src.layers.temporal_attention import AdaptiveTemporalAttention

m = AdaptiveTemporalAttention(dim=32, heads=2, window_size=6, device='cpu')
x = torch.randn(2, 32, 10, 6)
out = m(x)
print(out.shape)
