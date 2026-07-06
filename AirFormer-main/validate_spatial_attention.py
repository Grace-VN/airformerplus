import torch
from src.layers.spatial_attention import AdaptiveSectorMSA

m = AdaptiveSectorMSA(dim=32, heads=4, num_sectors=17, feature_dim=32, temperature=0.5)
x = torch.randn(2, 32, 10, 6)
out = m(x)
print(out.shape)
