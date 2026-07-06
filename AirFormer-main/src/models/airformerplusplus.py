import torch
import torch.nn as nn
import torch.nn.functional as F
from src.base.model import BaseModel
from src.layers.embedding import AirEmbedding
import numpy as np

# Import new components
from src.layers.spatial_attention import AdaptiveSectorMSA
from src.layers.temporal_attention import AdaptiveTemporalAttention
from src.layers.stochastics_layers import (
    HierarchicalStochasticModel, 
    HierarchicalKLLoss,
    LatentLayer
)


class AirFormerPlusPlus(BaseModel):
    """
    AirFormer++ - Improved hierarchical air quality forecasting
    
    Key improvements over AirFormer:
    1. Adaptive spatial attention (learnable sector assignment)
    2. Learnable temporal attention (adaptive window sizes)
    3. Hierarchical VAE (2→4→8→16 dim scaling)
    4. Per-level KL loss + decorrelation penalty
    5. Multi-temporal fusion head
    
    Research contribution focus:
    - Hierarchical uncertainty quantification
    - Data-driven spatial-temporal dependencies
    - Multi-scale latent variable modeling
    """
    
    def __init__(self,
                 # Existing parameters
                 dropout=0.3,
                 spatial_flag=True,
                 stochastic_flag=True,
                 hidden_channels=32,
                 end_channels=512,
                 blocks=4,
                 mlp_expansion=2,
                 num_heads=2,
                 dartboard=0,
                 
                 # NEW: Hierarchical parameters
                 use_hierarchical_latent=True,
                 base_latent_dim=2,
                 latent_growth_factor=2.0,
                 
                 # NEW: Adaptive parameters
                 num_sectors=17,
                 use_adaptive_spatial=True,
                 use_adaptive_temporal=True,
                 
                 **args):
        
        super(AirFormerPlusPlus, self).__init__(**args)
        
        # Store configuration
        self.dropout = dropout
        self.blocks = blocks
        self.spatial_flag = spatial_flag
        self.stochastic_flag = stochastic_flag
        self.hidden_channels = hidden_channels
        
        # NEW configuration
        self.use_hierarchical_latent = use_hierarchical_latent
        self.base_latent_dim = base_latent_dim
        self.latent_growth_factor = latent_growth_factor
        self.use_adaptive_spatial = use_adaptive_spatial
        self.use_adaptive_temporal = use_adaptive_temporal
        
        # Build layers
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn = nn.ModuleList()
        self.s_modules = nn.ModuleList()
        self.t_modules = nn.ModuleList()
        
        # Embedding
        self.embedding_air = AirEmbedding()
        
        # Start convolution
        self.start_conv = nn.Conv2d(
            in_channels=self.input_dim,
            out_channels=hidden_channels,
            kernel_size=(1, 1)
        )
        
        # Spatial-temporal blocks
        for b in range(blocks):
            window_size = self.seq_len // 2 ** (blocks - b - 1)
            
            # Temporal module
            if self.use_adaptive_temporal:
                self.t_modules.append(AdaptiveTemporalAttention(
                    dim=hidden_channels,
                    heads=num_heads,
                    window_size=window_size,
                    dropout=dropout,
                    device=self.device,
                    learnable_window=True  # NEW
                ))
        
            # Spatial module
            if self.spatial_flag:
                if self.use_adaptive_spatial:
                    self.s_modules.append(AdaptiveSectorMSA(  # NEW
                        dim=hidden_channels,
                        heads=num_heads,
                        num_sectors=num_sectors,
                        feature_dim=hidden_channels,
                        temperature=0.5
                    ))
            else:
                self.residual_convs.append(
                    nn.Conv1d(hidden_channels, hidden_channels, (1, 1))
                )
            
            self.bn.append(nn.BatchNorm2d(hidden_channels))
        
        # Stochastic model
        if stochastic_flag:
            if use_hierarchical_latent:
                # NEW: Hierarchical VAE
                self.generative_model = HierarchicalStochasticModel(
                    dm_dim=hidden_channels,
                    base_latent_dim=base_latent_dim,
                    num_blocks=blocks,
                    growth_factor=latent_growth_factor
                )
                self.inference_model = HierarchicalStochasticModel(
                    dm_dim=hidden_channels,
                    base_latent_dim=base_latent_dim,
                    num_blocks=blocks,
                    growth_factor=latent_growth_factor
                )
                
                # Calculate total latent dimension
                self.total_latent_dim = sum([
                    int(base_latent_dim * (latent_growth_factor ** i))
                    for i in range(blocks)
                ])
                
                # KL loss with decorrelation
                self.kl_loss_fn = HierarchicalKLLoss(num_blocks=blocks)
            
            # Reconstruction model
            self.reconstruction_model = nn.Sequential(
                nn.Conv2d(hidden_channels*blocks, end_channels, (1, 1), bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(end_channels, self.input_dim, (1, 1), bias=True)
            )
        
        # Decoder layers
        if self.stochastic_flag:
            input_to_decoder = hidden_channels*blocks + self.total_latent_dim + 4
        else:
            input_to_decoder = hidden_channels*blocks
        
        # NEW: Multi-temporal fusion head
        self.end_conv_1 = nn.Conv2d(
            in_channels=input_to_decoder,
            out_channels=end_channels,
            kernel_size=(1, 1),
            bias=True
        )
        self.end_conv_2 = nn.Conv2d(
            in_channels=end_channels,
            out_channels=self.horizon * self.output_dim,
            kernel_size=(1, 1),
            bias=True
        )
        
        # For backward compatibility with original architecture
        self.get_dartboard_info(dartboard)
    
    def get_dartboard_info(self, dartboard):
        """Load dartboard assignment if using original DS-MSA"""
        if not self.use_adaptive_spatial:
            dartboard_map = {
                0: '50-200', 1: '50-200-500', 2: '50', 3: '25-100-250'
            }
            path_assignment = f'data/local_partition/{dartboard_map[dartboard]}/assignment.npy'
            path_mask = f'data/local_partition/{dartboard_map[dartboard]}/mask.npy'
            
            self.assignment = torch.from_numpy(np.load(path_assignment)).float().to(self.device)
            self.mask = torch.from_numpy(np.load(path_mask)).bool().to(self.device)
        else:
            self.assignment = None
            self.mask = None
    
    def forward(self, inputs, supports=None):
        """
        Forward pass through AirFormer++
        
        Args:
            inputs: [b, t, n, c] air quality features
            supports: adjacency matrices (for compatibility)
        
        Returns:
            If stochastic:
                x_hat: prediction [b, horizon, n, 1]
                x_rec: reconstruction [b, t, n, c]
                kl_loss: scalar or dict
            Else:
                x_hat: prediction [b, horizon, n, 1]
        """
        
        # Embedding
        x_embed = self.embedding_air(inputs[..., 11:15].long())
        x = torch.cat((inputs[..., :11], x_embed, inputs[..., 15:]), -1)
        
        # Permute to [b, c, n, t]
        x = x.permute(0, 3, 2, 1)
        x = self.start_conv(x)
        
        d = []  # Deterministic states
        
        # Spatial-temporal blocks
        for i in range(self.blocks):
            if self.spatial_flag:
                x = self.s_modules[i](x)
            else:
                x = self.residual_convs[i](x)
            
            x = self.t_modules[i](x)
            x = self.bn[i](x)
            d.append(x)
        
        d = torch.stack(d)  # [num_blocks, b, c, n, t]
        
        # Stochastic modeling
        if self.stochastic_flag:
            # Shift for generative model
            d_shift = [(nn.functional.pad(d[i], pad=(1, 0))[..., :-1])
                       for i in range(len(d))]
            d_shift = torch.stack(d_shift)
            
            # Models
            if self.use_hierarchical_latent:
                z_p, mu_p, sigma_p = self.generative_model(d_shift)
                z_q, mu_q, sigma_q = self.inference_model(d)
                
                # Hierarchical KL loss
                kl_loss, kl_dict = self.kl_loss_fn(mu_q, sigma_q, mu_p, sigma_p, z_q)
            else:
                z_p, mu_p, sigma_p = self.generative_model(d_shift)
                z_q, mu_q, sigma_q = self.inference_model(d)
                
                # Original KL loss
                p = torch.distributions.Normal(mu_p, sigma_p)
                q = torch.distributions.Normal(mu_q, sigma_q)
                kl_loss = torch.distributions.kl_divergence(q, p).mean() * 10
                kl_dict = {'kl': kl_loss.item()}
            
            # Reconstruction
            reconstruction_input = torch.cat([d[i] for i in range(d.shape[0])], dim=1)
            expected_in = self.reconstruction_model[0].in_channels
            if reconstruction_input.shape[1] != expected_in:
                if reconstruction_input.shape[1] < expected_in:
                    pad = torch.zeros(
                        reconstruction_input.shape[0],
                        expected_in - reconstruction_input.shape[1],
                        *reconstruction_input.shape[2:],
                        device=reconstruction_input.device,
                        dtype=reconstruction_input.dtype,
                    )
                    reconstruction_input = torch.cat([reconstruction_input, pad], dim=1)
                else:
                    reconstruction_input = reconstruction_input[:, :expected_in]
            x_rec = self.reconstruction_model(reconstruction_input)
            x_rec = x_rec.permute(0, 3, 2, 1)  # Back to [b, t, n, c]
            
            # Reshape for prediction
            num_blocks, B, C, N, T = d.shape
            d_flat = d.permute(1, 0, 2, 3, 4).reshape(B, -1, N, T)
            
            # Hierarchical reshape
            if self.use_hierarchical_latent:
                z_q_flat = []
                for i in range(num_blocks):
                    latent_i = z_q[i]  # [b, latent_dim_i, n, t]
                    z_q_flat.append(latent_i)
                z_q_cat = torch.cat(z_q_flat, dim=1)
            else:
                z_q_flat = z_q.permute(1, 0, 2, 3, 4).reshape(B, -1, N, T)
                z_q_cat = z_q_flat
            
            # Multi-temporal fusion
            d_1h = d_flat[..., -1:].mean(dim=1, keepdim=True)
            d_6h = d_flat[..., -6:].mean(dim=3, keepdim=True).mean(dim=1, keepdim=True)
            d_12h = d_flat[..., -12:].mean(dim=3, keepdim=True).mean(dim=1, keepdim=True)
            d_24h = d_flat.mean(dim=3, keepdim=True).mean(dim=1, keepdim=True)
            
            x_hat = torch.cat([
                d_flat[..., -1:],
                z_q_cat[..., -1:],
                d_1h, d_6h, d_12h, d_24h
            ], dim=1)
            
            x_hat = F.relu(self.end_conv_1(x_hat))
            x_hat = self.end_conv_2(x_hat)
            
            return x_hat, x_rec, kl_loss
        
        else:
            # No stochastic modeling
            num_blocks, B, C, N, T = d.shape
            d = d.permute(1, 0, 2, 3, 4).reshape(B, -1, N, T)
            x_hat = F.relu(self.end_conv_1(d[..., -1:]))
            x_hat = self.end_conv_2(x_hat)
            return x_hat