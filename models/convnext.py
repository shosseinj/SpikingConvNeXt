# Copyright (c) Meta Platforms, Inc. and affiliates.

# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import *
from timm.models import register_model 
import warnings
warnings.filterwarnings('ignore', message=r'Overwriting .* in registry')
warnings.filterwarnings('ignore', category=FutureWarning, module='torch.cuda')
warnings.filterwarnings('ignore', message='Overwriting convnext_tiny in registry')
warnings.filterwarnings('ignore', message='Overwriting convnext_small in registry')
warnings.filterwarnings('ignore', message='Overwriting convnext_base in registry')
warnings.filterwarnings('ignore', message='Overwriting convnext_large in registry')
warnings.filterwarnings('ignore', message='Overwriting convnext_xlarge in registry')
warnings.filterwarnings('ignore')
warnings.filterwarnings('ignore', message=r'Overwriting .* in registry')


# def call_spiking_torch(tj, W, D_i, t_min_prev, t_min, t_max, B=1.0):
#     """
#     Paper's Equation (6): 
#     B_i * t_i^(n) = B_i * t_min^(n) + τ_c * θ_i^(n) - Σ_j W_ij (t_min^(n) - t_j^(n-1))
#     """
#     # Ensure all tensors are on the same device
#     device = tj.device
    
#     # threshold Eq. 18
#     threshold = t_max - t_min - D_i.to(device)

#     # ensure floating dtype
#     tj = tj.to(W.dtype)
#     threshold = threshold.to(W.dtype)

#     # compute ti = (tj - t_min) @ W + threshold + t_min
#     delta = tj - t_min.to(device)
#     ti = torch.matmul(delta, W.to(device)) + threshold + t_min.to(device)

#     # clamp to t_max
#     ti = torch.where(ti < t_max.to(device), ti, t_max.to(device))
#     ti = torch.clamp(ti, min=t_min.to(device))
    
#     return ti




# class Block(nn.Module):
#     r""" ConvNeXt Block. There are two equivalent implementations:
#     (1) DwConv -> LayerNorm (channels_first) -> 1x1 Conv -> Relu -> 1x1 Conv; all in (N, C, H, W)
#     (2) DwConv -> Permute to (N, H, W, C); LayerNorm (channels_last) -> Linear -> Relu -> Linear; Permute back
#     We use (2) as we find it slightly faster in PyTorch
    
#     Args:
#         dim (int): Number of input channels.
#         drop_path (float): Stochastic depth rate. Default: 0.0
#         layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
#     """
#     def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6):
#         super().__init__()
#         self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim) # depthwise conv
#         # self.norm = LayerNorm(dim, eps=1e-6)
#         self.pwconv1 = nn.Linear(dim, 4 * dim) # pointwise/1x1 convs, implemented with linear layers
#         self.act = nn.Relu()
#         self.pwconv2 = nn.Linear(4 * dim, dim)
#         self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)), 
#                                     requires_grad=True) if layer_scale_init_value > 0 else None
#         self.drop_path =  nn.Identity()

#     def forward(self, x):
#         input = x
#         x = self.dwconv(x)
#         x = x.permute(0, 2, 3, 1) # (N, C, H, W) -> (N, H, W, C)
#         # x = self.norm(x)
#         x = self.pwconv1(x)
#         x = self.act(x)
#         x = self.pwconv2(x)
#         # if self.gamma is not None:
#         #     x = self.gamma * x
#         x = x.permute(0, 3, 1, 2) # (N, H, W, C) -> (N, C, H, W)

#         x = input + self.drop_path(x)
#         return x

#     def get_sparsity(self):
#         """Calculate sparsity for each sub-layer in this block"""
#         sparsity_dict = {}
        
#         # Depthwise conv sparsity
#         dwconv_weights = self.dwconv.weight.data
#         dwconv_zeros = (dwconv_weights == 0).sum().item()
#         dwconv_total = dwconv_weights.numel()
#         sparsity_dict['dwconv'] = dwconv_zeros / dwconv_total if dwconv_total > 0 else 0.0
        
#         # First pointwise conv sparsity
#         pwconv1_weights = self.pwconv1.weight.data
#         pwconv1_zeros = (pwconv1_weights == 0).sum().item()
#         pwconv1_total = pwconv1_weights.numel()
#         sparsity_dict['pwconv1'] = pwconv1_zeros / pwconv1_total if pwconv1_total > 0 else 0.0
        
#         # Second pointwise conv sparsity
#         pwconv2_weights = self.pwconv2.weight.data
#         pwconv2_zeros = (pwconv2_weights == 0).sum().item()
#         pwconv2_total = pwconv2_weights.numel()
#         sparsity_dict['pwconv2'] = pwconv2_zeros / pwconv2_total if pwconv2_total > 0 else 0.0
        
#         # Average sparsity for this block
#         sparsity_dict['block_avg'] = (sparsity_dict['dwconv'] + sparsity_dict['pwconv1'] + sparsity_dict['pwconv2']) / 3
        
#         return sparsity_dict

    
    
    
# class ConvNeXt(nn.Module):
#     r""" ConvNeXt
#         A PyTorch impl of : `A ConvNet for the 2020s`  -
#           https://arxiv.org/pdf/2201.03545.pdf

#     Args:
#         in_chans (int): Number of input image channels. Default: 3
#         num_classes (int): Number of classes for classification head. Default: 1000
#         depths (tuple(int)): Number of blocks at each stage. Default: [3, 3, 9, 3]
#         dims (int): Feature dimension at each stage. Default: [96, 192, 384, 768]
#         drop_path_rate (float): Stochastic depth rate. Default: 0.
#         layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
#         head_init_scale (float): Init scaling value for classifier weights and biases. Default: 1.
#     """
#     # def __init__(self, in_chans=3, num_classes=1000, 
#     #              depths=[3, 3, 9, 3], dims=[96, 192, 384, 768], drop_path_rate=0., 
#     #              layer_scale_init_value=1e-6, head_init_scale=1.,
#     #              ):
#     def __init__(self, in_chans=3, num_classes=1000, depths=(3, 3, 9, 3),
#                  dims=(96, 192, 384, 768), drop_path_rate=0.,
#                  head_init_scale=1., layer_scale_init_value=1e-6, **kwargs):
#         # ----- timm ≥ 0.9 compatibility -----
#         # ----- timm ≥ 0.9 passes this key; ignore it -----
#         kwargs.pop('pretrained_cfg', None)
#         super().__init__()

#         self.downsample_layers = nn.ModuleList() # stem and 3 intermediate downsampling conv layers
#         stem = nn.Sequential(
#             nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
#             # LayerNorm(dims[0], eps=1e-6, data_format="channels_first")
#         )
#         self.downsample_layers.append(stem)
#         for i in range(3):
#             downsample_layer = nn.Sequential(
#                     # LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
#                     nn.Conv2d(dims[i], dims[i+1], kernel_size=2, stride=2),
#             )
#             self.downsample_layers.append(downsample_layer)

#         self.stages = nn.ModuleList() # 4 feature resolution stages, each consisting of multiple residual blocks
#         dp_rates=[x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))] 
#         cur = 0
#         for i in range(4):
#             stage = nn.Sequential(
#                 *[Block(dim=dims[i], drop_path=dp_rates[cur + j], 
#                 layer_scale_init_value=layer_scale_init_value) for j in range(depths[i])]
#             )
#             self.stages.append(stage)
#             cur += depths[i]

#         # self.norm = nn.LayerNorm(dims[-1], eps=1e-6) # final norm layer
#         self.head = nn.Linear(dims[-1], num_classes)

#         self.apply(self._init_weights)
#         self.head.weight.data.mul_(head_init_scale)
#         self.head.bias.data.mul_(head_init_scale)




def call_spiking_torch_identity_st(tj, W, t_min, t_max):
    """
    TTFS identity: ReLU(x) → t_out = t_max - relu((t_in - t_min) @ W)
    Positive activation (W·x > 0) → earlier spike (t_out < t_max)
    Negative/zero activation → silent neuron (t_out = t_max)
    """
    delta = tj - t_min
    linear = torch.matmul(delta, W)
    
    # ReLU equivalent: only positive activations reduce spike time
    ti_raw = t_max - torch.relu(linear)
    
    # Clamp to valid range
    ti = torch.clamp(ti_raw, min=t_min, max=t_max)
    
    # Straight-through estimator
    ti = ti_raw + (ti - ti_raw).detach()
    
    return ti


# class SpikingBlock(nn.Module):
#     def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6,
#                  t_min=0.0, t_max=1.0,
#                  force_positive_weights=False, init_delay=0.0):
#         super().__init__()

#         # ----- Layers -----
#         self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
#         self.pw1 = nn.Linear(dim, 4 * dim)
#         self.pw2 = nn.Linear(4 * dim, dim)
#         self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim)) \
#                      if layer_scale_init_value > 0 else None
#         self.drop_path = nn.Identity()

#         # ----- Spiking parameters -----
#         self.force_positive_weights = force_positive_weights
#         self.t_min = float(t_min)
#         self.t_max = float(t_max)

#         self.D_mid = nn.Parameter(torch.zeros(4 * dim))
#         self.D_out = nn.Parameter(torch.zeros(dim))
#         self.residual_alpha = nn.Parameter(torch.tensor(0.0))

#         # Initialize delays (paper uses small positive values)
#         with torch.no_grad():
#             self.D_mid.data.fill_(0.05)
#             self.D_out.data.fill_(0.05)
        
#         # Register buffers for device compatibility
#         self.register_buffer('t_min_tensor', torch.tensor(t_min))
#         self.register_buffer('t_max_tensor', torch.tensor(t_max))

  
#     def forward(self, tj):
#         # Depthwise conv on spike times
#         x = self.dwconv(tj)
#         N, C, H, W = x.shape
#         x_flat = x.permute(0, 2, 3, 1).reshape(-1, C)

#         # First pointwise conv (expansion) - NO ACTIVATION
#         W1 = (torch.relu(self.pw1.weight) if self.force_positive_weights else self.pw1.weight).t().contiguous()
#         D_mid = torch.clamp(torch.relu(self.D_mid), max=0.9 * (self.t_max - self.t_min))
#         t_min = self.t_min_tensor.to(device=tj.device, dtype=tj.dtype)
#         t_max = self.t_max_tensor.to(device=tj.device, dtype=tj.dtype)
        
#         # First TTFS transformation
#         t_mid = call_spiking_torch(x_flat, W1, D_mid, None, t_min, t_max)
        
#         # Second pointwise conv (projection)
#         W2 = (torch.relu(self.pw2.weight) if self.force_positive_weights else self.pw2.weight).t().contiguous()
#         D_out = torch.clamp(torch.relu(self.D_out), max=0.9 * (self.t_max - self.t_min))
#         t_out = call_spiking_torch(t_mid, W2, D_out, None, t_min, t_max)

#         # Reshape and residual (take minimum spike time)
#         t_out = t_out.view(N, H, W, -1).permute(0, 3, 1, 2).contiguous()
#         # out = torch.minimum(tj, t_out)
#         # out = t_out

#                 # Learn which one is more important
#         alpha = torch.sigmoid(self.residual_alpha)
#         out = alpha * torch.minimum(tj, t_out) + (1 - alpha) * torch.maximum(tj, t_out)

#         self.latest_spike = out
#         return out

import torch.nn.functional as F



# class SpikingDownsample(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=2, stride=2,
#                  t_min=0.0, t_max=1.0, init_delay=0.0, gain_init=0.05, bias=False):
#         super().__init__()
#         self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, bias=bias)
#         self.t_min = float(t_min)
#         self.t_max = float(t_max)
        
#         # Register buffers for device compatibility
#         self.register_buffer('t_min_tensor', torch.tensor(t_min))
#         self.register_buffer('t_max_tensor', torch.tensor(t_max))

#     def forward(self, tj):
#         N, C_in, H, W = tj.shape
#         kh, kw = self.conv.kernel_size[0], self.conv.kernel_size[1]

#         # Extract patches
#         patches = F.unfold(tj, kernel_size=(kh, kw), stride=self.conv.stride[0])
#         H_out = (H - kh) // self.conv.stride[0] + 1
#         W_out = (W - kw) // self.conv.stride[1] + 1
#         in_features = C_in * kh * kw
#         patches_flat = patches.transpose(1, 2).contiguous().view(-1, in_features)

#         # Weight matrix
#         W_mat = self.conv.weight.view(self.conv.out_channels, -1).t()

#         # TTFS mapping with B=1 (identity) - FIX: Create D_i on same device
#         D_i = torch.zeros(self.conv.out_channels, device=tj.device, dtype=tj.dtype)
#         t_min = self.t_min_tensor.to(device=tj.device, dtype=tj.dtype)
#         t_max = self.t_max_tensor.to(device=tj.device, dtype=tj.dtype)

#         t_out_flat = call_spiking_torch(patches_flat, W_mat, D_i, None, t_min, t_max)

#         # Reshape back
#         t_out = t_out_flat.view(N, H_out, W_out, self.conv.out_channels)
#         t_out = t_out.permute(0, 3, 1, 2).contiguous()
#         return t_out
    





class BlockReLU(nn.Module):
    """Block without biases, with ReLU – matches TTFS B=1 mapping."""
    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.pwconv1 = nn.Linear(dim, 4 * dim, bias=False)   # NO bias
        self.act = nn.ReLU()
        self.pwconv2 = nn.Linear(4 * dim, dim, bias=False)   # NO bias
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim)) \
                     if layer_scale_init_value > 0 else None
        self.drop_path = nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)
        x = input + self.drop_path(x)
        return x


class ConvNeXtANN(nn.Module):
    """ANN that exactly matches the B=1 TTFS identity SNN (no biases anywhere)."""
    def __init__(self, in_chans=3, num_classes=10,
                 depths=(2, 2, 4, 2),
                 dims=(64, 128, 256, 512),
                 drop_path_rate=0.1,
                 layer_scale_init_value=1e-6,
                 head_init_scale=1.0, **kwargs):
        super().__init__()

        # Downsample layers: pure convolution, NO bias, NO BN, NO activation
        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(
            nn.Conv2d(in_chans, dims[0], kernel_size=3, stride=2, padding=1, bias=False)
        )
        for i in range(3):
            self.downsample_layers.append(
                nn.Conv2d(dims[i], dims[i+1], kernel_size=2, stride=2, bias=False)
            )

        # Stages with BlockReLU (no biases inside)
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        self.stages = nn.ModuleList()
        for i in range(4):
            stage = nn.Sequential(
                *[BlockReLU(dim=dims[i], drop_path=dp_rates[cur + j],
                            layer_scale_init_value=layer_scale_init_value)
                  for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        # Head: NO bias for perfect TTFS match
        self.head = nn.Linear(dims[-1], num_classes, bias=False)

        self.apply(self._init_weights)
        self.head.weight.data.mul_(head_init_scale)
        # No head.bias to scale since there is no bias

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
        x = x.mean([-2, -1])  # Global average pooling
        x = self.head(x)      # No negative sign!
        return x


@register_model
def convnext_ann_matched(pretrained=False, **kwargs):
    """Entry for timm registry – perfect TTFS match."""
    kwargs.setdefault('dims', (64, 128, 256, 512))
    kwargs.setdefault('depths', (2, 2, 4, 2))
    model = ConvNeXtANN(**kwargs)
    return model





# class ConvNeXtSpiking(nn.Module):
#     def __init__(self, in_chans=3, num_classes=10, 
#                 #  depths=(3, 3, 9, 3),
#                 #  dims=(96, 192, 384, 768),
#                 dims=(64, 128, 256, 512),
# depths=(2, 2, 4, 2),
#                  drop_path_rate=0.,
#                  head_init_scale=1., layer_scale_init_value=1e-6,
#                  t_min=0.0, t_max=1.0,
#                  force_positive_weights=False,
#                  init_delay=0.0,
#                  stage_delays=None,
#                  **kwargs):
#         kwargs.pop('pretrained_cfg', None)
#         super().__init__()

#         self.t_min = float(t_min)
#         self.t_max = float(t_max)
#         self.force_positive_weights = force_positive_weights
#         self.init_delay = init_delay
#         self.stage_delays = stage_delays

#         # ---- Down‑sample layers (ALL SPIKING!) ----
#         self.downsample_layers = nn.ModuleList()

#         # Stem: 3 -> dims[0], kernel 3, stride 2 (better for CIFAR)
#         self.downsample_layers.append(
#             SpikingDownsample(in_channels=in_chans, out_channels=dims[0],
#                               kernel_size=3, stride=2,
#                               t_min=t_min, t_max=t_max,
#                               init_delay=init_delay)
#         )
        
#         # Intermediate downsamplers
#         for i in range(3):
#             self.downsample_layers.append(
#                 SpikingDownsample(in_channels=dims[i], out_channels=dims[i+1],
#                                   kernel_size=2, stride=2,
#                                   t_min=t_min, t_max=t_max,
#                                   init_delay=init_delay)
#             )

#         # ---- Stages (spiking blocks) ----
#         dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
#         cur = 0
#         self.stages = nn.ModuleList()
#         for i in range(4):
#             blocks = []
#             for j in range(depths[i]):
#                 blk = SpikingBlock(dim=dims[i],
#                                    drop_path=dp_rates[cur+j],
#                                    layer_scale_init_value=layer_scale_init_value,
#                                    t_min=t_min, t_max=t_max,
#                                    force_positive_weights=force_positive_weights,
#                                    init_delay=init_delay)
#                 blocks.append(blk)
#             self.stages.append(nn.Sequential(*blocks))
#             cur += depths[i]

#         # ---- Classification head ----
#         self.head = nn.Linear(dims[-1], num_classes)

#         # Weight initialisation
#         self.head.weight.data.mul_(head_init_scale)
#         self.head.bias.data.mul_(head_init_scale)

#     def _init_weights(self, m):
#         if isinstance(m, (nn.Conv2d, nn.Linear)):
#             nn.init.trunc_normal_(m.weight, std=0.02)
#             if m.bias is not None:
#                 nn.init.constant_(m.bias, 0)
#         elif isinstance(m, nn.LayerNorm):
#             nn.init.constant_(m.bias, 0)
#             nn.init.constant_(m.weight, 1.0)

#     def forward_features(self, x_t):
#         # x_t: spike times tensor (N, C_in, H, W)
#         for i in range(4):
#             x_t = self.downsample_layers[i](x_t)
#             x_t = self.stages[i](x_t)
#         x_pool = x_t.mean([-2, -1])  # global pool
#         return x_pool

#     def forward(self, x):
#         # Convert input to spike times (bright = early spike)
#         spike_times = self.t_max * (1 - x)
#         spike_times = torch.clamp(spike_times, self.t_min, self.t_max)
        
#         x_pool = self.forward_features(spike_times)
#         logits = self.head(x_pool)  # earlier spike -> higher score
#         return logits
    












































# class ConvNeXtSpikingB1(nn.Module):
#     """
#     Pure B=1 spiking ConvNeXt - matches paper's exact mapping
#     NO extra parameters, NO delays, NO learnable residuals
#     """
#     def __init__(self, in_chans=3, num_classes=10, 
#                  dims=(64, 128, 256, 512),
#                  depths=(2, 2, 4, 2),
#                  drop_path_rate=0.,
#                  head_init_scale=1., layer_scale_init_value=1e-6,
#                  t_min=0.0, t_max=1.0,
#                  force_positive_weights=False,
#                  **kwargs):
#         super().__init__()

#         self.t_min = float(t_min)
#         self.t_max = float(t_max)
#         self.force_positive_weights = force_positive_weights

#         # ---- Downsample layers (PURE B=1) ----
#         self.downsample_layers = nn.ModuleList()

#         # Stem: kernel 3, stride 2
#         self.downsample_layers.append(
#             SpikingDownsampleB1(in_channels=in_chans, out_channels=dims[0],
#                                 kernel_size=3, stride=2,
#                                 t_min=t_min, t_max=t_max)
#         )
        
#         # Intermediate downsamplers
#         for i in range(3):
#             self.downsample_layers.append(
#                 SpikingDownsampleB1(in_channels=dims[i], out_channels=dims[i+1],
#                                     kernel_size=2, stride=2,
#                                     t_min=t_min, t_max=t_max)
#             )

#         # ---- Stages (PURE B=1 blocks) ----
#         dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
#         cur = 0
#         self.stages = nn.ModuleList()
#         for i in range(4):
#             blocks = []
#             for j in range(depths[i]):
#                 blk = SpikingBlockB1(dim=dims[i],
#                                      drop_path=dp_rates[cur+j],
#                                      layer_scale_init_value=layer_scale_init_value,
#                                      t_min=t_min, t_max=t_max,
#                                      force_positive_weights=force_positive_weights)
#                 blocks.append(blk)
#             self.stages.append(nn.Sequential(*blocks))
#             cur += depths[i]

#         # ---- Classification head ----
#         self.head = nn.Linear(dims[-1], num_classes)
#         self.head.weight.data.mul_(head_init_scale)
#         self.head.bias.data.mul_(head_init_scale)

#     def forward_features(self, x_t):
#         for i in range(4):
#             x_t = self.downsample_layers[i](x_t)
#             x_t = self.stages[i](x_t)
#         x_pool = x_t.mean([-2, -1])
#         return x_pool

#     def forward(self, x):
#         # Convert input to spike times (bright = early spike)
#         spike_times = self.t_max * (1 - x)
#         spike_times = torch.clamp(spike_times, self.t_min, self.t_max)
        
#         x_pool = self.forward_features(spike_times)
#         logits = self.head(-x_pool)
#         return logits
    



# class SpikingDownsampleB1(nn.Module):
#     """
#     Pure B=1 spiking downsampling - NO delays
#     """
#     def __init__(self, in_channels, out_channels, kernel_size=2, stride=2,
#                  t_min=0.0, t_max=1.0, bias=False):
#         super().__init__()
#         self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, bias=bias)
#         self.t_min = float(t_min)
#         self.t_max = float(t_max)
        
#         self.register_buffer('t_min_tensor', torch.tensor(t_min))
#         self.register_buffer('t_max_tensor', torch.tensor(t_max))

#     def forward(self, tj):
#         N, C_in, H, W = tj.shape
#         kh, kw = self.conv.kernel_size[0], self.conv.kernel_size[1]

#         # Extract patches
#         patches = F.unfold(tj, kernel_size=(kh, kw), stride=self.conv.stride[0])
#         H_out = (H - kh) // self.conv.stride[0] + 1
#         W_out = (W - kw) // self.conv.stride[1] + 1
#         in_features = C_in * kh * kw
#         patches_flat = patches.transpose(1, 2).contiguous().view(-1, in_features)

#         # Weight matrix
#         W_mat = self.conv.weight.view(self.conv.out_channels, -1).t()

#         # TTFS mapping with B=1, NO delays
#         t_min = self.t_min_tensor.to(device=tj.device, dtype=tj.dtype)
#         t_max = self.t_max_tensor.to(device=tj.device, dtype=tj.dtype)
        
#         t_out_flat = call_spiking_torch_b1(patches_flat, W_mat, t_min, t_max)

#         # Reshape back
#         t_out = t_out_flat.view(N, H_out, W_out, self.conv.out_channels)
#         t_out = t_out.permute(0, 3, 1, 2).contiguous()
#         return t_out
    

# def call_spiking_torch_b1(tj, W, t_min, t_max):
#     """
#     Paper's exact B=1 TTFS transformation.
#     NO delays, NO extra parameters.
    
#     Equation: t_out = (t_in - t_min) @ W + t_min + (t_max - t_min)
#     But with threshold to ensure firing within [t_min, t_max]
#     """
#     # Compute output spike times
#     # This is the core TTFS transformation
#     delta = tj - t_min
#     ti = torch.matmul(delta, W) + t_min
    
#     # Add the threshold (t_max - t_min) to ensure firing before t_max
#     # This is the "bias" term in ReLU: b = (t_max - t_min)
#     ti = ti + (t_max - t_min)
    
#     # Clamp to valid range
#     ti = torch.where(ti < t_max, ti, t_max)
#     ti = torch.clamp(ti, min=t_min)
    
#     return ti




# class SpikingBlockB1(nn.Module):
#     """
#     Pure B=1 spiking block - NO extra parameters (D_mid, D_out)
#     Matches paper's exact identity mapping
#     """
#     def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6,
#                  t_min=0.0, t_max=1.0,
#                  force_positive_weights=False):
#         super().__init__()

#         # ----- Layers (same as ANN) -----
#         self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
#         self.pw1 = nn.Linear(dim, 4 * dim)
#         self.pw2 = nn.Linear(4 * dim, dim)
#         self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim)) \
#                      if layer_scale_init_value > 0 else None
#         self.drop_path = nn.Identity()

#         # ----- Spiking parameters (B=1, no delays!) -----
#         self.force_positive_weights = force_positive_weights
#         self.t_min = float(t_min)
#         self.t_max = float(t_max)
#         self.residual_alpha = nn.Parameter(torch.tensor(0.0))
#         # Register buffers for device compatibility
#         self.register_buffer('t_min_tensor', torch.tensor(t_min))
#         self.register_buffer('t_max_tensor', torch.tensor(t_max))

#     def forward(self, tj):
#         # Depthwise conv
#         x = self.dwconv(tj)
#         N, C, H, W = x.shape
#         x_flat = x.permute(0, 2, 3, 1).reshape(-1, C)

#         # First pointwise conv (expansion) - NO ACTIVATION, NO DELAYS
#         W1 = (torch.relu(self.pw1.weight) if self.force_positive_weights else self.pw1.weight).t().contiguous()
#         t_min = self.t_min_tensor.to(device=tj.device, dtype=tj.dtype)
#         t_max = self.t_max_tensor.to(device=tj.device, dtype=tj.dtype)
        
#         # TTFS transformation with B=1, D_i=0 (NO DELAYS!)
#         t_mid = call_spiking_torch_b1(x_flat, W1, t_min, t_max)
        
#         # Second pointwise conv (projection)
#         W2 = (torch.relu(self.pw2.weight) if self.force_positive_weights else self.pw2.weight).t().contiguous()
#         t_out = call_spiking_torch_b1(t_mid, W2, t_min, t_max)

#         # Reshape
#         t_out = t_out.view(N, H, W, -1).permute(0, 3, 1, 2).contiguous()
        
#         # NO explicit residual - paper's B=1 model
#         # The TTFS dynamics themselves handle information flow
#         # out = torch.minimum(tj, t_out)
#         # out = t_out
#         alpha = torch.sigmoid(self.residual_alpha)
        
#         # Option 1: Weighted average (smooth transition)
#         out = alpha * tj + (1 - alpha) * t_out
        
#         # Option 2: MIN with learnable threshold (more spike-like)
#         # threshold = alpha * self.t_max  # Learnable threshold
#         # out = torch.where(tj < threshold, tj, t_out)
        
#         # Clamp to valid time range
#         out = torch.clamp(out, min=t_min, max=t_max)
        
#         self.latest_spike = out
#         return out
    
################ jafari

# def call_spiking_torch_identity(tj, W, t_min, t_max):
#     """
#     Paper's EXACT identity mapping.
#     No delays, no extra parameters.
    
#     Maps: ReLU(x) = max(0, x)  →  t_out = min(t_max, max(t_min, (t_in - t_min) @ W + t_min + (t_max - t_min)))
#     """
#     # Compute: (t_in - t_min) @ W
#     delta = tj - t_min
#     linear = torch.matmul(delta, W)
    
#     # Add bias: t_min + (t_max - t_min) = t_max
#     ti = linear + t_max
    
#     # Clamp to [t_min, t_max] (this is the ReLU equivalent)
#     ti = torch.clamp(ti, min=t_min, max=t_max)
    
#     return ti



# class SpikingBlockIdentity(nn.Module):
#     """
#     EXACT identity mapping from ANN to SNN.
#     NO delays, NO D_mid, NO D_out, NO residual.
#     Matches paper's B=1 model.
#     """
#     def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6,
#                  t_min=0.0, t_max=1.0,
#                  force_positive_weights=False):
#         super().__init__()

#         # ----- Layers (same as ANN) -----
#         self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
#         self.pw1 = nn.Linear(dim, 4 * dim)
#         self.pw2 = nn.Linear(4 * dim, dim)
#         self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim)) \
#                      if layer_scale_init_value > 0 else None
#         self.drop_path = nn.Identity()

#         # ----- Spiking parameters (NO delays!) -----
#         self.force_positive_weights = force_positive_weights
#         self.t_min = float(t_min)
#         self.t_max = float(t_max)
        
#         # Register buffers
#         self.register_buffer('t_min_tensor', torch.tensor(t_min))
#         self.register_buffer('t_max_tensor', torch.tensor(t_max))

#     def forward(self, tj):
#         # Save input for residual
#         input_tj = tj
        
#         # Depthwise conv on spike times
#         x = self.dwconv(tj)
#         N, C, H, W = x.shape
#         x_flat = x.permute(0, 2, 3, 1).reshape(-1, C)

#         # First pointwise conv (expansion)
#         t_min = self.t_min_tensor.to(device=tj.device, dtype=tj.dtype)
#         t_max = self.t_max_tensor.to(device=tj.device, dtype=tj.dtype)
        
#         W1 = (torch.relu(self.pw1.weight) if self.force_positive_weights else self.pw1.weight).t().contiguous()
#         t_mid = call_spiking_torch_identity_st(x_flat, W1, t_min, t_max)
        
#         # Second pointwise conv (projection)
#         W2 = (torch.relu(self.pw2.weight) if self.force_positive_weights else self.pw2.weight).t().contiguous()
#         t_out = call_spiking_torch_identity_st(t_mid, W2, t_min, t_max)

#         # Reshape
#         t_out = t_out.view(N, H, W, -1).permute(0, 3, 1, 2).contiguous()
        
#         # Apply gamma: interpolate between skip and residual
#         # For small gamma: output ≈ input (skip connection dominates)
#         # For gamma ≈ 1: output ≈ residual (full block output)
#         if self.gamma is not None:
#             gamma_scale = self.gamma.view(1, -1, 1, 1)
#             # Blend between skip (input_tj) and residual (t_out)
#             out = gamma_scale * t_out + (1 - gamma_scale) * input_tj
#         else:
#             out = t_out
        
#         self.latest_spike = out
#         return out


# class SpikingDownsampleIdentity(nn.Module):
#     """
#     Identity mapping for downsampling - NO delays.
#     """
#     def __init__(self, in_channels, out_channels, kernel_size=2, stride=2,
#                  t_min=0.0, t_max=1.0, bias=False):
#         super().__init__()
#         self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, bias=bias)
#         self.t_min = float(t_min)
#         self.t_max = float(t_max)
        
#         self.register_buffer('t_min_tensor', torch.tensor(t_min))
#         self.register_buffer('t_max_tensor', torch.tensor(t_max))

#     def forward(self, tj):
#         N, C_in, H, W = tj.shape
#         kh, kw = self.conv.kernel_size[0], self.conv.kernel_size[1]

#         # Extract patches
#         patches = F.unfold(tj, kernel_size=(kh, kw), stride=self.conv.stride[0])
#         H_out = (H - kh) // self.conv.stride[0] + 1
#         W_out = (W - kw) // self.conv.stride[1] + 1
#         in_features = C_in * kh * kw
#         patches_flat = patches.transpose(1, 2).contiguous().view(-1, in_features)

#         # Weight matrix
#         W_mat = self.conv.weight.view(self.conv.out_channels, -1).t()

#         # Identity mapping
#         t_min = self.t_min_tensor.to(device=tj.device, dtype=tj.dtype)
#         t_max = self.t_max_tensor.to(device=tj.device, dtype=tj.dtype)
        
#         t_out_flat = call_spiking_torch_identity_st(patches_flat, W_mat, t_min, t_max)

#         # Reshape back
#         t_out = t_out_flat.view(N, H_out, W_out, self.conv.out_channels)
#         t_out = t_out.permute(0, 3, 1, 2).contiguous()
#         return t_out
    
# class ConvNeXtSpikingIdentity(nn.Module):
#     """
#     EXACT paper's B=1 identity mapping.
#     NO delays, NO residuals, NO extra parameters.
#     Should give 70-80% zero-shot accuracy with pretrained ANN weights.
#     """
#     def __init__(self, in_chans=3, num_classes=10, 
#                  dims=(64, 128, 256, 512),
#                  depths=(2, 2, 4, 2),
#                  drop_path_rate=0.,
#                  head_init_scale=1., layer_scale_init_value=1e-6,
#                  t_min=0.0, t_max=1.0,
#                  force_positive_weights=False,
#                  **kwargs):
#         super().__init__()

#         self.t_min = float(t_min)
#         self.t_max = float(t_max)
#         self.force_positive_weights = force_positive_weights

#         # Downsample layers
#         self.downsample_layers = nn.ModuleList()

#         # Stem
#         self.downsample_layers.append(
#             SpikingDownsampleIdentity(in_channels=in_chans, out_channels=dims[0],
#                                       kernel_size=3, stride=2,
#                                       t_min=t_min, t_max=t_max)
#         )
        
#         # Intermediate downsamplers
#         for i in range(3):
#             self.downsample_layers.append(
#                 SpikingDownsampleIdentity(in_channels=dims[i], out_channels=dims[i+1],
#                                           kernel_size=2, stride=2,
#                                           t_min=t_min, t_max=t_max)
#             )

#         # Stages
#         dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
#         cur = 0
#         self.stages = nn.ModuleList()
#         for i in range(4):
#             blocks = []
#             for j in range(depths[i]):
#                 blk = SpikingBlockIdentity(dim=dims[i],
#                                            drop_path=dp_rates[cur+j],
#                                            layer_scale_init_value=layer_scale_init_value,
#                                            t_min=t_min, t_max=t_max,
#                                            force_positive_weights=force_positive_weights)
#                 blocks.append(blk)
#             self.stages.append(nn.Sequential(*blocks))
#             cur += depths[i]

#         # Head
#         self.head = nn.Linear(dims[-1], num_classes, bias=False)

#     def forward_features(self, x_t):
#         for i in range(4):
#             x_t = self.downsample_layers[i](x_t)
#             x_t = self.stages[i](x_t)
#         x_pool = x_t.mean([-2, -1])
#         return x_pool

#     def forward(self, x):
#         spike_times = self.t_max * (1 - x)
#         spike_times = torch.clamp(spike_times, self.t_min, self.t_max)
        
#         x_pool = self.forward_features(spike_times)
#         logits = self.head(-x_pool)
#         return logits
   






