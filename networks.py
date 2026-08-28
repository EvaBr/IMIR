
#
# Implementation of several network architectures for IMIR
# Johan Ofverstedt, 2023
#

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# g-convolutions
import gconv 

# ------------------------------------------------------------------------------
# ResNet model
# ------------------------------------------------------------------------------
     
class ResLayer(nn.Module):
    def __init__(self, n_channels, kernel_size, conservation_bias = 1.0):
        super(ResLayer, self).__init__()
        
        self.n_channels = n_channels
        self.kernel_size = kernel_size
        self.bn = nn.BatchNorm2d(n_channels)
        self.mix_in = torch.nn.Parameter(torch.zeros(1, 1, 1, 1))
        self.mix_in.requires_grad=True
        self.conservation_bias = conservation_bias
        self.layer1 = nn.Conv2d(n_channels, n_channels, kernel_size=kernel_size, stride=1, padding=kernel_size//2, bias=False)
        self.layer2 = nn.Conv2d(n_channels, n_channels, kernel_size=1, stride=1, padding=0, bias=True)
        
    def forward(self, x):
        x_out = self.layer1(x)
        alpha = torch.sigmoid(self.mix_in-self.conservation_bias)
        x_out = F.leaky_relu(self.bn(x_out))
        x_out = self.layer2(x_out)
        x_out = alpha * x_out + (1.0-alpha) * x
        return x_out

class ResNetEncoder(nn.Module):
    def __init__(self, n_channels, n_inner_channels, n_out_channels, n_layers=30):
        super(ResNetEncoder, self).__init__()
        
        self.n_channels = n_channels
        self.n_inner_channels = n_inner_channels
        self.n_out_channels = n_out_channels
        self.n_layers = n_layers
        
        self.lays = [[nn.Conv2d(n_channels, n_inner_channels, kernel_size=1, stride=1, padding=0, bias=False)]] + [
            [ResLayer(n_inner_channels, kernel_size=3)] for i in range(n_layers)
        ] + [[nn.Conv2d(n_inner_channels, n_out_channels, kernel_size=1, stride=1, padding=0, bias=False)]]
        
        self.lays = [item for sublist in self.lays for item in sublist]
        self.layers = nn.Sequential(*self.lays)
        
    def forward(self, x):
        if x.requires_grad:
            x = torch.utils.checkpoint.checkpoint_sequential(self.layers, 1, x)            
        else:
            x = self.layers(x)
        
        intensity = torch.sigmoid(x)
        return x, intensity



# ------------------------------------------------------------------------------
# ResNet model with g-convolutions
# ------------------------------------------------------------------------------

class P4BatchNorm(nn.Module):
    def __init__(self, n_channels):
        super(P4BatchNorm, self).__init__()
        
        self.bn = nn.BatchNorm2d(n_channels, affine=False)
        
    def forward(self, x):
        ys = []
        for k in range(4):
            ys.append(self.bn(x[:, :, k, :, :]).unsqueeze(2))
        return torch.cat(ys, dim=2)

class ResLayerGConv(nn.Module):
    def __init__(self, n_channels, kernel_size, conservation_bias=1.0, is_first=False):
        super(ResLayerGConv, self).__init__()
        
        self.n_channels = n_channels
        self.kernel_size = kernel_size
        self.conservation_bias = conservation_bias
        self.is_first=is_first
        self.bn = P4BatchNorm(n_channels)
        self.mix_in = torch.nn.Parameter(torch.zeros(1, 1, 1, 1))
        self.mix_in.requires_grad=True
        if is_first:
            self.layer1 = gconv.ConvZ2P4(n_channels, n_channels, kernel_size, bias=True, stride=1, padding=kernel_size//2)
        else:
            self.layer1 = gconv.ConvP4(n_channels, n_channels, kernel_size, bias=True, stride=1, padding=kernel_size//2)
        self.layer2 = gconv.ConvP4(n_channels, n_channels, 1, bias=True, stride=1, padding=0)       
        
    def forward(self, x):
        x_out = self.layer1(x)
        x_out = F.leaky_relu(self.bn(x_out))
        x_out = self.layer2(x_out)
        
        if self.is_first == False:
            alpha = torch.sigmoid(self.mix_in-self.conservation_bias)
            x_out = alpha * x_out + (1-alpha) * x
                    
        return x_out
    
class GConvResNetEncoder(nn.Module):
    def __init__(self, n_channels, n_inner_channels, n_out_channels, n_layers=30):
        super(GConvResNetEncoder, self).__init__()
        
        assert(n_inner_channels % 4 == 0)
        
        self.n_channels = n_channels
        self.n_inner_channels = n_inner_channels
        self.n_out_channels = n_out_channels
        self.n_layers = n_layers
        
        self.lays = [[nn.Conv2d(n_channels, n_inner_channels//4, kernel_size=1, stride=1, padding=0, bias=False)]] + [
            [ResLayerGConv(n_inner_channels//4, kernel_size=3, is_first=i==0)] for i in range(n_layers)
        ] + [[gconv.MaxRotationPoolP4(), nn.Conv2d(n_inner_channels//4, n_out_channels, kernel_size=1, stride=1, padding=0, bias=False)]]
        
        self.lays = [item for sublist in self.lays for item in sublist]
        self.layers = nn.Sequential(*self.lays)
        
    def forward(self, x):
        if x.requires_grad:
            x = torch.utils.checkpoint.checkpoint_sequential(self.layers, 1, x)            
        else:
            x = self.layers(x)
        
        intensity = torch.sigmoid(x)
        return x, intensity
