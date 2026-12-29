"""Paper-structure reproduction of Li et al., TGRS 2024, 3401130.

This reimplementation follows Eqs. (3)-(7) and Figs. 2 and 4.
Channel widths, kernel size, and stack depth unspecified by the paper
are set by FastSSLConfig in fast_ssl_method.py.
"""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

PAPER_SHA256 = "C07FEA3C4B190BEC28DA91288344097B6D7C090F1B8CE8FEB25D4AD92B9E68C8"
DEFAULT_CHANNELS = (8, 16, 32, 64)


class PixelUnshuffle3D(nn.Module):
    def __init__(self, factor=2):
        super().__init__()
        self.factor = int(factor)
        if self.factor < 1:
            raise ValueError("factor must be positive")

    def forward(self, x):
        b, c, t, i, j = x.shape
        r = self.factor
        if t % r or i % r or j % r:
            raise ValueError("3D pixel unshuffle requires divisible dimensions")
        return x.reshape(b,c,t//r,r,i//r,r,j//r,r).permute(0,1,3,5,7,2,4,6).reshape(b,c*r**3,t//r,i//r,j//r)


class PixelShuffle3D(nn.Module):
    def __init__(self, factor=2):
        super().__init__()
        self.factor = int(factor)
        if self.factor < 1:
            raise ValueError("factor must be positive")

    def forward(self, x):
        b, c, t, i, j = x.shape
        r = self.factor
        if c % r**3:
            raise ValueError("3D pixel shuffle requires channels divisible by factor cubed")
        return x.reshape(b,c//r**3,r,r,r,t,i,j).permute(0,1,5,2,6,3,7,4).reshape(b,c//r**3,t*r,i*r,j*r)


class LightweightGatedConv3D(nn.Module):
    """Eq. (3): PReLU(F) * sigmoid(G) * ||1_g||_1 / (||G||_1+eps).

    One gate channel is broadcast to feature channels. The denominator uses
    raw G, literally as printed, not sigmoid(G). The unspecified norm axes are
    chosen as all spatial elements per sample; batch size is one in the recipe.
    """
    def __init__(self, cin, cout, kernel_size=3, eps=1e-8):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("same-size convolution requires odd kernel size")
        self.merged = nn.Conv3d(cin, cout+1, kernel_size, padding=kernel_size//2)
        self.activation = nn.PReLU(cout)
        self.eps = float(eps)

    def forward(self, x):
        merged = self.merged(x)
        gate, feature = merged[:, :1], merged[:, 1:]
        norm = gate.abs().sum(dim=(1,2,3,4), keepdim=True)
        count = math.prod(gate.shape[1:])
        return self.activation(feature) * torch.sigmoid(gate) * (count / (norm + self.eps))


class ComplexConv3D(nn.Module):
    """Eq. (5), with one complex bias applied after the four real products."""
    def __init__(self, cin, cout, kernel_size=3):
        super().__init__()
        self.real = nn.Conv3d(cin, cout, kernel_size, padding=kernel_size//2, bias=False)
        self.imag = nn.Conv3d(cin, cout, kernel_size, padding=kernel_size//2, bias=False)
        self.bias_real = nn.Parameter(torch.zeros(cout))
        self.bias_imag = nn.Parameter(torch.zeros(cout))

    def forward(self, x):
        if not x.is_complex():
            raise ValueError("complex convolution requires a complex tensor")
        real = self.real(x.real) - self.imag(x.imag) + self.bias_real[None,:,None,None,None]
        imag = self.real(x.imag) + self.imag(x.real) + self.bias_imag[None,:,None,None,None]
        return torch.complex(real, imag)


class ComplexPReLU(nn.Module):
    """Eq. (6); independent channel-wise real/imaginary slopes are an assumption."""
    def __init__(self, channels):
        super().__init__()
        self.real = nn.PReLU(channels)
        self.imag = nn.PReLU(channels)

    def forward(self, x):
        return torch.complex(self.real(x.real), self.imag(x.imag))


def conv_prelu(cin, cout, kernel_size=3):
    return nn.Sequential(nn.Conv3d(cin,cout,kernel_size,padding=kernel_size//2), nn.PReLU(cout))


class GlobalLocalResidual3D(nn.Module):
    """Fig. 2: global FFT branch + local branch, concatenate, add identity."""
    def __init__(self, channels, depth=2, kernel_size=3):
        super().__init__()
        if channels % 2 or channels < 2 or depth < 1:
            raise ValueError("global/local concatenation needs even channels and positive depth")
        half = channels // 2
        global_layers, local_layers = [], []
        for layer in range(depth):
            cin = channels if layer == 0 else half
            global_layers.extend((ComplexConv3D(cin,half,kernel_size),ComplexPReLU(half)))
            local_layers.append(conv_prelu(cin,half,kernel_size))
        self.global_branch = nn.Sequential(*global_layers)
        self.local_branch = nn.Sequential(*local_layers)

    def forward(self, x):
        spectrum = torch.fft.rfftn(x, dim=(-3,-2,-1), norm="backward")
        spectrum = self.global_branch(spectrum)
        global_feature = torch.fft.irfftn(spectrum, s=x.shape[-3:], dim=(-3,-2,-1), norm="backward")
        local_feature = self.local_branch(x)
        return x + torch.cat((global_feature, local_feature), dim=1)


class FastSSLNet(nn.Module):
    """Fig. 4 topology; channel allocation is a declared reproduction assumption.

    Input is one amplitude channel, without an appended observation-mask channel.
    Three gated downsamplers use 3D pixel unshuffle, followed by three GL residual
    blocks. Decoder skip joins concatenate encoder features. Right-zero padding
    to multiples of eight is cropped away at output (paper padding unspecified).
    """
    def __init__(self, channels=DEFAULT_CHANNELS, global_depth=2, kernel_size=3):
        super().__init__()
        channels = tuple(map(int, channels))
        if len(channels) != 4 or min(channels) < 1 or channels[-1] % 2 or kernel_size % 2 != 1:
            raise ValueError("invalid channel/kernel configuration")
        c0,c1,c2,c3 = channels
        self.channels, self.global_depth, self.kernel_size = channels, int(global_depth), int(kernel_size)
        lg = lambda a,b: LightweightGatedConv3D(a,b,kernel_size)
        self.stem = lg(1,c0)
        self.encoder1 = nn.Sequential(PixelUnshuffle3D(),lg(8*c0,c1),lg(c1,c1))
        self.encoder2 = nn.Sequential(PixelUnshuffle3D(),lg(8*c1,c2),lg(c2,c2))
        self.encoder3 = nn.Sequential(PixelUnshuffle3D(),lg(8*c2,c3))
        self.body = nn.Sequential(*(GlobalLocalResidual3D(c3,global_depth,kernel_size) for _ in range(3)))
        self.up3 = nn.Sequential(conv_prelu(c3,8*c2,kernel_size),PixelShuffle3D())
        self.decoder2 = nn.Sequential(conv_prelu(2*c2,2*c2,kernel_size),conv_prelu(2*c2,8*c1,kernel_size),PixelShuffle3D())
        self.decoder1 = nn.Sequential(conv_prelu(2*c1,2*c1,kernel_size),conv_prelu(2*c1,8*c0,kernel_size),PixelShuffle3D())
        self.head = nn.Sequential(conv_prelu(c0,c0,kernel_size),nn.Conv3d(c0,1,kernel_size,padding=kernel_size//2))

    def forward(self, x):
        if x.ndim != 5 or x.shape[1] != 1 or min(x.shape) < 1:
            raise ValueError("expected [B,1,T,I,J]")
        shape = x.shape[-3:]
        padding = tuple(value for n in reversed(shape) for value in (0,(-n)%8))
        x = F.pad(x,padding,mode="constant",value=0.)
        e0 = self.stem(x)
        e1 = self.encoder1(e0)
        e2 = self.encoder2(e1)
        x = self.up3(self.body(self.encoder3(e2)))
        x = self.decoder2(torch.cat((x,e2),dim=1))
        x = self.decoder1(torch.cat((x,e1),dim=1))
        x = self.head(x)
        return x[:,:,:shape[0],:shape[1],:shape[2]]


def analytic_parameter_count(channels=DEFAULT_CHANNELS, global_depth=2, kernel_size=3):
    """Count without instantiating a production-size model."""
    c0,c1,c2,c3 = channels
    k = kernel_size**3
    lg = lambda a,b: (b+1)*(a*k+1)+b
    cp = lambda a,b: b*(a*k+1)+b
    h = c3//2
    gl = 3*c3*h*k+6*h+(global_depth-1)*(3*h*h*k+6*h)
    return (lg(1,c0)+lg(8*c0,c1)+lg(c1,c1)+lg(8*c1,c2)+lg(c2,c2)+lg(8*c2,c3)+3*gl
            +cp(c3,8*c2)+cp(2*c2,2*c2)+cp(2*c2,8*c1)+cp(2*c1,2*c1)+cp(2*c1,8*c0)
            +cp(c0,c0)+(c0*k+1))
