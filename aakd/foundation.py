from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(ch: int) -> int:
    g = max(1, min(8, int(ch)))
    while int(ch) % g:
        g -= 1
    return g


class ResidualBlock3D(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = nn.Conv3d(cin, cout, 3, padding=1)
        self.norm1 = nn.GroupNorm(_groups(cout), cout)
        self.conv2 = nn.Conv3d(cout, cout, 3, padding=1)
        self.norm2 = nn.GroupNorm(_groups(cout), cout)
        self.skip = nn.Identity() if cin == cout else nn.Conv3d(cin, cout, 1)

    def forward(self, x):
        r = self.skip(x)
        x = F.silu(self.norm1(self.conv1(x)), inplace=True)
        x = self.norm2(self.conv2(x))
        return F.silu(x + r, inplace=True)


class FactorizedLargeKernel3D(nn.Module):
    """Efficient anisotropic large-receptive-field context.

    Instead of an expensive dense 7x7x5 Conv3D, use depthwise axis branches:
      time:      7x1x1
      inline:    1x7x1
      crossline: 1x1x5
    followed by 1x1x1 channel mixing and a residual connection.
    """
    def __init__(self, ch: int):
        super().__init__()
        self.dw_t = nn.Conv3d(ch, ch, (7,1,1), padding=(3,0,0), groups=ch)
        self.dw_x = nn.Conv3d(ch, ch, (1,7,1), padding=(0,3,0), groups=ch)
        self.dw_y = nn.Conv3d(ch, ch, (1,1,5), padding=(0,0,2), groups=ch)
        self.local = nn.Conv3d(ch, ch, 3, padding=1, groups=ch)
        self.mix = nn.Conv3d(ch, ch, 1)
        self.norm = nn.GroupNorm(_groups(ch), ch)
        self.scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def forward(self, x):
        h = self.dw_t(x) + self.dw_x(x) + self.dw_y(x) + self.local(x)
        h = self.mix(F.silu(self.norm(h), inplace=True))
        return x + self.scale * h


class AxialAttention3D(nn.Module):
    """Self-attention separately along T / inline / crossline axes.

    Attention is used only at the low-resolution bottleneck, avoiding the
    O((TXY)^2) cost of full volumetric attention.
    """
    def __init__(self, ch: int, heads: int = 4):
        super().__init__()
        if ch % heads:
            raise ValueError(f"channels={ch} must be divisible by heads={heads}")
        self.ch = int(ch)
        self.norm_t = nn.LayerNorm(ch)
        self.norm_x = nn.LayerNorm(ch)
        self.norm_y = nn.LayerNorm(ch)
        self.attn_t = nn.MultiheadAttention(ch, heads, batch_first=True)
        self.attn_x = nn.MultiheadAttention(ch, heads, batch_first=True)
        self.attn_y = nn.MultiheadAttention(ch, heads, batch_first=True)
        self.gamma_t = nn.Parameter(torch.tensor(0.10))
        self.gamma_x = nn.Parameter(torch.tensor(0.10))
        self.gamma_y = nn.Parameter(torch.tensor(0.10))

    def _attend_t(self, x):
        b,c,t,h,w = x.shape
        q = x.permute(0,3,4,2,1).reshape(b*h*w,t,c)
        qn = self.norm_t(q)
        a,_ = self.attn_t(qn,qn,qn,need_weights=False)
        a = a.reshape(b,h,w,t,c).permute(0,4,3,1,2)
        return x + self.gamma_t * a

    def _attend_x(self, x):
        b,c,t,h,w = x.shape
        q = x.permute(0,2,4,3,1).reshape(b*t*w,h,c)
        qn = self.norm_x(q)
        a,_ = self.attn_x(qn,qn,qn,need_weights=False)
        a = a.reshape(b,t,w,h,c).permute(0,4,1,3,2)
        return x + self.gamma_x * a

    def _attend_y(self, x):
        b,c,t,h,w = x.shape
        q = x.permute(0,2,3,4,1).reshape(b*t*h,w,c)
        qn = self.norm_y(q)
        a,_ = self.attn_y(qn,qn,qn,need_weights=False)
        a = a.reshape(b,t,h,w,c).permute(0,4,1,2,3)
        return x + self.gamma_y * a

    def forward(self, x):
        x = self._attend_t(x)
        x = self._attend_x(x)
        x = self._attend_y(x)
        return x


class AblationStrong3D(nn.Module):
    def __init__(self,base=20,heads=5,use_large_kernel=False,use_axial=False):
        super().__init__()
        b=int(base)
        self.use_large_kernel=bool(use_large_kernel)
        self.use_axial=bool(use_axial)

        self.e1=ResidualBlock3D(2,b)
        self.lk1=FactorizedLargeKernel3D(b) if self.use_large_kernel else nn.Identity()

        self.e2=ResidualBlock3D(b,b*2)
        self.e3=ResidualBlock3D(b*2,b*4)

        self.b1=ResidualBlock3D(b*4,b*8)
        self.context=FactorizedLargeKernel3D(b*8) if self.use_large_kernel else nn.Identity()
        self.axial=AxialAttention3D(b*8,heads=heads) if self.use_axial else nn.Identity()
        self.b2=ResidualBlock3D(b*8,b*8)

        self.d3=ResidualBlock3D(b*8+b*4,b*4)
        self.lk3=FactorizedLargeKernel3D(b*4) if self.use_large_kernel else nn.Identity()
        self.d2=ResidualBlock3D(b*4+b*2,b*2)
        self.d1=ResidualBlock3D(b*2+b,b)
        self.out=nn.Conv3d(b,1,1)

    def forward(self,x):
        e1=self.lk1(self.e1(x))
        e2=self.e2(F.max_pool3d(e1,(2,2,1)))
        e3=self.e3(F.max_pool3d(e2,(2,2,1)))

        b=self.b1(F.max_pool3d(e3,(2,2,1)))
        b=self.context(b)
        b=self.axial(b)
        b=self.b2(b)

        u=F.interpolate(b,size=e3.shape[-3:],mode="trilinear",align_corners=False)
        u=self.lk3(self.d3(torch.cat([u,e3],1)))
        u=F.interpolate(u,size=e2.shape[-3:],mode="trilinear",align_corners=False)
        u=self.d2(torch.cat([u,e2],1))
        u=F.interpolate(u,size=e1.shape[-3:],mode="trilinear",align_corners=False)
        u=self.d1(torch.cat([u,e1],1))
        return self.out(u)
