from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(ch):
    g=max(1,min(8,int(ch)))
    while int(ch)%g:
        g-=1
    return g


class Res3D(nn.Module):
    def __init__(self,ch,dilation=1):
        super().__init__()
        d=int(dilation)
        self.net=nn.Sequential(
            nn.Conv3d(ch,ch,3,padding=d,dilation=d),
            nn.GroupNorm(_groups(ch),ch),
            nn.SiLU(inplace=True),
            nn.Conv3d(ch,ch,3,padding=1),
            nn.GroupNorm(_groups(ch),ch),
        )
    def forward(self,x):
        return F.silu(x+self.net(x),inplace=True)


def grad_abs(x,dim):
    o=torch.zeros_like(x)
    a=[slice(None)]*x.ndim
    b=[slice(None)]*x.ndim
    a[dim]=slice(1,None)
    b[dim]=slice(0,-1)
    o[tuple(a)]=torch.abs(x[tuple(a)]-x[tuple(b)])
    return o


def local_std(x,k=(5,5,3)):
    kt,kx,ky=k
    mean=F.avg_pool3d(x,k,1,(kt//2,kx//2,ky//2))
    mean2=F.avg_pool3d(x*x,k,1,(kt//2,kx//2,ky//2))
    return torch.sqrt(torch.clamp(mean2-mean*mean,min=0.0)+1e-8)


def make_features(y,m,u):
    support=F.avg_pool3d(m,(1,5,5),1,(0,2,2))
    return torch.cat([
        y,m,u,
        m*(y-u),
        grad_abs(u,2),grad_abs(u,3),grad_abs(u,4),
        local_std(u),support
    ],1)


class GenericSupervisedRefiner3D(nn.Module):
    """Predict a residual correction from observed amplitudes, the mask, and the foundation prediction."""
    def __init__(self,width=32):
        super().__init__()
        w=int(width)
        self.stem=nn.Sequential(
            nn.Conv3d(9,w,3,padding=1),
            nn.GroupNorm(_groups(w),w),
            nn.SiLU(inplace=True),
        )
        self.b1=Res3D(w,1)
        self.b2=Res3D(w,2)
        self.b3=Res3D(w,4)
        self.b4=Res3D(w,1)
        self.head=nn.Conv3d(w,1,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self,y,m,u):
        h=self.stem(make_features(y,m,u))
        h=self.b1(h); h=self.b2(h); h=self.b3(h); h=self.b4(h)
        # Conservative bounded normalized-amplitude correction.
        return 0.50*torch.tanh(self.head(h))
