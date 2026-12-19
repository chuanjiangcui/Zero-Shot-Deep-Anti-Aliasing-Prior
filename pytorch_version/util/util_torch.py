import torch
from torch import nn
import math

# ========== helpers: centered FFT ==========
def fftshift(x, dim=None):
    if dim is None: dim = tuple(range(x.dim()))
    elif isinstance(dim, int): dim = (dim,)
    return torch.roll(x, shifts=[x.size(d)//2 for d in dim], dims=dim)

def ifftshift(x, dim=None):
    if dim is None: dim = tuple(range(x.dim()))
    elif isinstance(dim, int): dim = (dim,)
    return torch.roll(x, shifts=[-(x.size(d)//2) for d in dim], dims=dim)

def fftc(x):
    dims = tuple(range(x.ndim))
    n = math.prod([x.size(d) for d in dims])
    return fftshift(torch.fft.fftn(ifftshift(x, dims), dim=dims) / n, dim=dims)

def ifftc(x):
    dims = tuple(range(x.ndim))
    n = math.prod([x.size(d) for d in dims])
    return fftshift(torch.fft.ifftn(ifftshift(x, dims), dim=dims) * n, dim=dims)

def calc_crop(large_hw, small_hw):
    (H, W), (h, w) = large_hw, small_hw
    ch, cw = H // 2, W // 2
    sh, sw = h // 2, w // 2
    return slice(ch - sh, ch + (h + 1)//2), slice(cw - sw, cw + (w + 1)//2)

def add_gibbs(x, out_hw):
    """x: (H,W) real/complex -> 중심 k-space crop 후 IFFT"""
    H, W = x.shape[-2], x.shape[-1]
    h, w = out_hw
    X = fftc(x)
    hs, ws = calc_crop((H, W), (h, w))
    Y = ifftc(X[..., hs, ws])
    return Y.real if not torch.is_complex(x) else Y