"""GPU-side augmentation. The training set lives on the device as uint8, no DataLoader."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .config import IMAGENET_MEAN, IMAGENET_STD

_STATS = {}


def _stats(device):
    if device not in _STATS:
        m = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        s = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
        _STATS[device] = (m, s)
    return _STATS[device]


def _finish(x01):
    """(B,1,H,W) in [0,1] -> 3 channels, ImageNet-normalised, channels_last."""
    m, s = _stats(x01.device)
    x = (x01.expand(-1, 3, -1, -1) - m) / s
    return x.contiguous(memory_format=torch.channels_last)


def to_input(x_u8):
    """Un-augmented model input from (B,H,W) uint8."""
    return _finish(x_u8.float().div_(255.0).unsqueeze(1))


def augment_batch(x_u8, cfg, generator):
    """Brightness/contrast, then ONE affine warp (flip + crop + rotation), then normalise."""
    B, H, W = x_u8.shape
    dev = x_u8.device

    def rnd():
        return torch.rand(B, device=dev, generator=generator)

    x = x_u8.float().div_(255.0).unsqueeze(1)
    # brightness: multiply; contrast: scale around the per-image mean
    bright = 1 + (2 * rnd() - 1) * cfg.brightness
    contrast = 1 + (2 * rnd() - 1) * cfg.contrast
    x = x * bright.view(B, 1, 1, 1)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - mean) * contrast.view(B, 1, 1, 1) + mean).clamp_(0, 1)

    # affine map output coords -> input coords (normalised [-1,1]): crop scale s, rotation, flip
    lo, hi = cfg.crop_area
    s = torch.sqrt(lo + (hi - lo) * rnd())
    ang = (2 * rnd() - 1) * cfg.rotate_deg * math.pi / 180.0
    tx = (2 * rnd() - 1) * (1 - s)
    ty = (2 * rnd() - 1) * (1 - s)
    f = 1 - 2 * (rnd() < cfg.hflip_p).float()           # -1 = mirrored
    c, sn = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([s * c * f, -s * sn, tx], 1),
                         torch.stack([s * sn * f, s * c, ty], 1)], 1)       # (B,2,3)
    grid = F.affine_grid(theta, (B, 1, H, W), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return _finish(x)
