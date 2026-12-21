"""Model factory and checkpoint helpers (ResNet50 and EfficientNet-B0, 4 classes)."""
from __future__ import annotations

import math
import os

import torch
from torch import nn

ARCHS = ("resnet50", "efficientnet_b0")


class TinyNet(nn.Module):
    """Conv+BatchNorm toy net, only used by the tests (OCTSOUP_TINY=1)."""

    def __init__(self, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 8, 3, stride=4, padding=1), nn.BatchNorm2d(8),
                                      nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.fc = nn.Linear(8, num_classes)

    def forward(self, x):
        return self.fc(self.features(x))


def _init_head(layer: nn.Linear, seed: int):
    """Uniform(+-1/sqrt(fan_in)) init drawn from a generator seeded by the member seed."""
    g = torch.Generator().manual_seed(int(seed))
    bound = 1.0 / math.sqrt(layer.in_features)
    with torch.no_grad():
        layer.weight.copy_(torch.empty_like(layer.weight).uniform_(-bound, bound, generator=g))
        layer.bias.copy_(torch.empty_like(layer.bias).uniform_(-bound, bound, generator=g))


def build_model(arch, pretrained, num_classes=4, seed=None):
    """Return a fresh model; `seed` controls the new classification head."""
    if os.environ.get("OCTSOUP_TINY") == "1":
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model = TinyNet(num_classes)
        if seed is not None:
            _init_head(model.fc, seed)
        return model
    import torchvision
    if arch == "resnet50":
        w = torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        model = torchvision.models.resnet50(weights=w)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        head = model.fc
    elif arch == "efficientnet_b0":
        w = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = torchvision.models.efficientnet_b0(weights=w)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        head = model.classifier[1]
    else:
        raise ValueError(f"arch không hợp lệ: {arch}")
    if seed is not None:
        _init_head(head, seed)
    return model


def download_pretrained():
    """Fetch both pretrained weight files once (called by the parent before the workers start)."""
    for arch in ARCHS:
        build_model(arch, pretrained=True)


def clean_state_dict(model):
    """float32 CPU copy of the state dict (integer buffers keep their dtype)."""
    return {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}


def save_model(model_or_state, path, arch, key, block, run_id, config_digest):
    sd = model_or_state if isinstance(model_or_state, dict) else clean_state_dict(model_or_state)
    payload = dict(state_dict=sd, arch=arch, key=key, block=block, run_id=run_id, config_digest=config_digest)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:                # file object: torch's C++ writer breaks on non-ASCII paths
        torch.save(payload, f)


def load_model(path, device):
    """Load a .pt written by save_model -> (model in eval mode, payload)."""
    with open(path, "rb") as f:
        payload = torch.load(f, map_location="cpu")
    model = build_model(payload["arch"], pretrained=False)
    model.load_state_dict(payload["state_dict"])
    model = model.to(device).to(memory_format=torch.channels_last)
    return model.eval(), payload
