"""M5: distil the 4-member ensemble into one EfficientNet-B0."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import metrics
from .engine import predict_logits


def kd_loss(z_s, y, z_t, T, alpha):
    """alpha*CE(y, z_s) + (1-alpha)*T^2*KL(softmax(z_t/T) || softmax(z_s/T)), batch mean."""
    ce = F.cross_entropy(z_s, y)
    kl = F.kl_div(F.log_softmax(z_s / T, dim=1), F.softmax(z_t / T, dim=1), reduction="batchmean")
    return alpha * ce + (1 - alpha) * T * T * kl


def make_kd_loss_fn(teacher_logits, T, alpha):
    """teacher_logits: (n_train,4) tensor on the device, indexed by training row."""
    def loss_fn(z_s, y, rows):
        return kd_loss(z_s, y, teacher_logits[rows], T, alpha)
    return loss_fn


def teacher_logits_from_members(members, data, cfg, device):
    """z_t = log(mean of the members' softmax) on un-augmented training images."""
    zs = [predict_logits(m, data.x, np.arange(len(data.y_np)), device, cfg.eval_batch_size, cfg.amp)
          for m in members]
    return metrics.ensemble_logits(zs)
