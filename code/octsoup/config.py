"""Single source of truth for the experiment protocol (report sections 3.3-3.6)."""
from __future__ import annotations
import hashlib, json
from dataclasses import asdict, dataclass

CLASSES = ("CNV", "DME", "DRUSEN", "NORMAL")          # label = index in this tuple
LABEL = {c: i for i, c in enumerate(CLASSES)}
N_BLOCKS = 6
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MEMBER_KEYS = ("M2_s11", "M2_s22", "M2_s33", "M2_s44")
MODEL_KEYS = MEMBER_KEYS + ("M3a", "M3b", "M4", "M5")  # one weight file each


@dataclass(frozen=True)
class TrainConfig:
    seeds: tuple = (11, 22, 33, 44)
    swa_seed: int = 55
    kd_seed: int = 66
    epochs: int = 15
    swa_epochs: int = 4
    swa_lr: float = 5e-5
    lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 1
    batch_size: int = 64
    eval_batch_size: int = 256
    crop_area: tuple = (0.85, 1.0)
    rotate_deg: float = 10.0
    brightness: float = 0.10
    contrast: float = 0.10
    hflip_p: float = 0.5
    amp: bool = True
    val_fraction: float = 0.10
    split_seed: int = 2026
    kd_T_grid: tuple = (2.0, 4.0)
    kd_alpha_grid: tuple = (0.3, 0.5, 0.7)

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self)))

    def digest(self) -> str:
        """Hash used to prove that all six blocks were trained with one configuration."""
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]
