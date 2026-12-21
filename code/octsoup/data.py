"""Data splits and loading of the prepared arrays (no torch)."""
from __future__ import annotations

import os
import re
import warnings
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLASSES, N_BLOCKS, TrainConfig

Prepared = namedtuple("Prepared", "kermany_x kermany neh_x neh octdl_x octdl")

_NEH_RE = re.compile(r"_([A-Za-z]+)\.[A-Za-z0-9]+$")


def parse_kermany_name(name: str):
    """'CNV-13823-3.jpeg' -> ('CNV', '13823', 3)."""
    stem = os.path.splitext(os.path.basename(name))[0]
    cls, patient, no = stem.rsplit("-", 2)
    return cls, patient, int(no)


def neh_label(filename: str):
    """NEH-UT per-image label from the file-name suffix (case varies); None if unknown."""
    m = _NEH_RE.search(os.path.basename(filename))
    if not m:
        return None
    low = m.group(1).lower()
    for c in ("CNV", "DRUSEN", "NORMAL"):
        if low == c.lower():
            return c
    return None


def assign_blocks(df: pd.DataFrame) -> pd.Series:
    """LACNN six-block split: per class, plain string sort by file name, n = len//6 per block."""
    block = pd.Series(-1, index=df.index, dtype="int64")
    for _, grp in df.groupby("cls", sort=True):
        order = grp["filename"].astype(str).sort_values(kind="stable").index
        n = len(order) // N_BLOCKS
        for k in range(N_BLOCKS):
            block.loc[order[n * k:n * (k + 1)]] = k
    return block


def assign_val(df: pd.DataFrame, cfg: TrainConfig) -> pd.Series:
    """Patient-grouped validation flag inside each block (about cfg.val_fraction of images per class)."""
    from sklearn.model_selection import StratifiedGroupKFold

    is_val = pd.Series(0, index=df.index, dtype="int64")
    n_splits = max(2, int(round(1.0 / cfg.val_fraction)))
    for b in range(N_BLOCKS):
        sub = df[df["block"] == b]
        if len(sub) == 0:
            continue
        y = sub["label"].to_numpy()
        groups = sub["patient"].astype(str).to_numpy()
        k = min(n_splits, len(np.unique(groups)))
        if k < 2:
            continue
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=cfg.split_seed + b)
        classes, y_idx = np.unique(y, return_inverse=True)
        total = np.bincount(y_idx, minlength=len(classes))
        best, best_score = None, None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _, te in sgkf.split(np.zeros(len(sub)), y, groups):
                frac = np.bincount(y_idx[te], minlength=len(classes)) / total
                score = float(np.abs(frac - cfg.val_fraction).sum())
                if best_score is None or score < best_score:
                    best, best_score = te, score
        is_val.loc[sub.index[best]] = 1
    return is_val


def run_indices(df: pd.DataFrame, block: int) -> dict:
    """Row positions for run `block`: train, val, test_full, test_clean (int64)."""
    blk = df["block"].to_numpy()
    val = df["is_val"].to_numpy()
    in_blk = blk == block
    pat = df["patient"].astype(str)
    shared = pat.isin(set(pat[in_blk])).to_numpy()
    test_full = ~in_blk
    return dict(
        train=np.flatnonzero(in_blk & (val == 0)).astype(np.int64),
        val=np.flatnonzero(in_blk & (val == 1)).astype(np.int64),
        test_full=np.flatnonzero(test_full).astype(np.int64),
        test_clean=np.flatnonzero(test_full & ~shared).astype(np.int64),
    )


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per run with sizes and the share of test images whose patient is also in the block."""
    rows = []
    for k in range(N_BLOCKS):
        idx = run_indices(df, k)
        tf = df.iloc[idx["test_full"]]
        blk_pat = set(df.loc[df["block"] == k, "patient"].astype(str))
        shared_mask = tf["patient"].astype(str).isin(blk_pat)
        row = dict(
            khoi=k + 1,
            train_images=len(idx["train"]),
            val_images=len(idx["val"]),
            test_full=len(idx["test_full"]),
            test_clean=len(idx["test_clean"]),
            shared_patients=len(set(tf["patient"].astype(str)[shared_mask])),
            test_images_shared=int(shared_mask.sum()),
        )
        row["pct_shared"] = 100.0 * row["test_images_shared"] / max(row["test_full"], 1)
        for c in CLASSES:
            m = tf["cls"] == c
            row["pct_shared_" + c] = 100.0 * int((shared_mask & m).sum()) / max(int(m.sum()), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def find_prepared(root) -> Path:
    """Folder under root (depth <= 5) that contains kermany_u8.npy."""
    root = Path(root)
    stack = [(root, 0)]
    while stack:
        d, depth = stack.pop(0)
        if (d / "kermany_u8.npy").is_file():
            return d
        if depth >= 5:
            continue
        try:
            subs = sorted(e.path for e in os.scandir(d) if e.is_dir())
        except OSError:
            continue
        stack.extend((Path(s), depth + 1) for s in subs)
    raise FileNotFoundError(f"Không tìm thấy kermany_u8.npy dưới {root}")


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"patient": str})


def load_prepared(d) -> Prepared:
    """Open the prepared directory; arrays are memory-mapped."""
    d = Path(d)
    out = []
    for name, csv in (("kermany", "kermany"), ("neh", "neh"), ("octdl", "octdl")):
        npy = d / f"{name}_u8.npy"
        if npy.is_file():
            out += [np.load(npy, mmap_mode="r"), _read_csv(d / f"{csv}.csv")]
        else:
            out += [None, None]
    return Prepared(*out)
