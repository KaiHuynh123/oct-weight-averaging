"""McNemar, Holm and a vectorised patient-level bootstrap of metric differences."""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2 as chi2_dist

from .metrics import macro_f1_from_conf, oa_from_conf

NI_DELTA = 0.01          # non-inferiority margin: 1 percentage point of macro-F1
METRICS = {"macro_f1": macro_f1_from_conf, "oa": oa_from_conf}


def mcnemar(correct_a, correct_b) -> dict:
    """Continuity-corrected McNemar. b = only A correct, c = only B correct."""
    a = np.asarray(correct_a, dtype=bool)
    bb = np.asarray(correct_b, dtype=bool)
    b = int((a & ~bb).sum())
    c = int((~a & bb).sum())
    if b + c == 0:
        return {"b": b, "c": c, "chi2": 0.0, "p": 1.0}
    stat = max(abs(b - c) - 1, 0) ** 2 / (b + c)
    return {"b": b, "c": c, "chi2": float(stat), "p": float(chi2_dist.sf(stat, 1))}


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values (same order as input)."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def patient_confusions(y, pred, codes, n_patients, n_classes=4) -> np.ndarray:
    """Per-patient confusion matrices (P, C, C); codes are integer patient ids in [0, P)."""
    key = (np.asarray(codes, dtype=np.int64) * n_classes + np.asarray(y, dtype=np.int64)) * n_classes \
        + np.asarray(pred, dtype=np.int64)
    flat = np.bincount(key, minlength=n_patients * n_classes * n_classes)
    return flat.reshape(n_patients, n_classes, n_classes).astype(np.float64)


def draw_multiplicities(n_patients, n_boot=1000, seed=0) -> np.ndarray:
    """(n_boot, P) patient multiplicities; the same seed gives the same draws for every comparison."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_patients, np.full(n_patients, 1.0 / n_patients), size=n_boot).astype(np.float64)


def _system_metric(conf, mult, metric):
    """conf (runs, K, P, C, C) -> (n_boot, runs): metric of the bootstrap-aggregated confusion, mean over K."""
    runs, k, p, c, _ = conf.shape
    flat = conf.reshape(runs * k, p, c * c)
    agg = np.matmul(mult[None], flat)                      # (runs*K, n_boot, C*C)
    agg = agg.reshape(runs, k, mult.shape[0], c, c)
    val = METRICS[metric](agg).mean(axis=1)                # (runs, n_boot)
    return val.T


def bootstrap_diff(conf_a, conf_b, metric="macro_f1", n_boot=1000, seed=0, delta=NI_DELTA) -> dict:
    """Patient-level bootstrap of metric(A) - metric(B).

    conf_*: (runs, K, P, C, C). K > 1 means the system's metric is the mean over K components (M1).
    Patients are resampled once per replicate and shared by all runs.
    """
    conf_a = np.asarray(conf_a, dtype=np.float64)
    conf_b = np.asarray(conf_b, dtype=np.float64)
    mult = draw_multiplicities(conf_a.shape[2], n_boot, seed)
    point_a = _system_metric(conf_a, np.ones((1, conf_a.shape[2])), metric)[0]
    point_b = _system_metric(conf_b, np.ones((1, conf_b.shape[2])), metric)[0]
    point = point_a - point_b                              # (runs,)
    diff = _system_metric(conf_a, mult, metric) - _system_metric(conf_b, mult, metric)   # (n_boot, runs)
    pooled_boot = diff.mean(axis=1)

    def ci(v):
        lo, hi = np.percentile(v, [2.5, 97.5])
        return float(lo), float(hi)

    per_run = []
    for r in range(diff.shape[1]):
        lo, hi = ci(diff[:, r])
        per_run.append({"point": float(point[r]), "lo": lo, "hi": hi})
    lo, hi = ci(pooled_boot)
    pooled = {"point": float(point.mean()), "lo": lo, "hi": hi}
    return {"metric": metric, "n_boot": n_boot, "delta": delta, "per_run": per_run, "pooled": pooled,
            "noninferior": bool(lo > -delta)}
