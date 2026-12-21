"""Classification metrics, calibration and temperature scaling (numpy/scipy/sklearn only)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

from .config import CLASSES

EPS = 1e-12


def log_softmax(z) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    m = z.max(axis=-1, keepdims=True)
    s = z - m
    return s - np.log(np.exp(s).sum(axis=-1, keepdims=True))


def softmax(z) -> np.ndarray:
    return np.exp(log_softmax(z))


def ensemble_logits(list_of_logits) -> np.ndarray:
    """Log of the mean member probability (a valid logit vector for the ensemble)."""
    lp = np.stack([log_softmax(z) for z in list_of_logits])      # (members, n, C)
    m = lp.max(axis=0, keepdims=True)
    out = np.log(np.exp(lp - m).mean(axis=0)) + m[0]
    return out.astype(np.float32)


def confusion_matrix(y, pred, n_classes=4) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    return np.bincount(y * n_classes + pred, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def macro_f1_from_conf(cm) -> np.ndarray:
    """Macro-F1 from confusion matrices of shape (..., C, C); per-class F1 is 0 when undefined."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    support = cm.sum(axis=-1)
    predicted = cm.sum(axis=-2)
    den = support + predicted
    f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)
    return f1.mean(axis=-1)


def oa_from_conf(cm) -> np.ndarray:
    cm = np.asarray(cm, dtype=np.float64)
    tot = cm.sum(axis=(-2, -1))
    return np.where(tot > 0, np.trace(cm, axis1=-2, axis2=-1) / np.where(tot > 0, tot, 1), 0.0)


def classification_metrics(y, prob, n_classes=4, pred=None, names=None) -> dict:
    """OA, OS, OP (unweighted class means), macro-F1, per-class se/pr/f1/auc.

    pred defaults to argmax of prob; names default to the four OCT classes.
    """
    y = np.asarray(y, dtype=np.int64)
    prob = np.asarray(prob, dtype=np.float64)
    if names is None:
        names = CLASSES if n_classes == len(CLASSES) else tuple(str(i) for i in range(n_classes))
    if pred is None:
        pred = prob.argmax(axis=1)
    cm = confusion_matrix(y, pred, n_classes)
    tp = np.diag(cm).astype(np.float64)
    support, predicted = cm.sum(axis=1), cm.sum(axis=0)
    se = np.where(support > 0, tp / np.maximum(support, 1), 0.0)
    pr = np.where(predicted > 0, tp / np.maximum(predicted, 1), 0.0)
    den = support + predicted
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    aucs = []
    for c in range(n_classes):
        pos = y == c
        if pos.all() or not pos.any():
            aucs.append(np.nan)
        else:
            aucs.append(float(roc_auc_score(pos, prob[:, c])))
    out = {"oa": float(tp.sum() / max(cm.sum(), 1)), "os": float(se.mean()), "op": float(pr.mean()),
           "macro_f1": float(f1.mean())}
    for i, n in enumerate(names):
        out[f"se_{n}"] = float(se[i])
        out[f"pr_{n}"] = float(pr[i])
        out[f"f1_{n}"] = float(f1[i])
        out[f"auc_{n}"] = aucs[i]
    out["auc_macro"] = float(np.nanmean(aucs)) if not np.all(np.isnan(aucs)) else float("nan")
    out["confusion"] = cm
    return out


def nll(y, prob) -> float:
    y = np.asarray(y, dtype=np.int64)
    p = np.clip(np.asarray(prob, dtype=np.float64)[np.arange(len(y)), y], EPS, 1.0)
    return float(-np.log(p).mean())


def ece(y, prob, bins=15) -> float:
    """Expected calibration error with equal-width confidence bins."""
    y = np.asarray(y, dtype=np.int64)
    prob = np.asarray(prob, dtype=np.float64)
    conf = prob.max(axis=1)
    ok = (prob.argmax(axis=1) == y).astype(np.float64)
    b = np.clip(np.ceil(conf * bins).astype(np.int64) - 1, 0, bins - 1)
    n = np.bincount(b, minlength=bins).astype(np.float64)
    sc = np.bincount(b, weights=conf, minlength=bins)
    sa = np.bincount(b, weights=ok, minlength=bins)
    nz = n > 0
    return float((np.abs(sa[nz] - sc[nz]) / len(y)).sum())


def fit_temperature(logits, y) -> float:
    """Temperature T minimising NLL of softmax(logits / T); bounded search on log T."""
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    idx = np.arange(len(y))

    def loss(logt):
        return float(-log_softmax(logits / np.exp(logt))[idx, y].mean())

    res = minimize_scalar(loss, bounds=(np.log(0.05), np.log(20.0)), method="bounded",
                          options={"xatol": 1e-6})
    return float(np.exp(res.x))
