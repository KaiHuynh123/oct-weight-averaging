"""Kiểm thử bộ biểu đồ: định dạng số, ma trận nhầm lẫn, đối chiếu CSV."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import figlib as F  # noqa: E402
from octsoup.metrics import classification_metrics, confusion_matrix  # noqa: E402


def test_decimal_comma_and_minus():
    assert F.fnum(92.04, 1) == "92,0"
    assert F.fnum(-1.5, 1) == "−1,5"
    assert F.fnum(66958, 0) == "66.958"
    assert F.fnum(0.004, 2, sign=True) == "0,00"
    assert F.fnum(0.35, 2, sign=True) == "+0,35"
    assert F.fnum(float("nan")) == "—"
    assert F.fpm(93.7, 0.45, 1) == "93,7 ± 0,5".replace("93,7", "93,7")


def test_mean_row_normalised_confusion_equals_mean_sensitivity():
    rng = np.random.default_rng(0)
    norm, ses = [], []
    for _ in range(6):
        y = rng.integers(0, 4, 400)
        pred = np.where(rng.random(400) < 0.8, y, rng.integers(0, 4, 400))
        cm = confusion_matrix(y, pred).astype(float)
        norm.append(cm / cm.sum(1, keepdims=True))
        m = classification_metrics(y, np.eye(4)[pred])
        ses.append([m[f"se_{c}"] for c in F.CLASSES])
    assert np.allclose(np.diag(np.mean(norm, 0)), np.mean(ses, 0), atol=1e-12)


def _tables():
    return {"kr": pd.DataFrame({"khoi": [1], "system": ["M3a"], "test": ["clean"], "oa": [0.9], "macro_f1": [0.8]}),
            "er": pd.DataFrame({"khoi": [1], "system": ["M3a"], "dataset": ["neh"], "oa": [0.7]})}


def test_csv_check_passes_and_fails():
    per = pd.DataFrame({"khoi": [1], "system": ["M3a"], "test": ["clean"], "oa": [0.9], "macro_f1": [0.8]})
    ext = pd.DataFrame({"khoi": [1], "system": ["M3a"], "dataset": ["neh"], "oa": [0.7]})
    bad, n = F.check_tables(per, ext, tables=_tables())
    assert bad == [] and n == 3
    per_wrong = per.assign(macro_f1=0.8 + 1e-4)
    bad, _ = F.check_tables(per_wrong, ext, tables=_tables())
    assert bad and "macro_f1" in bad[0]
    per_tiny = per.assign(macro_f1=0.8 + 1e-8)
    assert F.check_tables(per_tiny, ext, tables=_tables())[0] == []


def test_axis_formatter_exact_labels():
    import figkit
    import matplotlib.pyplot as plt
    F.setup_style()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [91.2, 92.8])
    figkit.pct_axis(ax, "y")
    fig.canvas.draw()
    labels = [t.get_text() for t in ax.get_yticklabels()]
    vals = ax.get_yticks()
    for v, lab in zip(vals, labels):
        assert lab.replace("−", "-").replace(",", ".") and abs(float(lab.replace("−", "-").replace(",", ".")) - v) < 1e-9
