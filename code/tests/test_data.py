"""Tests for octsoup.data and octsoup.prepare on tiny synthetic datasets."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from octsoup.config import CLASSES, TrainConfig
from octsoup import data, prepare

OCT_DIR = "OCT2017" if sys.platform == "win32" else "OCT2017 "  # Windows drops trailing spaces
N_PER_CLASS = 123  # 20 per block, 3 leftovers


def _save(path: Path, seed: int, size=(60, 50), mode="RGB"):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr).convert(mode).save(path, quality=95)


def make_kermany(root: Path):
    top = root / "datasets" / "owner" / "slug"
    dup = top / "oct2017" / OCT_DIR / "train"
    mac = top / "__MACOSX" / OCT_DIR / "train"
    main = top / OCT_DIR / "train"
    seed = 0
    for ci, c in enumerate(CLASSES):
        for i in range(N_PER_CLASS):
            pid = 1000 + i // 2 + 15 * ci  # patients shared across classes
            name = f"{c}-{pid}-{i % 2 + 1}.jpeg"
            seed += 1
            _save(main / c / name, seed, mode="L")
            _save(dup / c / name, seed, mode="L")
        _save(mac / c / f"._{c}-1-1.jpeg", 999)
    # exact duplicate bytes under another name
    src = main / "CNV" / "CNV-1000-1.jpeg"
    (main / "CNV" / "CNV-1000-2.jpeg").write_bytes(src.read_bytes())
    return top


def make_neh(root: Path):
    base = root / "datasets" / "owner" / "neh" / "NEH_UT_2021RetinalOCTDataset" / "NEH_UT_2021RetinalOCTDataset"
    variants = {"CNV": ["_CNV"], "DRUSEN": ["_Drusen", "_DRusen", "_drusen", "_Normal"],
                "NORMAL": ["_Normal", "_NOrmal", "_normal"]}
    seed = 5000
    for fc, sufs in variants.items():
        for p in range(3):
            for j, suf in enumerate(sufs * 2):
                seed += 1
                sub = base / fc / f"pat{p}" / (["OD", "OS"][j % 2] if p == 0 else "")
                _save(sub / f"{j:03d}{suf}.{'tif' if p == 1 else 'jpg'}", seed)   # real set: 79% are .tif
    (base / "CNV" / "pat0" / "OD" / "bad_file_CNV.jpg").write_bytes(b"not an image")
    return base


def make_octdl(root: Path):
    base = root / "datasets" / "owner" / "octdl" / "OCTDL" / "OCTDL"
    seed = 9000
    for g, pre in (("AMD", "amd"), ("DME", "dme"), ("NO", "no"), ("RVO", "rvo")):
        for i in range(4):
            seed += 1
            _save(base / g / f"{pre}_{1047000 + i}_{i + 1}.jpg", seed)
    return base


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("dữ liệu thử nghiệm")
    inp = root / "đầu vào"
    make_kermany(inp)
    make_neh(inp)
    make_octdl(inp)
    out = root / "kết quả"
    prepare.main(["--input", str(inp), "--out", str(out), "--workers", "2", "--allow-count-mismatch"])
    return inp, out


def test_parse_and_neh_label():
    assert data.parse_kermany_name("CNV-13823-3.jpeg") == ("CNV", "13823", 3)
    for suf in ["Normal", "NOrmal", "normal", "Drusen", "DRusen", "drusen", "CNV"]:
        assert data.neh_label(f"012_{suf}.jpg") == suf.upper()
    assert data.neh_label("OD/012_weird.jpg") is None
    assert data.neh_label("noextension") is None


def _kermany_df(tmp_path):
    make_kermany(tmp_path)
    kdir = prepare._find_kermany(tmp_path)
    return prepare.list_kermany(kdir)


def test_blocks_match_bruteforce_and_splits(tmp_path):
    df = _kermany_df(tmp_path)
    assert len(df) == 4 * N_PER_CLASS  # one copy only
    df["block"] = data.assign_blocks(df)
    expected = {}
    for c in CLASSES:
        names = sorted(df.loc[df["cls"] == c, "filename"].tolist())
        n = len(names) // 6
        for i, nm in enumerate(names):
            expected[(c, nm)] = i // n if i < 6 * n else -1
    got = {(r.cls, r.filename): r.block for r in df.itertuples()}
    assert got == expected
    assert (df["block"] == -1).sum() == 4 * 3
    assert (df.groupby(["cls", "block"]).size().drop(-1, level="block") == 20).all()

    cfg = TrainConfig()
    df["is_val"] = data.assign_val(df, cfg)
    assert df["is_val"].equals(data.assign_val(df, cfg))  # deterministic
    assert (df.loc[df["block"] == -1, "is_val"] == 0).all()
    assert df["is_val"].sum() > 0
    for b in range(6):
        blk = df[df["block"] == b]
        v = set(blk.loc[blk["is_val"] == 1, "patient"])
        t = set(blk.loc[blk["is_val"] == 0, "patient"])
        assert v and t and not (v & t)

    for k in range(6):
        idx = data.run_indices(df, k)
        all_idx = np.concatenate([idx["train"], idx["val"]])
        assert set(all_idx) == set(np.flatnonzero(df["block"] == k))
        assert set(idx["test_full"]) == set(np.flatnonzero(df["block"] != k))
        blk_pat = set(df.loc[df["block"] == k, "patient"])
        clean_pat = set(df.iloc[idx["test_clean"]]["patient"])
        assert not (clean_pat & blk_pat)
        assert idx["test_clean"].dtype == np.int64
        assert set(idx["test_clean"]) < set(idx["test_full"])
    summ = data.split_summary(df)
    assert list(summ["khoi"]) == [1, 2, 3, 4, 5, 6]
    assert {"pct_shared", "pct_shared_CNV", "shared_patients", "test_images_shared"} <= set(summ.columns)
    assert (summ["test_full"] - summ["test_clean"] == summ["test_images_shared"]).all()


def test_prepare_end_to_end(prepared):
    inp, out = prepared
    assert data.find_prepared(out.parent) == out
    p = data.load_prepared(out)
    k, n, o = p.kermany, p.neh, p.octdl
    assert p.kermany_x.shape == (4 * N_PER_CLASS, 224, 224) and p.kermany_x.dtype == np.uint8
    assert len(k) == len(p.kermany_x) and list(k["idx"]) == list(range(len(k)))
    assert k["patient"].dtype == object
    assert (out / "vi-du-tien-xu-ly.png").is_file()
    assert (out / "split_summary.csv").is_file()

    # row i of CSV matches row i of array (re-derive independently from the source file)
    kdir = prepare._find_kermany(inp)
    assert "__MACOSX" not in str(kdir)
    for i in [0, 57, 200, len(k) - 1]:
        src = kdir / k.loc[i, "relpath"]
        with Image.open(src) as im:
            exp = np.asarray(im.convert("L").resize((224, 224), Image.BILINEAR))
        assert np.array_equal(p.kermany_x[i], exp)
        assert k.loc[i, "md5"] == hashlib.md5(src.read_bytes()).hexdigest()
        assert k.loc[i, "label"] == CLASSES.index(k.loc[i, "cls"])

    # NEH: label from suffix, not folder; bad file recorded and skipped from labels
    assert len(n) == len(p.neh_x)
    drusen_folder = n[n["folder_cls"] == "DRUSEN"]
    assert CLASSES.index("NORMAL") in set(drusen_folder["label"])
    assert set(n["label"]) <= {CLASSES.index(c) for c in ("CNV", "DRUSEN", "NORMAL")}
    assert n["patient"].str.startswith(tuple(["CNV_", "DRUSEN_", "NORMAL_"])).all()
    assert (n[n["folder_cls"] == "CNV"]["patient"].nunique()) == 3

    assert n["relpath"].str.endswith(".tif").sum() == 2 + 8 + 6   # patient 1 of every class folder

    # OCTDL: RVO dropped
    assert set(o["group"]) == {"AMD", "DME", "NO"} and len(o) == 12
    assert o["patient"].iloc[0] == "1047000"

    meta = json.loads((out / "prepare_meta.json").read_text(encoding="utf-8"))
    assert meta["kermany_exact_duplicate_images_md5"] >= 1
    assert meta["kermany_patients_in_2plus_classes"] > 0
    assert len(meta["test_clean_md5_in_train_block_per_run"]) == 6
    assert any(w.startswith("CẢNH BÁO") for w in meta["warnings"])  # counts differ from real dataset
    assert [u["dataset"] for u in meta["unreadable"]] == ["neh"]
    bad_i = int(np.flatnonzero(~np.array([(p.neh_x[i] != 0).any() for i in range(len(n))]))[0])
    assert "bad_file" in n.loc[bad_i, "relpath"]

    # split consistency on the loaded CSV
    for kk in range(6):
        idx = data.run_indices(k, kk)
        assert len(idx["train"]) + len(idx["val"]) == (k["block"] == kk).sum()


@pytest.mark.skipif(sys.platform == "win32", reason="trailing-space folders need POSIX")
def test_trailing_space_folder_is_used(tmp_path):
    make_kermany(tmp_path)
    kdir = prepare._find_kermany(tmp_path)
    assert kdir.parent.name == "OCT2017 " and kdir.parent.parent.name == "slug"


def test_wrong_image_count_stops_with_error(prepared, tmp_path):
    inp, _ = prepared
    with pytest.raises(SystemExit, match="không đúng dự kiến"):
        prepare.main(["--input", str(inp), "--out", str(tmp_path / "out"), "--workers", "1", "--limit", "0"])


def test_16bit_image_is_reported_not_clipped():
    with pytest.raises(ValueError, match="8 bit"):
        prepare.preprocess(Image.fromarray(np.full((50, 50), 3000, dtype=np.uint16)))


def test_missing_dataset_stops_with_error(tmp_path):
    (tmp_path / "in").mkdir()
    with pytest.raises(SystemExit, match="thiếu bộ dữ liệu"):
        prepare.main(["--input", str(tmp_path / "in"), "--out", str(tmp_path / "out"), "--workers", "1"])
