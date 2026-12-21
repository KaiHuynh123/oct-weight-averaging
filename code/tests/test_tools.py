"""Tests for build_notebooks.py and kaggle_runner.py using a fake `kaggle` command (never the real service)."""
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import nbformat
import pytest

from octsoup import config
from tools import build_notebooks as bn
from tools import kaggle_runner as kr

FAKE_KAGGLE = r'''
import json, os, re, sys, hashlib, csv
from pathlib import Path
D = Path(os.environ["FAKE_DIR"])
sc = json.loads((D / "scenario.json").read_text(encoding="utf-8")) if (D / "scenario.json").exists() else {}
sf = D / "state.json"
st = json.loads(sf.read_text(encoding="utf-8")) if sf.exists() else {"calls": {}, "versions": {}}

def save():
    sf.write_text(json.dumps(st), encoding="utf-8")

def out(line):
    sys.stdout.buffer.write((line + "\n").encode("utf-8"))

cmd = sys.argv[1:3]
args = sys.argv[3:]
name = cmd[1]
st["calls"][name] = st["calls"].get(name, 0) + 1
n = st["calls"][name]
if n <= sc.get("transient", {}).get(name, 0):
    save(); sys.stderr.write("ConnectionError: Connection reset by peer\n"); sys.exit(1)

def opt(flag):
    return args[args.index(flag) + 1] if flag in args else None

def split(k):
    parts = k.split("/")
    return parts[1], int(parts[2]) if len(parts) > 2 else None

if name == "push":
    meta = json.loads((Path(opt("-p")) / "kernel-metadata.json").read_text(encoding="utf-8"))
    slug = meta["id"].split("/")[1]
    vs = st["versions"].setdefault(slug, [])
    left = sc.get("refuse_push", {}).get(slug, 0)
    if len(vs) == 0 and st.setdefault("refused", {}).get(slug, 0) < left:
        st["refused"][slug] = st["refused"].get(slug, 0) + 1; save()
        out("Kernel push error: Maximum number of concurrent GPU sessions reached"); sys.exit(0)
    running = sum(1 for s, l in st["versions"].items() for v in l if v["polls"] < 3 and v["gpu"])
    if meta["enable_gpu"] and running >= 2:
        save(); out("Kernel push error: Maximum number of concurrent GPU sessions reached"); sys.exit(0)
    finals = sc.get("finals", {}).get(slug, [])
    final = finals[len(vs)] if len(vs) < len(finals) else "COMPLETE"
    vs.append({"polls": 0, "final": final, "gpu": bool(meta["enable_gpu"])}); save()
    out("Kernel version %d successfully pushed.  Please check progress at https://www.kaggle.com/code/%s" % (len(vs), meta["id"]))
elif name == "status":
    slug, ver = split(args[0])
    v = st["versions"][slug][(ver or len(st["versions"][slug])) - 1]
    seq = ["QUEUED", "RUNNING", v["final"]]
    s = seq[min(v["polls"], 2)]
    v["polls"] += 1; save()
    line = '%s has status "KernelWorkerStatus.%s"' % (args[0], s)
    if sc.get("bytes_repr") == slug:
        line = repr(line.encode())
    out(line)
    if s == "ERROR":
        out('Failure message: "Notebook Exception: boom"')
elif name == "output":
    slug, ver = split(args[0])
    dest = Path(opt("-p")); pat = opt("--file-pattern")
    left = sc.get("interrupt_output", {}).get(slug, 0)
    files = {}
    v = st["versions"][slug][(ver or len(st["versions"][slug])) - 1]
    if slug.endswith("tien-xu-ly"):
        files = {"data/split_summary.csv": "block,n_images\n0,10\n", "data/prepare_meta.json": "{}",
                 "data/kermany_u8.npy": "BIGARRAY", "data/kermany.csv": "idx\n0\n"}
    elif slug.endswith("danh-gia"):
        files = {"danh-gia/ket-qua.csv": "key,f1\nM2,0.9\n"}
    elif v["final"] != "ERROR":
        k = int(re.search(r"khoi(\d)", slug).group(1))
        keys = ["M2_s11", "M2_s22", "M2_s33", "M2_s44", "M3a", "M3b", "M4", "M5"]
        models = []
        for i, key in enumerate(keys):
            data = ("model-%s-%d-%d" % (key, k, ver or 0)).encode()
            fn = "r1_khoi%d_%s_valF1-0.9%d00.pt" % (k, key, i)
            files["ket-qua/models/" + fn] = data
            sha = hashlib.sha256(data).hexdigest()
            if sc.get("bad_sha") == slug and key == "M4": sha = "0" * 64
            models.append({"key": key, "file": fn, "arch": "resnet50", "val_macro_f1": 0.9, "train_seconds": 100 + i, "sha256": sha})
        files["ket-qua/manifest.json"] = json.dumps({"run_id": "r1", "block": k - 1, "config_digest": "abc", "models": models})
        files["ket-qua/cau-hinh/config.json"] = json.dumps({"run_id": "r1", "block": k - 1, "config_digest": "abc", "kd_T": 4.0, "kd_alpha": 0.5})
        rows = ["key,oa,macro_f1,se_CNV,se_DME,se_DRUSEN,se_NORMAL,nll,ece"]
        for key in ["M2"] + keys:
            rows.append("%s,0.95,0.9%d,0.9,0.9,0.9,0.9,0.2,0.03" % (key, k))
        files["ket-qua/chi-so/val_metrics.csv"] = "\n".join(rows)
        files["ket-qua/nhat-ky/history_M2_s11.csv"] = "epoch\n1\n"
    for i, (rel, content) in enumerate(files.items()):
        if pat and not re.search(pat, rel): continue
        p = dest / rel; p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
        if i == 1 and st.setdefault("interrupted", {}).get(slug, 0) < left:
            st["interrupted"][slug] = st["interrupted"].get(slug, 0) + 1; save()
            sys.stderr.write("requests.exceptions.ChunkedEncodingError: IncompleteRead\n"); sys.exit(1)
    log = [{"stream_name": "stdout", "time": 1.0, "data": "line %d\n" % i} for i in range(40)]
    (dest / (slug + ".log")).write_text(json.dumps(log), encoding="utf-8")
    save()
else:
    sys.stderr.write("unknown\n"); sys.exit(2)
'''

FAKE_MODULES = {
    "__init__": "",
    "config": None,  # copied from the real file
    "models": "import numpy as np\n",
    "data": "from octsoup.config import CLASSES\n",
    "prepare": "from . import data\nimport octsoup.config\n",
    "train_fold": "from .models import x\nfrom octsoup import data\ndef f():\n    from octsoup.config import N_BLOCKS\n",
    "evaluate": "from octsoup.config import MODEL_KEYS\n# t\u1ea5t c\u1ea3 ti\u1ebfng Vi\u1ec7t\n",
    "unused": "x = 1\n",
}


@pytest.fixture
def env(tmp_path, monkeypatch):
    base = tmp_path / "Th\u1ef1c nghi\u1ec7m \u0111\u1ea7y"
    src = base / "src" / "octsoup"
    src.mkdir(parents=True)
    for name, text in FAKE_MODULES.items():
        content = Path(config.__file__).read_text(encoding="utf-8") if text is None else text
        (src / f"{name}.py").write_text(content, encoding="utf-8", newline="\r\n" if name == "evaluate" else "\n")
    fake = base / "fake kaggle.py"
    fake.write_text(FAKE_KAGGLE, encoding="utf-8")
    fdir = base / "fake"
    fdir.mkdir()
    monkeypatch.setenv("OCT_KAGGLE_CMD", json.dumps([sys.executable, str(fake)]))
    monkeypatch.setenv("FAKE_DIR", str(fdir))
    monkeypatch.setenv("OCT_BACKOFF", "0")
    monkeypatch.setattr(kr, "sleep", lambda s: None)

    class E:
        root = base / "p"
        source = src
        scenario = fdir / "scenario.json"

        @staticmethod
        def run(*argv):
            return kr.main([argv[0], "--root", str(base / "p"), "--user", "tester", "--src", str(src), *argv[1:]])

        @staticmethod
        def set(**kw):
            fdir.joinpath("scenario.json").write_text(json.dumps(kw), encoding="utf-8")
    return E


def lines(capsys):
    return capsys.readouterr().out.splitlines()


# ---------------------------------------------------------------- build_notebooks
def test_build_notebooks(env, tmp_path):
    out = tmp_path / "b"
    p = bn.build_job("prepare", "r1", user="tester", src_dir=env.source, out_root=out)
    t = bn.build_job("train", "r1", 2, user="tester", src_dir=env.source, out_root=out, kd={"T": 4.0, "alpha": 0.5})
    e = bn.build_job("evaluate", "r1", user="tester", src_dir=env.source, out_root=out)
    for folder, slug in ((p, "oct-r1-tien-xu-ly"), (t, "oct-r1-khoi3"), (e, "oct-r1-danh-gia")):
        meta = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert folder.name == slug and meta["id"] == f"tester/{slug}" and bn.slugify(meta["title"]) == slug
        assert meta["is_private"] is True and meta["code_file"] == "notebook.ipynb"
        nbformat.validate(nbformat.read(str(folder / "notebook.ipynb"), as_version=4))
    pm = json.loads((p / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert pm["enable_gpu"] is False and pm["enable_internet"] is False and pm["dataset_sources"] == bn.PREPARE_DATASETS
    tm = json.loads((t / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert tm["enable_gpu"] and tm["machine_shape"] == "NvidiaTeslaT4" and tm["enable_internet"]
    assert tm["kernel_sources"] == ["tester/oct-r1-tien-xu-ly"]
    em = json.loads((e / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert em["kernel_sources"] == ["tester/oct-r1-tien-xu-ly"] + [f"tester/oct-r1-khoi{k}" for k in range(1, 7)]
    assert em["machine_shape"] == "NvidiaTeslaT4" and "machine_shape" not in pm

    nb = nbformat.read(str(t / "notebook.ipynb"), as_version=4)
    written = {}
    for c in nb.cells:
        m = c.source.split("\n", 1)
        if m[0].startswith("%%writefile /kaggle/working/src/octsoup/"):
            written[m[0].rsplit("/", 1)[1][:-3]] = m[1]
    assert set(written) == {"__init__", "config", "data", "models", "train_fold"}   # prepare/evaluate/unused absent
    for name, text in written.items():
        assert text == ((env.source / f"{name}.py").read_text(encoding="utf-8") or "# (trống)\n")
        assert text.strip()                                # %%writefile rejects an empty body
    ev = nbformat.read(str(e / "notebook.ipynb"), as_version=4)
    evw = {c.source.split("\n", 1)[0].rsplit("/", 1)[1] for c in ev.cells if c.source.startswith("%%writefile")}
    assert "evaluate.py" in evw and "data.py" in evw
    assert any("tiếng Việt" in c.source for c in ev.cells)   # unicode survives; CRLF was normalised
    assert not any("\r" in c.source for c in ev.cells)
    sources = "\n".join(c.source for c in nb.cells)
    for needle in ("2 GPU", "nvidia-smi", "find_prepared", "--kd-T", "AdamW", "backward", "raise RuntimeError",
                   "don_dep", "val_metrics.csv", 'BLOCK = 2', "octsoup.train_fold"):
        assert needle in sources
    assert "--smoke" not in sources and "--kd-grid" not in sources
    g = bn.build_job("train", "r1", 0, user="tester", src_dir=env.source, out_root=out, kd={"grid": True}, smoke=True)
    gs = "\n".join(c.source for c in nbformat.read(str(g / "notebook.ipynb"), as_version=4).cells)
    assert "--kd-grid" in gs and "--smoke" in gs
    assert gs.count("KHÔNG PHẢI KẾT QUẢ") == 2 and "KHÔNG PHẢI KẾT QUẢ" not in sources
    first_code = next(c for c in nb.cells if c.cell_type == "code")
    assert "def don_dep" in first_code.source
    assert nb.cells[0].cell_type == "markdown" and "Huấn luyện khối 3" in nb.cells[0].source
    with pytest.raises(ValueError):
        bn.slug_for("train", "R 1", 0)


def test_missing_module_is_clear(env, tmp_path):
    (env.source / "train_fold.py").unlink()
    with pytest.raises(FileNotFoundError):
        bn.build_job("train", "r1", 0, user="x", src_dir=env.source, out_root=tmp_path)


# ---------------------------------------------------------------- runner
def table_rows(root):
    with open(root / "so-sanh" / "bang-tong-hop.csv", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_full_flow(env, capsys):
    env.set(finals={"oct-r1-khoi2": ["ERROR"]}, refuse_push={"oct-r1-khoi3": 1}, transient={"status": 2, "output": 1},
            interrupt_output={"oct-r1-khoi1": 6}, bytes_repr="oct-r1-khoi4")
    assert env.run("push", "prepare", "evaluate", "--run-id", "r1", "--xep-hang") == 0
    assert env.run("push", "khoi1", "--run-id", "r1", "--xep-hang") == 0              # block 1 -> kd grid
    assert env.run("push", "khoi2", "khoi3", "khoi4", "khoi5", "khoi6", "--run-id", "r1", "--xep-hang") == 1  # needs T/alpha
    assert env.run("push", "khoi2", "khoi3", "khoi4", "khoi5", "khoi6", "--run-id", "r1", "--xep-hang",
                   "--kd-T", "4", "--kd-alpha", "0.5") == 0
    capsys.readouterr()

    assert env.run("watch", "--interval", "0") == 1            # khoi2 failed -> evaluate blocked
    out = lines(capsys)
    tagged = [x for x in out if x.startswith("[")]
    assert all(x.split("]")[0] + "]" in ("[XONG]", "[LOI]", "[HUY]", "[CANH-BAO]") for x in tagged)
    done = [x for x in tagged if x.startswith("[XONG]")]
    assert len(done) == 6, "\n".join(out)                                      # prepare + khoi1,3,4,5,6
    loi = [x for x in tagged if x.startswith("[LOI]")]
    assert len(loi) == 1 and "oct-r1-khoi2" in loi[0] and "boom" in loi[0]
    assert sum(1 for x in out if x.startswith("    | ")) == 30  # last 30 log lines printed
    warns = [x for x in tagged if x.startswith("[CANH-BAO]")]
    assert sum("từ chối" in w for w in warns) == 1             # refused push: exactly one warning
    assert any("tải kết quả chưa xong" in w for w in warns)    # interrupted download restarted
    assert any("evaluate" in w or "danh-gia" in w for w in warns)

    runs = env.root / "runs"
    today = __import__("datetime").date.today().isoformat()
    k1 = runs / f"{today}_r1_khoi1"
    for sub in ("cau-hinh", "models", "chi-so", "nhat-ky"):
        assert (k1 / sub).is_dir(), sorted(str(x.relative_to(k1)) for x in k1.rglob('*'))
    assert (k1 / "manifest.json").is_file() and (k1 / "notebook.ipynb").is_file() and not (k1 / "ket-qua").exists()
    assert not (k1 / "_t").exists()
    assert len(list((k1 / "models").glob("*.pt"))) == 8
    assert not list(runs.rglob("*.npy"))                       # big arrays never fetched
    prep = runs / f"{today}_r1_tien-xu-ly"
    assert (prep / "split_summary.csv").is_file() and (prep / "prepare_meta.json").is_file()
    k2 = runs / f"{today}_r1_khoi2"
    assert len((k2 / "nhat-ky" / "30-dong-cuoi.txt").read_text(encoding="utf-8").splitlines()) == 30
    rows = table_rows(env.root)
    assert len(rows) == 5 * 9 and {r["khoi"] for r in rows} == {"1", "3", "4", "5", "6"}
    r = next(x for x in rows if x["khoi"] == "1" and x["key"] == "M4")
    assert r["kd_T"] == "4.0" and r["config_digest"] == "abc" and r["train_seconds"] == "106"
    assert r["model_path"].startswith(f"runs/{today}_r1_khoi1/models/") and r["kernel_slug"] == "oct-r1-khoi1"
    assert (env.root / "so-sanh" / "bang-tong-hop.csv").read_bytes().startswith(b"\xef\xbb\xbf")

    # same slug again needs --lai; retry becomes attempt 2 with its own folder
    assert env.run("push", "khoi2", "--run-id", "r1", "--kd-T", "4", "--kd-alpha", "0.5") == 1
    assert "--lai" in capsys.readouterr().out
    assert env.run("push", "khoi2", "--run-id", "r1", "--kd-T", "4", "--kd-alpha", "0.5", "--lai") == 0
    capsys.readouterr()
    assert env.run("watch", "--interval", "0") == 0
    out = lines(capsys)
    assert sum(x.startswith("[XONG]") for x in out) == 2       # khoi2 attempt 2 + evaluate
    assert (runs / f"{today}_r1_khoi2_thu2" / "manifest.json").is_file()
    assert (k2 / "nhat-ky" / "30-dong-cuoi.txt").is_file()     # first attempt untouched
    assert (runs / f"{today}_r1_danh-gia" / "ket-qua.csv").is_file()
    rows = table_rows(env.root)
    assert len(rows) == 6 * 9
    before = (env.root / "so-sanh" / "bang-tong-hop.csv").read_bytes()
    kr.update_table(kr.Ctx(env.root, "tester", env.source), json.loads((runs / "jobs.json").read_text(encoding="utf-8")))
    assert (env.root / "so-sanh" / "bang-tong-hop.csv").read_bytes() == before
    store = json.loads((runs / "jobs.json").read_text(encoding="utf-8"))
    assert [a["attempt"] for a in store["attempts"] if a["slug"] == "oct-r1-khoi2"] == [1, 2]
    assert all(a["config_digest"] == config.TrainConfig().digest() for a in store["attempts"] if a["pushed_at"])
    assert env.run("watch", "--interval", "0") == 0            # nothing left: exits at once
    assert lines(capsys) == []
    assert env.run("status") == 0 and "complete" in capsys.readouterr().out


def test_bad_sha_and_notebook_copy(env, capsys):
    env.set(bad_sha="oct-r1-khoi1")
    assert env.run("push", "prepare", "khoi1", "--run-id", "r1") == 0
    assert env.run("watch", "--interval", "0") == 0
    out = lines(capsys)
    assert any(x.startswith("[CANH-BAO]") and "sha256 sai" in x and "M4" in x for x in out)
    assert any(x.startswith("[XONG]") and "khoi1" in x for x in out)


def test_download_command_and_cancel(env, capsys):
    env.set(finals={"oct-r1-tien-xu-ly": ["CANCEL_ACKNOWLEDGED"]})
    assert env.run("push", "prepare", "--run-id", "r1") == 0
    assert env.run("download", "prepare", "--run-id", "r1") == 1     # not finished yet
    capsys.readouterr()
    assert env.run("watch", "--interval", "0") == 0
    assert any(x.startswith("[HUY]") for x in lines(capsys))


def test_path_too_long(env, tmp_path, capsys):
    deep = tmp_path / ("a" * 60) / ("b" * 60) / ("c" * 60)
    rc = kr.main(["push", "prepare", "--run-id", "r1", "--root", str(deep), "--user", "tester", "--src", str(env.source)])
    assert rc == 2 and "quá dài" in capsys.readouterr().out
    assert not deep.exists()


def test_parse_helpers():
    assert kr.clean_text("b'abc has status \"x\"'") == 'abc has status "x"'
    assert kr.classify_status("KernelWorkerStatus.COMPLETE") == "complete"
    assert kr.classify_status("b'ERROR'") == "error"
    assert kr.classify_status("CANCEL_ACKNOWLEDGED") == "cancelled"
    assert kr.classify_status("RUNNING") == "running" and kr.classify_status("???") is None
    assert bn.parse_job("khoi6") == ("train", 5) and bn.parse_job("prepare") == ("prepare", None)
    with pytest.raises(ValueError):
        bn.parse_job("khoi7")


def test_smoke_run_is_separate(env, capsys):
    assert env.run("push", "prepare", "--run-id", "r1") == 0
    assert env.run("push", "khoi1", "--run-id", "r1", "--smoke", "--xep-hang") == 0
    assert env.run("watch", "--interval", "0") == 0
    today = __import__("datetime").date.today().isoformat()
    assert (env.root / "runs" / f"{today}_r1_khoi1_chay-thu" / "manifest.json").is_file()
    assert not (env.root / "so-sanh" / "bang-tong-hop.csv").exists() or table_rows(env.root) == []
    store = json.loads((env.root / "runs" / "jobs.json").read_text(encoding="utf-8"))
    assert kr.latest(store, "train", "r1", 0) is None                       # evaluate must not accept it
    assert kr.latest(store, "train", "r1", 0, smoke=True)["slug"] == "oct-r1-khoi1-chay-thu"
    assert env.run("push", "khoi1", "--run-id", "r1") == 0                  # real run needs no --lai
    assert env.run("watch", "--interval", "0") == 0
    assert (env.root / "runs" / f"{today}_r1_khoi1" / "manifest.json").is_file()
    assert len(table_rows(env.root)) == 9


def test_push_and_watch_do_not_overwrite_each_other(env):
    watcher, pusher = (kr.Ctx(env.root, "tester", env.source) for _ in range(2))
    s = watcher.load()
    a = kr.new_attempt(s, "prepare", "r1", None, None, False)
    watcher.save(s)
    sp, sw = pusher.load(), watcher.load()
    kr.new_attempt(sp, "train", "r1", 0, {"grid": True}, False)
    sw["attempts"][0]["state"] = "complete"
    watcher.save(sw)
    pusher.save(sp)                        # stale copy of `prepare` must not win
    watcher.save(sw)                       # and the new attempt must survive
    final = {x["id"]: x["state"] for x in watcher.load()["attempts"]}
    assert final == {a["id"]: "complete", "oct-r1-khoi1#1": "queued"}


def test_evaluate_notebook_uses_both_gpus(env, tmp_path):
    e = bn.build_job("evaluate", "r1", user="tester", src_dir=env.source, out_root=tmp_path)
    src = "\n".join(c.source for c in nbformat.read(str(e / "notebook.ipynb"), as_version=4).cells)
    assert '"--gpus", "0,1"' in src and "danh-gia/chi-so/*.csv" in src and "ket-luan.md" in src


def test_login_expiry_check(tmp_path):
    import datetime as dt
    now = dt.datetime(2026, 12, 20, 10, 0, tzinfo=dt.timezone.utc)
    f = tmp_path / "credentials.json"
    assert kr.login_expires_soon(f, now) is False                             # no OAuth file
    for minutes, expected in ((60, False), (5, True), (-20, True)):
        f.write_text(json.dumps({"access_token_expiration": (now + dt.timedelta(minutes=minutes)).isoformat()}))
        assert kr.login_expires_soon(f, now) is expected
