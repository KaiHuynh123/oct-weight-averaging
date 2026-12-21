"""Push, watch, and download Kaggle kernels for the OCT experiment.

Commands (all messages are in Vietnamese):
  python code/tools/kaggle_runner.py push --run-id r1 --user NAME prepare khoi1 [--lai] [--xep-hang] [--smoke]
  python code/tools/kaggle_runner.py watch --interval 120 --max-parallel 2
  python code/tools/kaggle_runner.py status [--run-id r1]
  python code/tools/kaggle_runner.py download --run-id r1 khoi1

State lives in runs/jobs.json. Env OCT_KAGGLE_CMD overrides the kaggle command
(JSON list or a single path); OCT_BACKOFF sets the retry backoff base in seconds.
"""
from __future__ import annotations

import argparse
import ast
import csv
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    import build_notebooks as bn
except ImportError:  # imported as tools.kaggle_runner
    from tools import build_notebooks as bn

ROOT = bn.ROOT
MAX_PATH = 240
PATH_RESERVE = 70          # longest file name below an attempt folder (models/..., temp prefix)
TERMINAL = ("complete", "error", "cancelled")
ACTIVE = ("pushed", "running")
GPU_KINDS = ("train", "evaluate")
TIMEOUT_PUSH, TIMEOUT_STATUS, TIMEOUT_OUTPUT = 900, 90, 7200
TRANSIENT_RE = re.compile(r"timed? ?out|timeout|connection|temporar|50[234]|reset by peer|remote end|"
                          r"name resolution|ssl|max retries|incompleteread|broken pipe|try again", re.I)
QUOTA_RE = re.compile(r"quota|session|limit|concurrent|too many|maximum|429|exceed", re.I)
OUTPUT_TOP = {"train": "ket-qua", "prepare": "data", "evaluate": "danh-gia"}
PREPARE_PATTERN = r"\.(csv|json|png|log)$"      # never fetch the multi-GB .npy arrays
sleep = time.sleep


class RunnerError(Exception):
    """A user-facing error (message already in Vietnamese)."""


class KaggleTimeout(Exception):
    pass


# ---------------------------------------------------------------- kaggle CLI
def kaggle_cmd() -> list[str]:
    raw = os.environ.get("OCT_KAGGLE_CMD", "").strip()
    if raw.startswith("["):
        return json.loads(raw)
    if raw:
        return [raw]
    exe = shutil.which("kaggle")
    return [exe] if exe else [sys.executable, "-m", "kaggle"]


def clean_text(text: str) -> str:
    """Undo Python bytes repr (b'...') that the CLI prints for some values on Windows."""
    out = []
    for line in text.splitlines():
        m = re.fullmatch(r"\s*b(['\"])(.*)\1\s*", line)
        if m:
            try:
                value = ast.literal_eval(line.strip())
                line = value.decode("utf-8", "replace") if isinstance(value, bytes) else line
            except (ValueError, SyntaxError):
                pass
        out.append(line)
    return "\n".join(out)


def login_expires_soon(cred_file: Path, now: dt.datetime, margin_min: float = 10) -> bool:
    """True if the cached OAuth access token has expired or will within `margin_min` minutes."""
    try:
        when = dt.datetime.fromisoformat(json.loads(cred_file.read_text(encoding="utf-8"))["access_token_expiration"])
    except (OSError, ValueError, KeyError, TypeError):
        return False                      # not an OAuth login: nothing to renew
    return when - now < dt.timedelta(minutes=margin_min)


def keep_login_fresh() -> None:
    """Renew the user's cached login with Kaggle's own SDK before it expires.

    kaggle 2.2.5 only renews 30 minutes AFTER expiry (sign error in access_token_has_expired), so without
    this every command fails for half an hour after each 3-hour token.
    """
    if os.environ.get("OCT_KAGGLE_CMD"):
        return
    if not login_expires_soon(Path.home() / ".kaggle" / "credentials.json", dt.datetime.now(dt.timezone.utc)):
        return
    try:
        from kagglesdk import KaggleClient, KaggleCredentials
        with KaggleClient() as client:
            KaggleCredentials.load(client=client).refresh_access_token()
    except Exception as e:  # the command itself will report the login problem
        say(f"[CANH-BAO] chưa gia hạn được đăng nhập Kaggle ({type(e).__name__}). Nếu lặp lại: chạy 'kaggle auth login'.")


def run_kaggle(args: list, timeout: int, retries: int = 4, retry_timeout: bool = True) -> tuple[int, str]:
    """Run the kaggle CLI; retry transient network errors with exponential backoff."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    base = float(os.environ.get("OCT_BACKOFF", "5"))
    for attempt in range(retries + 1):
        keep_login_fresh()
        try:
            p = subprocess.run(kaggle_cmd() + [str(a) for a in args], capture_output=True, timeout=timeout, env=env)
            rc, text = p.returncode, clean_text(p.stdout.decode("utf-8", "replace") + p.stderr.decode("utf-8", "replace"))
        except subprocess.TimeoutExpired:
            if not retry_timeout:
                raise KaggleTimeout("lệnh kaggle quá thời gian chờ")
            rc, text = 1, "timed out"
        except FileNotFoundError:
            raise RunnerError("Không tìm thấy lệnh kaggle. Cài bằng 'pip install kaggle' và đặt API token trong ~/.kaggle.")
        if rc == 0 or not TRANSIENT_RE.search(text) or attempt == retries:
            return rc, text
        sleep(base * 2 ** attempt)
    return rc, text  # pragma: no cover


# ---------------------------------------------------------------- state
class Ctx:
    def __init__(self, root: Path, user: str, src: Path):
        self.root, self.user, self.src = Path(root), user, Path(src)
        self.jobs_file = self.root / "runs" / "jobs.json"
        self._seen: dict[str, str] = {}

    def _read(self) -> dict:
        if self.jobs_file.is_file():
            return json.loads(self.jobs_file.read_text(encoding="utf-8"))
        return {"version": 1, "attempts": []}

    def load(self) -> dict:
        store = self._read()
        self._seen = {a["id"]: json.dumps(a, sort_keys=True) for a in store["attempts"]}
        return store

    def save(self, store: dict) -> None:
        """Write only the attempts this process changed, so `push` and `watch` can run side by side."""
        disk = {a["id"]: a for a in self._read()["attempts"]}
        for a in store["attempts"]:
            text = json.dumps(a, sort_keys=True)
            if a["id"] not in disk or self._seen.get(a["id"]) != text:
                disk[a["id"]] = a
            self._seen[a["id"]] = text
        store = {**store, "attempts": list(disk.values())}
        self.jobs_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.jobs_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(store, indent=2, ensure_ascii=False), encoding="utf-8")
        for i in range(5):
            try:
                os.replace(tmp, self.jobs_file)
                return
            except PermissionError:  # Windows: antivirus/indexer may hold the file briefly
                sleep(0.2 * (i + 1))
        os.replace(tmp, self.jobs_file)


def say(line: str) -> None:
    print(line, flush=True)


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def attempts_of(store: dict, slug: str) -> list:
    return [a for a in store["attempts"] if a["slug"] == slug]


def latest(store: dict, kind: str, run_id: str, block: int | None = None, smoke: bool = False):
    found = [a for a in store["attempts"] if a["kind"] == kind and a["run_id"] == run_id and a["block"] == block
             and bool(a.get("smoke")) == smoke]
    return max(found, key=lambda a: a["attempt"]) if found else None


def kaggle_id(ctx: Ctx, att: dict) -> str:
    base = f"{ctx.user}/{att['slug']}"
    return f"{base}/{att['version']}" if att.get("version") else base


def check_path(path: Path) -> None:
    if len(str(path)) >= MAX_PATH:
        raise RunnerError(f"Đường dẫn quá dài ({len(str(path))} ký tự, giới hạn {MAX_PATH}): {path}\n"
                          "Hãy đặt dự án ở thư mục ngắn hơn hoặc dùng --root.")


def folder_name(att: dict, today: str) -> str:
    kind, rid = att["kind"], att["run_id"]
    part = {"prepare": "tien-xu-ly", "evaluate": "danh-gia"}.get(kind) or f"khoi{att['block'] + 1}"
    suffix = ("_chay-thu" if att.get("smoke") else "") + (f"_thu{att['attempt']}" if att["attempt"] > 1 else "")
    return f"{today}_{rid}_{part}{suffix}"


def label(att: dict) -> str:
    return f"{att['slug']} (lần {att['attempt']})"


# ---------------------------------------------------------------- dependencies
def dependency_state(store: dict, att: dict) -> str:
    """'ok' if the job may be pushed, 'wait' if dependencies are still coming, 'blocked' if they failed."""
    deps = []
    if att["kind"] in ("train", "evaluate"):
        deps.append(latest(store, "prepare", att["run_id"]))
    if att["kind"] == "evaluate":
        deps += [latest(store, "train", att["run_id"], b) for b in range(bn.N_BLOCKS)]
    states = []
    for d in deps:
        if d is None or d["state"] in ("queued",) + ACTIVE:
            states.append("wait")
        elif d["state"] == "complete":
            states.append("ok")
        else:
            states.append("blocked")
    return "blocked" if "blocked" in states else "wait" if "wait" in states else "ok"


def gpu_busy(store: dict) -> int:
    return sum(1 for a in store["attempts"] if a["kind"] in GPU_KINDS and a["state"] in ACTIVE)


# ---------------------------------------------------------------- push
def push_attempt(ctx: Ctx, store: dict, att: dict) -> str:
    """Try to push; returns 'ok', 'refused', 'error' or 'unknown'. Mutates att."""
    today = dt.date.today().isoformat()
    folder = ctx.root / "runs" / folder_name(att, today)
    check_path(Path(str(folder) + "x" * PATH_RESERVE))
    build = bn.build_job(att["kind"], att["run_id"], att["block"], user=ctx.user, src_dir=ctx.src,
                         out_root=ctx.root / "build", kd=att.get("kd"), smoke=att.get("smoke", False))
    try:
        rc, text = run_kaggle(["kernels", "push", "-p", build], TIMEOUT_PUSH, retry_timeout=False)
    except KaggleTimeout:
        att["msg"] = "push quá thời gian chờ, chưa rõ đã lên Kaggle chưa"
        return "unknown"
    m = re.search(r"Kernel version\s*(\d+)?\s*successfully pushed", text)
    if rc == 0 and m and "Kernel push error" not in text:
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("notebook.ipynb", "kernel-metadata.json", "job-info.json"):
            shutil.copy2(build / name, folder / name)
        att.update(state="pushed", version=int(m.group(1)) if m.group(1) else None, pushed_at=now_iso(),
                   date=today, folder=folder.relative_to(ctx.root).as_posix(), config_digest=bn.TrainConfig().digest(),
                   quota_warned=False, msg="")
        for ln in text.splitlines():
            if ln.startswith("The following are not valid"):
                say(f"[CANH-BAO] {label(att)}: thiếu nguồn dữ liệu. {ln}")
        return "ok"
    att["msg"] = " ".join(text.split())[-300:]
    return "refused" if QUOTA_RE.search(text) else "error"


def try_push(ctx: Ctx, store: dict, att: dict, max_parallel: int) -> bool:
    """Push if dependencies and GPU slots allow. Returns True when the attempt was pushed."""
    dep = dependency_state(store, att)
    if dep == "blocked":
        return False
    if dep == "wait" or (att["kind"] in GPU_KINDS and gpu_busy(store) >= max_parallel):
        return False
    outcome = push_attempt(ctx, store, att)
    if outcome == "ok":
        say(f"- Đã đẩy {label(att)} lên Kaggle (phiên bản {att.get('version') or '?'}).")
    elif outcome == "refused":
        if not att.get("quota_warned"):
            say(f"[CANH-BAO] {label(att)}: Kaggle từ chối đẩy (giới hạn phiên/hạn mức), giữ trong hàng đợi. {att['msg'][-120:]}")
            att["quota_warned"] = True
    elif outcome == "unknown":
        say(f"[CANH-BAO] {label(att)}: {att['msg']}. Kiểm tra trên Kaggle rồi chạy lại nếu cần.")
        att["state"] = "push-error"
        att.update(downloaded=True, notified=True)
    else:
        say(f"[LOI] {label(att)}: đẩy lên Kaggle thất bại: {att['msg'][-200:]}")
        att["state"] = "push-error"
        att.update(downloaded=True, notified=True)
    return outcome == "ok"


def new_attempt(store: dict, kind: str, run_id: str, block, kd, smoke) -> dict:
    slug = bn.slug_for(kind, run_id, block, smoke)
    att = {"id": f"{slug}#{len(attempts_of(store, slug)) + 1}", "kind": kind, "run_id": run_id, "block": block,
           "slug": slug, "attempt": len(attempts_of(store, slug)) + 1, "state": "queued", "version": None,
           "pushed_at": None, "finished_at": None, "date": None, "folder": None, "config_digest": None,
           "kd": kd, "smoke": smoke, "downloaded": False, "notified": False, "dl_fail": 0, "msg": ""}
    store["attempts"].append(att)
    return att


def cmd_push(ctx: Ctx, a) -> int:
    store = ctx.load()
    bad = 0
    specs = ["prepare"] + [f"khoi{i}" for i in range(1, bn.N_BLOCKS + 1)] + ["evaluate"] if a.jobs == ["all"] else a.jobs
    for spec in specs:
        kind, block = bn.parse_job(spec)
        smoke = a.smoke and kind == "train"
        slug = bn.slug_for(kind, a.run_id, block, smoke)
        if attempts_of(store, slug) and not a.lai:
            say(f"[LOI] {slug} đã được đẩy trước đó. Muốn chạy lại thì thêm --lai (lần thử mới, lần cũ được giữ nguyên).")
            bad += 1
            continue
        kd = None
        if kind == "train":
            if a.kd_T is not None and a.kd_alpha is not None:
                kd = {"T": a.kd_T, "alpha": a.kd_alpha}
            elif block == 0 or a.kd_grid:
                kd = {"grid": True}
            else:
                say(f"[LOI] {slug}: khối này cần --kd-T và --kd-alpha (lấy từ kết quả dò lưới ở khối 1).")
                bad += 1
                continue
        att = new_attempt(store, kind, a.run_id, block, kd, smoke)
        if not a.xep_hang:
            try_push(ctx, store, att, a.max_parallel)
        if att["state"] == "queued":
            say(f"- {label(att)} nằm trong hàng đợi (sẽ được đẩy khi chạy 'watch').")
        ctx.save(store)
    return 1 if bad else 0


# ---------------------------------------------------------------- status
def classify_status(raw: str) -> str | None:
    s = re.sub(r"^b['\"](.*)['\"]$", r"\1", raw.strip()).split(".")[-1].upper()
    if "CANCEL_REQUESTED" in s:
        return "running"
    if "CANCEL" in s:
        return "cancelled"
    if "COMPLETE" in s:
        return "complete"
    if "ERROR" in s or "FAIL" in s:
        return "error"
    if s in ("QUEUED", "RUNNING", "NEW", "STARTING"):
        return "running"
    return None


def poll(ctx: Ctx, att: dict) -> bool:
    """Refresh att['state'] from Kaggle. Returns True if a terminal state was reached."""
    rc, text = run_kaggle(["kernels", "status", kaggle_id(ctx, att)], TIMEOUT_STATUS)
    m = re.search(r'has status\s+"([^"]*)"', text)
    state = classify_status(m.group(1)) if rc == 0 and m else None
    if state is None:
        att["status_fail"] = att.get("status_fail", 0) + 1
        if att["status_fail"] % 5 == 1:
            say(f"[CANH-BAO] {label(att)}: không đọc được trạng thái ({' '.join(text.split())[-120:]}), sẽ thử lại.")
        return False
    att["status_fail"] = 0
    fm = re.search(r'Failure message:\s*"(.*)"', text)
    if fm:
        att["msg"] = fm.group(1)
    att["state"] = state
    if state in TERMINAL:
        att["finished_at"] = now_iso()
        return True
    return False


# ---------------------------------------------------------------- download
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def move_tree(src: Path, dst: Path) -> None:
    """Merge src into dst, replacing files; every destination path is length-checked."""
    for p in sorted(src.rglob("*")):
        target = dst / p.relative_to(src)
        check_path(target)
        if p.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(p, target)


def log_tail(log_file: Path, n: int = 30) -> list[str]:
    if not log_file.is_file():
        return []
    raw = log_file.read_text(encoding="utf-8", errors="replace")
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            raw = "".join(x.get("data", "") if isinstance(x, dict) else str(x) for x in data)
    except ValueError:
        pass
    return [ln for ln in raw.splitlines() if ln.strip()][-n:]


def verify_models(folder: Path) -> list[str]:
    manifest = folder / "manifest.json"
    if not manifest.is_file():
        return ["thiếu manifest.json"]
    problems = []
    for m in json.loads(manifest.read_text(encoding="utf-8")).get("models", []):
        f = folder / "models" / Path(m["file"]).name
        if not f.is_file():
            problems.append(f"thiếu file {f.name}")
        elif sha256_of(f).lower() != str(m.get("sha256", "")).lower():
            problems.append(f"sha256 sai: {f.name}")
    return problems


def download_attempt(ctx: Ctx, att: dict) -> tuple[bool, str]:
    """Download output into the attempt folder. Returns (ok, error message)."""
    folder = ctx.root / att["folder"]
    tmp = folder / "_t"
    shutil.rmtree(tmp, ignore_errors=True)       # an interrupted earlier download is restarted cleanly
    tmp.mkdir(parents=True, exist_ok=True)
    cmd = ["kernels", "output", kaggle_id(ctx, att), "-p", tmp, "-o", "-q"]
    if att["kind"] == "prepare":
        cmd += ["--file-pattern", PREPARE_PATTERN]
    rc, text = run_kaggle(cmd, TIMEOUT_OUTPUT)
    if rc != 0:
        return False, " ".join(text.split())[-200:]
    top = tmp / OUTPUT_TOP[att["kind"]]
    if top.is_dir():
        move_tree(top, folder)
    (folder / "nhat-ky").mkdir(exist_ok=True)
    for log in tmp.glob("*.log"):
        os.replace(log, folder / "nhat-ky" / f"kaggle-{log.name}")
    shutil.rmtree(tmp, ignore_errors=True)
    return True, ""


def read_val_f1(folder: Path) -> dict:
    f = folder / "chi-so" / "val_metrics.csv"
    if not f.is_file():
        return {}
    with open(f, encoding="utf-8", newline="") as fh:
        return {r["key"]: r.get("macro_f1", "") for r in csv.DictReader(fh)}


def finish(ctx: Ctx, store: dict, att: dict) -> None:
    """Download if needed, then print the single summary line for the event."""
    if not att["downloaded"]:
        try:
            ok, err = download_attempt(ctx, att)
        except RunnerError as e:
            ok, err = False, str(e)
        if not ok:
            att["dl_fail"] += 1
            if att["dl_fail"] >= 5:
                att.update(downloaded=True, notified=True)
                say(f"[LOI] {label(att)}: tải kết quả thất bại 5 lần ({err}). Chạy 'download' để thử lại.")
            else:
                say(f"[CANH-BAO] {label(att)}: tải kết quả chưa xong ({err}), sẽ tải lại từ đầu.")
            return
        att["downloaded"], att["dl_fail"] = True, 0
        if att["kind"] == "train" and att["state"] == "complete":
            update_table(ctx, store)
    if att["notified"]:
        return
    folder = ctx.root / att["folder"]
    minutes = ""
    if att.get("pushed_at") and att.get("finished_at"):
        d = dt.datetime.fromisoformat(att["finished_at"]) - dt.datetime.fromisoformat(att["pushed_at"])
        minutes = f", chạy {int(d.total_seconds() // 60)} phút"
    if att["state"] == "complete":
        problems = verify_models(folder) if att["kind"] == "train" else []
        f1 = read_val_f1(folder)
        extra = " | F1 kiểm định: " + ", ".join(f"{k}={float(v):.4f}" for k, v in f1.items() if v) if f1 else ""
        say(f"[XONG] {label(att)} hoàn tất{minutes}; đã tải về {att['folder']}{extra}")
        if problems:
            say(f"[CANH-BAO] {label(att)}: kiểm tra toàn vẹn thất bại: {'; '.join(problems)}")
    elif att["state"] == "error":
        tail = log_tail(next((folder / "nhat-ky").glob("kaggle-*.log"), Path("none")))
        (folder / "nhat-ky").mkdir(exist_ok=True)
        (folder / "nhat-ky" / "30-dong-cuoi.txt").write_text("\n".join(tail), encoding="utf-8")
        say(f"[LOI] {label(att)} thất bại{minutes}: {att.get('msg') or 'xem nhật ký'}; log lưu ở {att['folder']}/nhat-ky")
        for ln in tail:
            say(f"    | {ln}")
    else:
        say(f"[HUY] {label(att)} bị hủy{minutes}; phần kết quả có sẵn đã tải về {att['folder']}")
    att["notified"] = True


# ---------------------------------------------------------------- comparison table
TABLE_COLS = ["date", "run_id", "khoi", "attempt", "key", "oa", "macro_f1", "se_CNV", "se_DME", "se_DRUSEN",
              "se_NORMAL", "nll", "ece", "kd_T", "kd_alpha", "config_digest", "train_seconds", "model_path",
              "kernel_slug"]


def update_table(ctx: Ctx, store: dict) -> None:
    """Rebuild so-sanh/bang-tong-hop.csv from all downloaded, completed train attempts (idempotent)."""
    rows = []
    for att in sorted(store["attempts"], key=lambda a: (a["run_id"], a["block"] or 0, a["attempt"])):
        if att["kind"] != "train" or att["state"] != "complete" or not att["downloaded"] or att.get("smoke"):
            continue
        folder = ctx.root / att["folder"]
        vm = folder / "chi-so" / "val_metrics.csv"
        if not vm.is_file():
            continue
        conf = {}
        if (folder / "cau-hinh" / "config.json").is_file():
            conf = json.loads((folder / "cau-hinh" / "config.json").read_text(encoding="utf-8"))
        models = {}
        if (folder / "manifest.json").is_file():
            for m in json.loads((folder / "manifest.json").read_text(encoding="utf-8")).get("models", []):
                models[m["key"]] = m
        with open(vm, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                m = models.get(r["key"], {})
                rows.append({
                    "date": att["date"], "run_id": att["run_id"], "khoi": att["block"] + 1, "attempt": att["attempt"],
                    "key": r["key"], **{c: r.get(c, "") for c in ("oa", "macro_f1", "se_CNV", "se_DME", "se_DRUSEN",
                                                                 "se_NORMAL", "nll", "ece")},
                    "kd_T": conf.get("kd_T", ""), "kd_alpha": conf.get("kd_alpha", ""),
                    "config_digest": conf.get("config_digest") or att.get("config_digest") or "",
                    "train_seconds": m.get("train_seconds", ""),
                    "model_path": f"{att['folder']}/models/{Path(m['file']).name}" if m.get("file") else "",
                    "kernel_slug": att["slug"]})
    out = ctx.root / "so-sanh" / "bang-tong-hop.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TABLE_COLS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out)


# ---------------------------------------------------------------- watch / status / download
def pending_work(store: dict) -> list:
    return [a for a in store["attempts"]
            if a["state"] in ("queued",) + ACTIVE or (a["state"] in TERMINAL and not a["downloaded"])]


def cmd_watch(ctx: Ctx, a) -> int:
    scope = (lambda x: x["run_id"] == a.run_id) if a.run_id else (lambda x: True)
    warned_blocked: set = set()
    while True:
        store = ctx.load()
        mine = [x for x in store["attempts"] if scope(x)]
        for att in [x for x in mine if x["state"] in ACTIVE]:
            poll(ctx, att)
            ctx.save(store)
        for att in [x for x in mine if x["state"] in TERMINAL and not (x["downloaded"] and x["notified"])]:
            finish(ctx, store, att)
            ctx.save(store)
        queued = sorted([x for x in mine if x["state"] == "queued"],
                        key=lambda x: (["prepare", "train", "evaluate"].index(x["kind"]), x["block"] or 0))
        for att in queued:
            if dependency_state(store, att) != "ok":
                continue
            if att["kind"] in GPU_KINDS and gpu_busy(store) >= a.max_parallel:
                continue
            ok = try_push(ctx, store, att, a.max_parallel)
            ctx.save(store)
            if not ok and att["state"] == "queued":
                break  # refused: do not hammer Kaggle with the rest
        store = ctx.load()
        work = [x for x in pending_work(store) if scope(x)]
        stuck = [x for x in work if x["state"] == "queued" and dependency_state(store, x) == "blocked"]
        if work and len(stuck) == len(work):
            for x in stuck:
                if x["id"] not in warned_blocked:
                    say(f"[CANH-BAO] {label(x)}: bước phụ thuộc đã lỗi hoặc bị hủy, không thể đẩy. Sửa rồi dùng 'push --lai'.")
                    warned_blocked.add(x["id"])
            return 1
        if not work:
            return 0
        sleep(a.interval)


def cmd_status(ctx: Ctx, a) -> int:
    store = ctx.load()
    for att in store["attempts"]:
        if a.run_id and att["run_id"] != a.run_id:
            continue
        if att["state"] in ACTIVE:
            poll(ctx, att)
        say(f"{att['slug']:<28} lần {att['attempt']}  {att['state']:<10} tải về: {'có' if att['downloaded'] else 'chưa'}"
            f"  {att['folder'] or '-'}")
    ctx.save(store)
    return 0


def cmd_download(ctx: Ctx, a) -> int:
    store = ctx.load()
    kind, block = bn.parse_job(a.job)
    att = latest(store, kind, a.run_id, block, a.smoke)
    if att is None:
        say(f"[LOI] chưa có lần chạy nào cho {a.job} trong run {a.run_id}.")
        return 1
    if att["state"] in ACTIVE:
        poll(ctx, att)
    if att["state"] not in TERMINAL:
        say(f"{label(att)} chưa kết thúc (trạng thái: {att['state']}).")
        ctx.save(store)
        return 1
    att.update(downloaded=False, notified=False, dl_fail=0)
    finish(ctx, store, att)
    ctx.save(store)
    return 0 if att["downloaded"] else 1


def make_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", default=str(ROOT), help="thư mục gốc dự án")
    common.add_argument("--user", help="tên tài khoản Kaggle (hoặc code/tools/settings.json)")
    common.add_argument("--src", default=str(bn.CODE_DIR / "octsoup"))
    ap = argparse.ArgumentParser(description="Điều khiển notebook Kaggle cho thực nghiệm OCT.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("push", parents=[common], help="đẩy job lên Kaggle")
    p.add_argument("jobs", nargs="+", help="prepare, khoi1..khoi6, evaluate hoặc all")
    p.add_argument("--run-id", required=True)
    p.add_argument("--lai", action="store_true", help="chạy lại một job đã đẩy (lần thử mới)")
    p.add_argument("--xep-hang", action="store_true", help="chỉ xếp hàng, để 'watch' đẩy")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--kd-grid", action="store_true")
    p.add_argument("--kd-T", type=float)
    p.add_argument("--kd-alpha", type=float)
    p.add_argument("--max-parallel", type=int, default=2)
    p = sub.add_parser("watch", parents=[common], help="theo dõi, tự đẩy hàng đợi và tải kết quả")
    p.add_argument("--run-id")
    p.add_argument("--interval", type=float, default=120)
    p.add_argument("--max-parallel", type=int, default=2)
    p = sub.add_parser("status", parents=[common], help="xem trạng thái các lần chạy")
    p.add_argument("--run-id")
    p = sub.add_parser("download", parents=[common], help="tải (lại) kết quả một job")
    p.add_argument("job")
    p.add_argument("--smoke", action="store_true", help="lần chạy thử, không phải lần chạy thật")
    p.add_argument("--run-id", required=True)
    return ap


def main(argv=None) -> int:
    a = make_parser().parse_args(argv)
    try:
        ctx = Ctx(Path(a.root), bn.resolve_user(a.user), Path(a.src))
        return {"push": cmd_push, "watch": cmd_watch, "status": cmd_status, "download": cmd_download}[a.cmd](ctx, a)
    except (RunnerError, ValueError, FileNotFoundError) as e:
        say(f"[LOI] {e}")
        return 2


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
