"""model_setup.py - Focus: preflight checks + resumable model pull via local Ollama.

Stdlib only (no Pillow/mss), so it is cheap to import and fully testable offline.
HTTP and free-disk lookups are injectable. Nothing here raises to the caller:
ensure_model() always returns a SetupResult carrying a SetupCode.

Resumability: Ollama keeps partially downloaded layers, so re-running the pull
(automatically on a dropped stream, or by the user later) continues where it stopped.

Typical use from app.py (background thread):

    setup = ModelSetup()                       # model from config.json or DEFAULT_MODEL
    result = setup.ensure_model(progress_cb=lambda p: ..., cancel_fn=lambda: stop.is_set())

CLI smoke test:  python model_setup.py --check   |   python model_setup.py --pull
"""
from __future__ import annotations

import atexit
import http.client
import json
import logging
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, Iterable, List, Optional, Tuple

log = logging.getLogger("focus.model_setup")

APP_NAME = "Focus"                  # user-facing name
DATA_DIR_NAME = "FocusGuard"        # on-disk folder: ~/Library/Application Support/FocusGuard
OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3.5:2b-q4_K_M"

# Approximate download sizes (bytes) used for the preflight disk check only.
ESTIMATED_MODEL_BYTES = {"qwen3.5:2b-q4_K_M": 2_700_000_000, "qwen2.5vl:3b": 3_400_000_000, "qwen2.5vl:7b": 6_300_000_000}
DEFAULT_ESTIMATE_BYTES = 8_000_000_000     # unknown tags: be conservative
DISK_HEADROOM_BYTES = 1_000_000_000
TAGS_TIMEOUT_S = 3.0
PULL_TIMEOUT_S = 120.0


# --------------------------------------------------------------------- paths
def app_support_dir(home: Optional[str] = None) -> str:
    return os.path.join(home or os.path.expanduser("~"), "Library", "Application Support", DATA_DIR_NAME)


def models_dir(home: Optional[str] = None) -> str:
    return os.path.join(app_support_dir(home), "models")


def config_path(home: Optional[str] = None) -> str:
    return os.path.join(app_support_dir(home), "config.json")


def ollama_models_dir(env: Optional[Dict[str, str]] = None, home: Optional[str] = None) -> str:
    """Where the Ollama server stores pulled weights (what the disk check measures)."""
    env = os.environ if env is None else env
    custom = env.get("OLLAMA_MODELS")
    if custom:
        return os.path.expanduser(custom)
    return os.path.join(home or os.path.expanduser("~"), ".ollama", "models")


# -------------------------------------------------------------------- config
def load_config(path: Optional[str] = None) -> dict:
    try:
        with open(path or config_path(), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_config(cfg: dict, path: Optional[str] = None) -> bool:
    """Atomic write. Returns False (never raises) if the file can't be written."""
    path = path or config_path()
    tmp = None
    try:
        folder = os.path.dirname(path)
        os.makedirs(folder, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, sort_keys=True)
        os.replace(tmp, path)
        return True
    except (OSError, TypeError, ValueError):
        if tmp:
            try:
                os.remove(tmp)
            except OSError:
                pass
        return False


def configured_model(path: Optional[str] = None) -> str:
    m = load_config(path).get("model")
    return m.strip() if isinstance(m, str) and m.strip() else DEFAULT_MODEL


def normalize_model(tag: str) -> str:
    """'qwen2.5vl' -> 'qwen2.5vl:latest' (Ollama's implicit tag)."""
    tag = tag.strip()
    return tag if ":" in tag.rsplit("/", 1)[-1] else tag + ":latest"


def format_bytes(n: Optional[int]) -> str:
    if n is None:
        return "unknown"
    return "%.1f GB" % (n / 1e9) if n >= 1e9 else "%d MB" % round(n / 1e6)


def free_bytes(path: str) -> int:
    """Free space on the volume holding `path` (nearest existing ancestor)."""
    p = os.path.abspath(path)
    while not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return shutil.disk_usage(p).free


# ----------------------------------------------------------------- transport
class TransportError(Exception):
    pass


class ConnectionFailed(TransportError):
    """Ollama not reachable, connection refused/reset, or timed out."""


class BadResponse(TransportError):
    """Reply was not the JSON we expected."""


class HttpStatus(TransportError):
    def __init__(self, status: int, body: str = "") -> None:
        super().__init__("HTTP %d: %s" % (status, body[:200]))
        self.status = status
        self.body = body


class UrllibTransport:
    """Default transport. Tests inject a fake with the same two methods."""

    def get_json(self, url: str, timeout: float = TAGS_TIMEOUT_S):
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            raise HttpStatus(e.code, self._body(e)) from e
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
            raise ConnectionFailed(str(e)) from e
        try:
            return json.loads(raw)
        except ValueError as e:
            raise BadResponse("invalid JSON") from e

    def post_stream(self, url: str, payload: dict, timeout: float = PULL_TIMEOUT_S):
        """Generator of raw response lines. Errors surface on first iteration."""
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json"})
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            raise HttpStatus(e.code, self._body(e)) from e
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
            raise ConnectionFailed(str(e)) from e
        try:
            for line in resp:
                yield line
        except (OSError, http.client.HTTPException) as e:
            raise ConnectionFailed(str(e)) from e
        finally:
            resp.close()

    @staticmethod
    def _body(err: urllib.error.HTTPError) -> str:
        try:
            return err.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            return ""


# --------------------------------------------------------------------- types
class SetupCode(str, Enum):
    INSTALLED = "INSTALLED"
    ALREADY_INSTALLED = "ALREADY_INSTALLED"
    OLLAMA_UNREACHABLE = "OLLAMA_UNREACHABLE"
    INSUFFICIENT_DISK = "INSUFFICIENT_DISK"
    HTTP_ERROR = "HTTP_ERROR"
    PULL_FAILED = "PULL_FAILED"
    STREAM_INTERRUPTED = "STREAM_INTERRUPTED"
    BAD_RESPONSE = "BAD_RESPONSE"
    CANCELLED = "CANCELLED"
    UNEXPECTED_ERROR = "UNEXPECTED_ERROR"
    RUNTIME_FAILED = "RUNTIME_FAILED"


_RETRYABLE = (SetupCode.STREAM_INTERRUPTED, SetupCode.OLLAMA_UNREACHABLE)


@dataclass(frozen=True)
class SetupResult:
    code: SetupCode
    message: str
    model: str

    @property
    def ok(self) -> bool:
        return self.code in (SetupCode.INSTALLED, SetupCode.ALREADY_INSTALLED)


@dataclass(frozen=True)
class PullProgress:
    status: str                         # e.g. "pulling manifest", "pulling 1a2b3c4d", "success"
    completed: int = 0                  # bytes, summed over all layers seen so far
    total: int = 0
    percent: Optional[float] = None     # 0-100, never decreases; None until a size is known
    digest: str = ""


@dataclass(frozen=True)
class DiskCheck:
    ok: bool
    free_bytes: Optional[int]           # None = could not be determined (not blocking)
    required_bytes: int
    path: str


@dataclass(frozen=True)
class Preflight:
    reachable: bool
    installed: bool
    disk: DiskCheck

    @property
    def needs_download(self) -> bool:
        return self.reachable and not self.installed


class _ProgressTracker:
    """Folds Ollama's per-layer stream events into one monotonic progress value."""

    def __init__(self, cb: Optional[Callable[[PullProgress], None]]) -> None:
        self._cb = cb
        self._layers: Dict[str, List[int]] = {}     # digest -> [completed, total]
        self._last_key = None
        self._last_pct = 0.0
        self.lines_seen = 0

    def _sums(self):
        comp = sum(c for c, _ in self._layers.values())
        tot = sum(t for _, t in self._layers.values())
        return comp, tot

    def _call(self, p: PullProgress) -> None:
        if self._cb is None:
            return
        try:
            self._cb(p)
        except Exception:  # noqa: BLE001 - a UI bug must not kill the download
            log.exception("progress callback failed")

    def feed(self, obj: dict) -> None:
        self.lines_seen += 1
        status = str(obj.get("status", ""))
        digest = obj.get("digest") or ""
        total, done = obj.get("total"), obj.get("completed")
        if digest and isinstance(total, int) and not isinstance(total, bool) and total > 0:
            done = done if isinstance(done, int) and not isinstance(done, bool) else 0
            self._layers[digest] = [min(max(done, 0), total), total]
        comp, tot = self._sums()
        pct = None
        if tot > 0:
            pct = max(self._last_pct, min(100.0, comp * 100.0 / tot))
            self._last_pct = pct
        key = (status, None if pct is None else round(pct, 1))
        if key == self._last_key:
            return
        self._last_key = key
        self._call(PullProgress(status, comp, tot, pct, digest))

    def finish(self) -> None:
        for layer in self._layers.values():
            layer[0] = layer[1]
        comp, tot = self._sums()
        self._last_pct = 100.0
        self._call(PullProgress("success", comp, tot, 100.0))


# ------------------------------------------------------------- Ollama runtime
OLLAMA_HOST = "127.0.0.1"
DEFAULT_PORT = 11434                # a system / user-run Ollama
MANAGED_PORT = 11435                # the server Focus starts itself, isolated from DEFAULT_PORT
RUNTIME_ARCHIVE_URL = "https://ollama.com/download/ollama-darwin.tgz"
RUNTIME_STATUS = "AI runtime"       # PullProgress.status while the archive downloads
SYSTEM_APP_BINARY = "/Applications/Ollama.app/Contents/Resources/ollama"
START_TIMEOUT_S = 30.0

_active = {"url": OLLAMA_URL, "store": None}     # server every ModelSetup talks to by default


def _url(port: int) -> str:
    return "http://%s:%d" % (OLLAMA_HOST, port)


def get_base_url() -> str:
    return _active["url"]


def set_active_runtime(url: str, store_dir: Optional[str] = None) -> None:
    """store_dir: where that server keeps weights (None = its own default; used for the disk check)."""
    _active["url"], _active["store"] = url.rstrip("/"), store_dir


def bin_dir(home: Optional[str] = None) -> str:
    return os.path.join(app_support_dir(home), "bin")


def managed_binary(home: Optional[str] = None) -> str:
    return os.path.join(bin_dir(home), "ollama")


def ollama_up(url: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/version", timeout=timeout) as r:
            return 200 <= r.status < 300
    except (OSError, http.client.HTTPException, ValueError):
        return False


def _is_exec(path: str) -> bool:
    return os.path.isfile(path) and os.access(path, os.X_OK)


def _which_ollama() -> Optional[str]:
    # A Finder-launched .app inherits a minimal PATH, so also look where Homebrew / the Ollama CLI link live.
    extra = os.pathsep.join(("/opt/homebrew/bin", "/usr/local/bin"))
    return shutil.which("ollama", path=os.pathsep.join(p for p in (os.environ.get("PATH"), extra) if p))


def find_ollama_binary(home: Optional[str] = None, which_fn=_which_ollama,
                       is_exec: Callable[[str], bool] = _is_exec) -> Optional[Tuple[str, bool]]:
    """(path, is_system) for the first Ollama binary found: Ollama.app, PATH, then Focus's own bin/."""
    for path, system in ((SYSTEM_APP_BINARY, True), (which_fn(), True), (managed_binary(home), False)):
        if path and is_exec(path):
            return path, system
    return None


class RuntimeCode(str, Enum):
    READY_EXTERNAL = "READY_EXTERNAL"       # reusing a server already answering on 11434
    READY_MANAGED = "READY_MANAGED"         # Focus's own `ollama serve` on 11435
    MISSING = "MISSING"                     # no server and no binary anywhere
    START_FAILED = "START_FAILED"
    DOWNLOAD_FAILED = "DOWNLOAD_FAILED"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class RuntimeResult:
    code: RuntimeCode
    message: str = ""
    base_url: str = ""

    @property
    def ok(self) -> bool:
        return self.code in (RuntimeCode.READY_EXTERNAL, RuntimeCode.READY_MANAGED)


class _Cancelled(Exception):
    pass


def download_file(url: str, dest: str, progress_cb=None, cancel_fn=None, opener=None) -> None:
    """Stream `url` to `dest`, reporting PullProgress. Raises _Cancelled / OSError."""
    opener = opener or urllib.request.urlopen
    req = urllib.request.Request(url, headers={"User-Agent": APP_NAME})
    done = 0
    with opener(req, timeout=PULL_TIMEOUT_S) as resp, open(dest, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        while True:
            if cancel_fn and cancel_fn():
                raise _Cancelled()
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if progress_cb:
                progress_cb(PullProgress(RUNTIME_STATUS, done, total, done * 100.0 / total if total else None))
    if total and done != total:
        raise OSError("download incomplete (%d of %d bytes)" % (done, total))


def safe_extract(archive: str, dest: str) -> None:
    """Extract a .tgz into `dest`: regular files, dirs and in-tree symlinks only. Anything that would land
    outside `dest` (absolute path, `..`, escaping symlink) raises ValueError; other member types are skipped."""
    root = os.path.realpath(dest)

    def inside(p: str) -> bool:
        return os.path.commonpath([root, os.path.realpath(p)]) == root

    with tarfile.open(archive, "r:gz") as tar:
        for m in tar.getmembers():
            target = os.path.join(root, m.name)
            if not inside(target):
                raise ValueError("unsafe path in archive: %r" % m.name)
            if m.isdir():
                os.makedirs(target, exist_ok=True)
            elif m.isreg():
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with tar.extractfile(m) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out)
                os.chmod(target, 0o755 if m.mode & 0o111 else 0o644)
            elif m.issym():
                if not inside(os.path.join(os.path.dirname(target), m.linkname)):
                    raise ValueError("unsafe symlink in archive: %r" % m.name)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                os.symlink(m.linkname, target)
            else:
                log.warning("skipping unsupported archive member %r", m.name)


class OllamaRuntime:
    """Finds or starts the Ollama server Focus talks to (installing it if missing). Never raises.

    Order: server already on 11434 -> reuse; Ollama binary found -> managed `ollama serve` on 11435;
    nothing found -> MISSING (the caller may offer install()). The managed server is stopped by
    stop() / atexit, so none outlives Focus."""

    def __init__(self, home: Optional[str] = None, up_fn=ollama_up, find_fn=None, popen=subprocess.Popen,
                 fetch_fn=download_file, sleep_fn: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic, start_timeout: float = START_TIMEOUT_S) -> None:
        self._home, self._up, self._popen, self._fetch = home, up_fn, popen, fetch_fn
        self._find = find_fn or (lambda: find_ollama_binary(home))
        self._sleep, self._clock, self._timeout = sleep_fn, clock, start_timeout
        self._proc = None
        self._store: Optional[str] = None
        self._registered = False

    # ---- resolve / start / stop
    def resolve(self) -> RuntimeResult:
        try:
            external = _url(DEFAULT_PORT)
            if self._up(external):
                return self._ready(RuntimeCode.READY_EXTERNAL, external, None)
            managed = _url(MANAGED_PORT)
            if self._up(managed):          # ours already (or left by a crash): reuse, never double-start
                store = self._store if self._proc is not None else models_dir(self._home)
                return self._ready(RuntimeCode.READY_MANAGED, managed, store)
            found = self._find()
            if not found:
                return RuntimeResult(RuntimeCode.MISSING, "Ollama isn't installed.")
            return self._start(*found)
        except Exception as e:  # noqa: BLE001 - API boundary: report, don't crash
            log.exception("runtime resolve failed")
            return RuntimeResult(RuntimeCode.START_FAILED, "Couldn't start the AI runtime: %s" % e)

    @staticmethod
    def _ready(code: RuntimeCode, url: str, store: Optional[str]) -> RuntimeResult:
        set_active_runtime(url, store)
        return RuntimeResult(code, "", url)

    def _start(self, binary: str, system: bool) -> RuntimeResult:
        env = dict(os.environ)
        env["OLLAMA_HOST"] = "%s:%d" % (OLLAMA_HOST, MANAGED_PORT)
        store = None
        if not system:                     # a system Ollama keeps using the user's own model folder
            store = env["OLLAMA_MODELS"] = models_dir(self._home)
            os.makedirs(store, exist_ok=True)
        proc = self._popen([binary, "serve"], env=env, stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self._proc, self._store = proc, store
        if not self._registered:
            atexit.register(self.stop)
            self._registered = True
        url = _url(MANAGED_PORT)
        deadline = self._clock() + self._timeout
        while self._clock() < deadline and proc.poll() is None:
            if self._up(url):
                return self._ready(RuntimeCode.READY_MANAGED, url, store)
            self._sleep(0.25)
        self.stop()
        return RuntimeResult(RuntimeCode.START_FAILED, "The AI runtime didn't start.")

    def stop(self, timeout: float = 5.0) -> None:
        proc, self._proc = self._proc, None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    # ---- install
    def install(self, progress_cb=None, cancel_fn=None) -> RuntimeResult:
        """Download + extract the official archive into <app support>/bin, then start it."""
        try:
            self._download_and_extract(progress_cb, cancel_fn)
        except _Cancelled:
            return RuntimeResult(RuntimeCode.CANCELLED, "Download cancelled.")
        except (OSError, ValueError, tarfile.TarError, http.client.HTTPException) as e:
            return RuntimeResult(RuntimeCode.DOWNLOAD_FAILED, "Couldn't download the AI runtime: %s" % e)
        return self.resolve()

    def _download_and_extract(self, progress_cb, cancel_fn) -> None:
        support = app_support_dir(self._home)
        os.makedirs(support, exist_ok=True)
        work = tempfile.mkdtemp(prefix="runtime-", dir=support)      # same volume as bin/ -> atomic replace
        try:
            archive, staged = os.path.join(work, "ollama.tgz"), os.path.join(work, "bin")
            self._fetch(RUNTIME_ARCHIVE_URL, archive, progress_cb, cancel_fn)
            os.makedirs(staged)
            safe_extract(archive, staged)
            exe = os.path.join(staged, "ollama")
            if not os.path.isfile(exe):
                raise ValueError("the download did not contain ollama")
            os.chmod(exe, 0o755)
            shutil.rmtree(bin_dir(self._home), ignore_errors=True)
            os.replace(staged, bin_dir(self._home))
        finally:
            shutil.rmtree(work, ignore_errors=True)


# ------------------------------------------------------------------- service
class ModelSetup:
    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        transport=None,
        disk_free_fn: Callable[[str], int] = free_bytes,
        store_dir: Optional[str] = None,
        required_bytes: Optional[int] = None,
        headroom_bytes: int = DISK_HEADROOM_BYTES,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = normalize_model(model or configured_model())
        self.base_url = (base_url or get_base_url()).rstrip("/")
        self._transport = transport or UrllibTransport()
        self._disk_free = disk_free_fn
        self._store_dir = store_dir or _active["store"] or ollama_models_dir()
        self._required = required_bytes
        self._headroom = headroom_bytes
        self._sleep = sleep_fn

    # ---- preflight
    @property
    def required_bytes(self) -> int:
        est = self._required if self._required is not None else \
            ESTIMATED_MODEL_BYTES.get(self.model, DEFAULT_ESTIMATE_BYTES)
        return est + self._headroom

    def check_disk(self) -> DiskCheck:
        need = self.required_bytes
        try:
            free: Optional[int] = int(self._disk_free(self._store_dir))
        except (OSError, ValueError):
            return DiskCheck(True, None, need, self._store_dir)   # unknown: don't block
        return DiskCheck(free >= need, free, need, self._store_dir)

    def preflight(self) -> Preflight:
        """Raises TransportError only for HTTP-status / bad-JSON problems."""
        disk = self.check_disk()
        try:
            tags = self._transport.get_json(self.base_url + "/api/tags", timeout=TAGS_TIMEOUT_S)
        except ConnectionFailed:
            return Preflight(False, False, disk)
        return Preflight(True, self._is_installed(tags), disk)

    def _is_installed(self, tags) -> bool:
        if not isinstance(tags, dict):
            raise BadResponse("unexpected /api/tags payload")
        models = tags.get("models") or []
        if not isinstance(models, list):
            raise BadResponse("unexpected /api/tags payload")
        names = set()
        for m in models:
            if isinstance(m, dict):
                for key in ("name", "model"):
                    if isinstance(m.get(key), str):
                        names.add(normalize_model(m[key]))
        return self.model in names

    # ---- pull
    def ensure_model(
        self,
        progress_cb: Optional[Callable[[PullProgress], None]] = None,
        cancel_fn: Optional[Callable[[], bool]] = None,
        max_retries: int = 2,
    ) -> SetupResult:
        """Make sure the model is installed. Never raises."""
        try:
            return self._ensure(progress_cb, cancel_fn, max_retries)
        except TransportError as e:
            return self._from_transport_error(e)
        except Exception as e:  # noqa: BLE001 - API boundary: report, don't crash
            log.exception("unexpected setup failure")
            return self._res(SetupCode.UNEXPECTED_ERROR, "Unexpected error during model setup: %s" % e)

    def _ensure(self, progress_cb, cancel_fn, max_retries) -> SetupResult:
        pre = self.preflight()
        if not pre.reachable:
            return self._res(SetupCode.OLLAMA_UNREACHABLE,
                             "Can't reach Ollama at %s. Start Ollama and try again." % self.base_url)
        if pre.installed:
            return self._res(SetupCode.ALREADY_INSTALLED, "%s is already installed." % self.model)
        if not pre.disk.ok:
            return self._res(SetupCode.INSUFFICIENT_DISK,
                             "Not enough disk space: %s needs about %s free, only %s available."
                             % (self.model, format_bytes(pre.disk.required_bytes),
                                format_bytes(pre.disk.free_bytes)))
        tracker = _ProgressTracker(progress_cb)
        attempt = 0
        while True:
            res = self._pull_once(tracker, cancel_fn)
            if res.code in _RETRYABLE and attempt < max_retries and not (cancel_fn and cancel_fn()):
                attempt += 1
                self._sleep(min(2.0 ** attempt, 10.0))
                continue
            return res

    def _pull_once(self, tracker: _ProgressTracker, cancel_fn) -> SetupResult:
        payload = {"model": self.model, "name": self.model, "stream": True}   # "name" for older Ollama
        stream: Optional[Iterable] = None
        try:
            stream = self._transport.post_stream(self.base_url + "/api/pull", payload, timeout=PULL_TIMEOUT_S)
            for raw in stream:
                if cancel_fn and cancel_fn():
                    return self._res(SetupCode.CANCELLED,
                                     "Download cancelled. It will resume where it stopped next time.")
                line = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    obj = None
                if not isinstance(obj, dict):
                    return self._res(SetupCode.BAD_RESPONSE, "Unexpected response from Ollama during download.")
                if obj.get("error"):
                    return self._pull_error(str(obj["error"]))
                if obj.get("status") == "success":
                    tracker.finish()
                    return self._res(SetupCode.INSTALLED, "%s is ready." % self.model)
                tracker.feed(obj)
        except ConnectionFailed as e:
            if tracker.lines_seen:
                return self._res(SetupCode.STREAM_INTERRUPTED,
                                 "Download interrupted (%s). Retry to resume where it stopped." % e)
            return self._res(SetupCode.OLLAMA_UNREACHABLE,
                             "Can't reach Ollama at %s. Start Ollama and try again." % self.base_url)
        except TransportError as e:
            return self._from_transport_error(e)
        finally:
            close = getattr(stream, "close", None)
            if close:
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass
        return self._res(SetupCode.STREAM_INTERRUPTED,
                         "Download ended early. Retry to resume where it stopped.")

    # ---- result helpers
    def _res(self, code: SetupCode, message: str) -> SetupResult:
        return SetupResult(code, message, self.model)

    def _pull_error(self, msg: str) -> SetupResult:
        low = msg.lower()
        if "no space left" in low or "disk full" in low:
            return self._res(SetupCode.INSUFFICIENT_DISK, "Ran out of disk space while downloading %s." % self.model)
        return self._res(SetupCode.PULL_FAILED, "Ollama couldn't download %s: %s" % (self.model, msg))

    def _from_transport_error(self, e: TransportError) -> SetupResult:
        if isinstance(e, HttpStatus):
            return self._res(SetupCode.HTTP_ERROR, "Ollama returned HTTP %d. %s" % (e.status, e.body[:120]))
        if isinstance(e, BadResponse):
            return self._res(SetupCode.BAD_RESPONSE, "Unexpected response from Ollama (%s)." % e)
        return self._res(SetupCode.OLLAMA_UNREACHABLE, "Can't reach Ollama at %s. Start Ollama and try again." % self.base_url)


# ----------------------------------------------------------------------- CLI
def _main(argv: Optional[List[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="model_setup", description="Focus model preflight / download")
    ap.add_argument("--model", help="model tag (default: config.json or %s)" % DEFAULT_MODEL)
    ap.add_argument("--check", action="store_true", help="preflight only (the default)")
    ap.add_argument("--pull", action="store_true", help="download if missing")
    args = ap.parse_args(argv)
    setup = ModelSetup(model=args.model)
    print("model        : %s" % setup.model)
    print("config       : %s" % config_path())
    try:
        pre = setup.preflight()
    except TransportError as e:
        print("preflight    : failed (%s)" % e)
        return 1
    print("ollama       : %s" % ("reachable" if pre.reachable else "NOT reachable"))
    print("installed    : %s" % pre.installed)
    print("disk         : %s free, need %s (%s)" % (format_bytes(pre.disk.free_bytes),
                                                  format_bytes(pre.disk.required_bytes),
                                                  "ok" if pre.disk.ok else "INSUFFICIENT"))
    if not args.pull:
        return 0 if pre.reachable else 1

    def show(p: PullProgress) -> None:
        pct = "" if p.percent is None else " %5.1f%%" % p.percent
        print("\r%-28s%s" % (p.status[:28], pct), end="", flush=True)

    res = setup.ensure_model(progress_cb=show)
    print("\n%s: %s" % (res.code.value, res.message))
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(_main())
