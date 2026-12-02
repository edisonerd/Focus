"""vision_engine.py - Focus: RAM-only screen capture, frame diffing, local VLM calls.

Pipeline: mss grab -> Pillow downscale -> imagehash diff -> (changed?) -> Ollama.
No image is ever written to disk. No third-party HTTP deps (stdlib urllib only).
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional

import imagehash
import mss
from PIL import Image

_MSS = getattr(mss, "MSS", None) or mss.mss  # mss.mss is deprecated in newer releases

# --------------------------------------------------------------------------
# Paths (PyInstaller-safe; nothing is ever written inside the .app bundle)
# --------------------------------------------------------------------------
APP_NAME = "Focus"                 # user-facing name
DATA_DIR_NAME = "FocusGuard"       # on-disk folder name (~/Library/Application Support/FocusGuard)


def resource_path(*parts: str) -> str:
    """Resolve a bundled read-only asset path (dev tree or PyInstaller .app)."""
    base = getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, *parts)


def app_support_dir() -> str:
    """Writable data dir: ~/Library/Application Support/FocusGuard (created lazily)."""
    path = os.path.join(os.path.expanduser("~"), "Library", "Application Support", DATA_DIR_NAME)
    os.makedirs(path, exist_ok=True)
    return path


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3.5:2b-q4_K_M"
MAX_EDGE = 640            # longest edge after downscale (spec: 512-768)
JPEG_QUALITY = 70
HASH_SIZE = 8             # 64-bit perceptual hash
HASH_THRESHOLD = 4        # hamming distance <= this => "unchanged"
MAX_TOKENS = 30
HTTP_TIMEOUT = 60


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


# Ollama defaults to a 32768-token context, which inflates the KV cache (~2 GB on a 3B VLM).
# One 640px image + a short prompt + 30 output tokens fits easily in 2048.
DEFAULT_NUM_CTX = _env_int("FOCUS_NUM_CTX", 2048)
MIN_NUM_CTX = 512
# Must exceed the slowest poll interval (60s) or the model reloads on every check.
DEFAULT_KEEP_ALIVE = os.environ.get("FOCUS_KEEP_ALIVE", "2m")

SYSTEM_PROMPT = (
    "You are a strict focus judge. s=1 only if the screen visibly shows the user doing the stated goal. "
    "s=0 for games (chess, puzzles, video games), social media, video/streaming, shopping, news, "
    "and any other entertainment, even if loosely related to the goal, unless the goal explicitly names "
    "that activity. When unsure, s=0. "
    'Reply ONLY with JSON: {"s": 1, "r": "reason"}. r is at most 8 words.'
)


# --------------------------------------------------------------------------
# Capture + downscale + hash (all in memory)
# --------------------------------------------------------------------------
def capture_screen(monitor: int = 1) -> Image.Image:
    """Grab a monitor straight into a PIL image. monitor=0 is all screens combined."""
    with _MSS() as sct:
        mons = sct.monitors
        if monitor >= len(mons):
            monitor = 1 if len(mons) > 1 else 0
        shot = sct.grab(mons[monitor])
        return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")


def downscale(img: Image.Image, max_edge: int = MAX_EDGE) -> Image.Image:
    """Shrink so the longest edge == max_edge (never upscales)."""
    w, h = img.size
    longest = max(w, h)
    if longest <= max_edge:
        return img
    scale = max_edge / float(longest)
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)


def frame_hash(img: Image.Image) -> imagehash.ImageHash:
    return imagehash.phash(img, hash_size=HASH_SIZE)


def encode_jpeg_b64(img: Image.Image, quality: int = JPEG_QUALITY) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class FrameDiffer:
    """Tracks the last hash; reports whether a new frame differs meaningfully."""

    def __init__(self, threshold: int = HASH_THRESHOLD) -> None:
        self.threshold = threshold
        self._last: Optional[imagehash.ImageHash] = None

    def changed(self, img: Image.Image) -> bool:
        h = frame_hash(img)
        if self._last is None or (h - self._last) > self.threshold:
            self._last = h
            return True
        return False

    def reset(self) -> None:
        self._last = None


# --------------------------------------------------------------------------
# Ollama client
# --------------------------------------------------------------------------
class OllamaError(RuntimeError):
    pass


def set_base_url(url: str) -> None:
    """Point all Ollama calls at the active server (existing :11434 or Focus's managed :11435)."""
    global OLLAMA_URL
    OLLAMA_URL = url.rstrip("/")


def _post(path: str, payload: dict, timeout: int = HTTP_TIMEOUT) -> dict:
    req = urllib.request.Request(
        OLLAMA_URL + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as exc:
        raise OllamaError(str(exc)) from exc


def ollama_alive(timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/version", timeout=timeout):
            return True
    except Exception:
        return False


def unload_model(model: str = DEFAULT_MODEL) -> None:
    """Evict the model from RAM (keep_alive: 0). Safe to call when Ollama is down."""
    try:
        _post("/api/generate", {"model": model, "keep_alive": 0}, timeout=10)
    except OllamaError:
        pass


@dataclass
class Verdict:
    on_task: bool
    reason: str
    skipped: bool = False      # True => frame unchanged, previous verdict reused
    latency_s: float = 0.0


_JSON_RE = re.compile(r"\{.*?\}", re.DOTALL)


def parse_verdict(text: str) -> tuple[bool, str]:
    """Tolerant parse of {"s": 0|1, "r": "..."}; raises ValueError if unusable."""
    m = _JSON_RE.search(text or "")
    if not m:
        raise ValueError("no JSON in model output: %r" % (text,))
    data = json.loads(m.group(0))
    s = data.get("s")
    if s not in (0, 1, True, False, "0", "1"):
        raise ValueError("bad 's' value: %r" % (s,))
    return bool(int(s)), str(data.get("r", ""))[:80]


def classify(
    goal: str,
    img_b64: str,
    model: str = DEFAULT_MODEL,
    keep_alive: "str | int" = DEFAULT_KEEP_ALIVE,
    num_ctx: int = DEFAULT_NUM_CTX,
) -> Verdict:
    """keep_alive: Ollama duration ("2m", "90s"), seconds as int, 0 = unload now, -1 = forever."""
    t0 = time.time()
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "keep_alive": keep_alive,
        "think": False,                 # qwen3.5 thinks by default; it would eat the 30-token budget
        "options": {"num_predict": MAX_TOKENS, "temperature": 0, "num_ctx": max(int(num_ctx), MIN_NUM_CTX)},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Focus goal: %s\nIs this screen on-task?" % goal, "images": [img_b64]},
        ],
    }
    out = _post("/api/chat", payload)
    on_task, reason = parse_verdict(out.get("message", {}).get("content", ""))
    return Verdict(on_task, reason, latency_s=time.time() - t0)


# --------------------------------------------------------------------------
# Engine facade used by app/session layer
# --------------------------------------------------------------------------
class VisionEngine:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        monitor: int = 1,
        keep_alive: "str | int" = DEFAULT_KEEP_ALIVE,
        num_ctx: int = DEFAULT_NUM_CTX,
    ) -> None:
        self.model = model
        self.monitor = monitor
        self.keep_alive = keep_alive
        self.num_ctx = num_ctx
        self.differ = FrameDiffer()
        self.last: Optional[Verdict] = None

    def check(self, goal: str, force: bool = False) -> Verdict:
        """Capture -> downscale -> diff -> (maybe) VLM. Unchanged frame reuses last verdict."""
        img = downscale(capture_screen(self.monitor))
        if not self.differ.changed(img) and not force and self.last is not None:
            return Verdict(self.last.on_task, self.last.reason, skipped=True)
        self.last = classify(goal, encode_jpeg_b64(img), self.model, self.keep_alive, self.num_ctx)
        return self.last

    def suspend(self) -> None:
        """Break / pause / stop: stop capture state and free model RAM (keep_alive: 0)."""
        self.differ.reset()
        self.last = None
        unload_model(self.model)


# --------------------------------------------------------------------------
# Self-test:  python vision_engine.py --selftest [--ping]
# --------------------------------------------------------------------------
def _selftest(ping: bool) -> int:
    snap_before = set(os.listdir(os.getcwd()))
    t0 = time.time()
    raw = capture_screen()
    t_cap = time.time() - t0
    small = downscale(raw)
    h1, h2 = frame_hash(small), frame_hash(downscale(capture_screen()))
    b64 = encode_jpeg_b64(small)
    extrema = raw.convert("L").getextrema()

    print("capture      : %dx%d in %.0f ms (type=%s, in-memory)" % (*raw.size, t_cap * 1000, type(raw).__name__))
    print("downscaled   : %dx%d (longest edge %d)" % (*small.size, max(small.size)))
    print("phash        : %s  (second grab: %s, distance=%d)" % (h1, h2, h1 - h2))
    print("jpeg b64     : %.1f KB" % (len(b64) / 1024.0))
    print("pixel range  : min=%d max=%d" % extrema)

    ok = True
    if max(small.size) > MAX_EDGE:
        print("FAIL: downscale exceeded MAX_EDGE"); ok = False
    if extrema[0] == extrema[1]:
        print("WARN: capture is a single flat color - grant Screen Recording permission "
              "to your terminal (System Settings > Privacy & Security > Screen & System Audio Recording)")
    if set(os.listdir(os.getcwd())) != snap_before:
        print("FAIL: new files appeared in cwd"); ok = False
    else:
        print("disk check   : no files written")

    differ = FrameDiffer()
    print("differ       : first=%s, repeat=%s (expect True, False)" % (differ.changed(small), differ.changed(small)))

    if ping:
        print("ollama       : %s" % ("reachable" if ollama_alive() else "NOT reachable at " + OLLAMA_URL))
    print("RESULT       : %s" % ("OK" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest("--ping" in sys.argv))
    print("Usage: python vision_engine.py --selftest [--ping]")
