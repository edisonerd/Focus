"""Unit tests for model_setup.py. Offline: fake transport + injected disk lookups."""
import ast
import json
import os
import re
import socket
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

import model_setup as ms
from model_setup import SetupCode as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GB = 1_000_000_000


def layer(digest, completed, total):
    return {"status": "pulling " + digest[7:15], "digest": digest, "total": total, "completed": completed}


A, B = "sha256:aaaa1111aaaa", "sha256:bbbb2222bbbb"
HAPPY = [
    {"status": "pulling manifest"},
    layer(A, 0, 1000), layer(A, 500, 1000), layer(A, 1000, 1000),
    layer(B, 0, 1000), layer(B, 1000, 1000),
    {"status": "verifying sha256 digest"}, {"status": "writing manifest"}, {"status": "success"},
]
INSTALLED_TAGS = {"models": [{"name": "qwen3.5:2b-q4_K_M", "model": "qwen3.5:2b-q4_K_M"}]}


class FakeTransport:
    """tags: dict or Exception. pulls: list of scripts; a script is a list of dicts /
    raw bytes / Exceptions (raised when reached). One script is consumed per pull."""

    def __init__(self, tags=None, pulls=None):
        self.tags = {"models": []} if tags is None else tags
        self.pulls = list(pulls or [])
        self.get_urls, self.posts = [], []

    def get_json(self, url, timeout=5.0):
        self.get_urls.append(url)
        if isinstance(self.tags, Exception):
            raise self.tags
        return self.tags

    def post_stream(self, url, payload, timeout=60.0):
        self.posts.append((url, payload))
        return self._gen(self.pulls.pop(0) if self.pulls else [])

    @staticmethod
    def _gen(script):
        for item in script:
            if isinstance(item, Exception):
                raise item
            yield json.dumps(item).encode() + b"\n" if isinstance(item, dict) else item


class Base(unittest.TestCase):
    def make(self, tags=None, pulls=None, free=50 * GB, **kw):
        self.t = FakeTransport(tags, pulls)
        self.sleeps = []
        if callable(free):
            disk = free
        else:
            def disk(path):
                return free
        return ms.ModelSetup(model="qwen3.5:2b-q4_K_M", transport=self.t, disk_free_fn=disk,
                             store_dir="/nonexistent/store", sleep_fn=self.sleeps.append, **kw)


class TestPathsAndConfig(unittest.TestCase):
    def test_paths_live_under_application_support(self):
        base = "/tmp/h/Library/Application Support/FocusGuard"
        self.assertEqual(ms.app_support_dir("/tmp/h"), base)
        self.assertEqual(ms.models_dir("/tmp/h"), base + "/models")
        self.assertEqual(ms.config_path("/tmp/h"), base + "/config.json")
        self.assertEqual(ms.APP_NAME, "Focus")
        self.assertNotIn(".app/", ms.app_support_dir() + "/")

    def test_ollama_models_dir(self):
        self.assertEqual(ms.ollama_models_dir(env={}, home="/h"), "/h/.ollama/models")
        self.assertEqual(ms.ollama_models_dir(env={"OLLAMA_MODELS": "/vol/m"}, home="/h"), "/vol/m")

    def test_constants_match_vision_engine(self):
        with open(os.path.join(ROOT, "vision_engine.py"), encoding="utf-8") as f:
            src = f.read()
        for name in ("DEFAULT_MODEL", "OLLAMA_URL", "DATA_DIR_NAME"):
            m = re.search(r'^%s\s*=\s*"([^"]+)"' % name, src, re.M)
            self.assertIsNotNone(m, name)
            self.assertEqual(m.group(1), getattr(ms, name), name)

    def test_stdlib_only(self):
        with open(os.path.join(ROOT, "model_setup.py"), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        mods = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods.update(a.name.split(".")[0] for a in n.names)
            elif isinstance(n, ast.ImportFrom):
                mods.add((n.module or "").split(".")[0])
        self.assertFalse(mods & {"PIL", "mss", "imagehash", "rumps", "requests"})

    def test_config_roundtrip_and_failures(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "sub", "config.json")
            self.assertEqual(ms.load_config(p), {})
            self.assertEqual(ms.configured_model(p), ms.DEFAULT_MODEL)
            self.assertTrue(ms.save_config({"model": " qwen2.5vl:7b "}, p))
            self.assertEqual(ms.configured_model(p), "qwen2.5vl:7b")
            self.assertEqual([f for f in os.listdir(os.path.dirname(p)) if f.endswith(".tmp")], [])
            with open(p, "w") as f:
                f.write("{not json")
            self.assertEqual(ms.load_config(p), {})
            blocker = os.path.join(d, "file")
            open(blocker, "w").close()
            self.assertFalse(ms.save_config({"a": 1}, os.path.join(blocker, "x", "c.json")))
            self.assertFalse(ms.save_config({"a": object()}, os.path.join(d, "c2.json")))

    def test_normalize_and_format(self):
        self.assertEqual(ms.normalize_model("qwen2.5vl"), "qwen2.5vl:latest")
        self.assertEqual(ms.normalize_model(" qwen3.5:2b-q4_K_M "), "qwen3.5:2b-q4_K_M")
        self.assertEqual(ms.normalize_model("localhost:5000/m"), "localhost:5000/m:latest")
        self.assertEqual(ms.format_bytes(3_400_000_000), "3.4 GB")
        self.assertEqual(ms.format_bytes(250_000_000), "250 MB")
        self.assertEqual(ms.format_bytes(None), "unknown")

    def test_free_bytes_uses_nearest_existing_ancestor(self):
        self.assertGreater(ms.free_bytes("/definitely/not/here/at/all"), 0)


class TestPreflight(Base):
    def test_unreachable_does_not_raise(self):
        s = self.make(tags=ms.ConnectionFailed("refused"))
        pre = s.preflight()
        self.assertFalse(pre.reachable)
        self.assertFalse(pre.needs_download)
        self.assertEqual(self.t.get_urls, ["http://127.0.0.1:11434/api/tags"])

    def test_installed_detection(self):
        self.assertTrue(self.make(tags=INSTALLED_TAGS).preflight().installed)
        pre = self.make(tags={"models": [{"name": "qwen3:8b"}]}).preflight()
        self.assertFalse(pre.installed)
        self.assertTrue(pre.needs_download)
        self.assertFalse(self.make(tags={"models": None}).preflight().installed)
        s = ms.ModelSetup(model="qwen2.5vl", transport=FakeTransport({"models": [{"name": "qwen2.5vl:latest"}]}),
                          disk_free_fn=lambda p: 10 * GB)
        self.assertTrue(s.preflight().installed)

    def test_disk_thresholds(self):
        need = 2_700_000_000 + ms.DISK_HEADROOM_BYTES
        self.assertTrue(self.make(free=need).check_disk().ok)
        d = self.make(free=need - 1).check_disk()
        self.assertFalse(d.ok)
        self.assertEqual(d.required_bytes, need)
        self.assertEqual(self.make(required_bytes=100, headroom_bytes=0, free=100).check_disk().ok, True)

    def test_unknown_model_uses_conservative_estimate(self):
        s = ms.ModelSetup(model="mystery:1b", transport=FakeTransport(), disk_free_fn=lambda p: 1)
        self.assertEqual(s.required_bytes, ms.DEFAULT_ESTIMATE_BYTES + ms.DISK_HEADROOM_BYTES)

    def test_disk_lookup_failure_does_not_block(self):
        def boom(path):
            raise OSError("nope")
        d = self.make(free=boom).check_disk()
        self.assertTrue(d.ok)
        self.assertIsNone(d.free_bytes)

    def test_bad_payload_raises_transport_error(self):
        with self.assertRaises(ms.BadResponse):
            self.make(tags=["not", "a", "dict"]).preflight()


class TestEnsureModel(Base):
    def test_unreachable(self):
        s = self.make(tags=ms.ConnectionFailed("refused"))
        r = s.ensure_model()
        self.assertEqual(r.code, C.OLLAMA_UNREACHABLE)
        self.assertFalse(r.ok)
        self.assertEqual(self.t.posts, [])

    def test_already_installed_skips_pull(self):
        r = self.make(tags=INSTALLED_TAGS).ensure_model()
        self.assertEqual(r.code, C.ALREADY_INSTALLED)
        self.assertTrue(r.ok)
        self.assertEqual(self.t.posts, [])

    def test_insufficient_disk_blocks_before_pull(self):
        r = self.make(free=1 * GB).ensure_model()
        self.assertEqual(r.code, C.INSUFFICIENT_DISK)
        self.assertIn("3.7 GB", r.message)
        self.assertIn("1.0 GB", r.message)
        self.assertEqual(self.t.posts, [])

    def test_http_and_bad_json_on_tags(self):
        self.assertEqual(self.make(tags=ms.HttpStatus(500, "boom")).ensure_model().code, C.HTTP_ERROR)
        self.assertEqual(self.make(tags=ms.BadResponse("x")).ensure_model().code, C.BAD_RESPONSE)

    def test_successful_pull_reports_structured_progress(self):
        events = []
        s = self.make(pulls=[HAPPY])
        r = s.ensure_model(progress_cb=events.append)
        self.assertEqual(r.code, C.INSTALLED)
        url, payload = self.t.posts[0]
        self.assertEqual(url, "http://127.0.0.1:11434/api/pull")
        self.assertIs(payload["stream"], True)
        self.assertEqual(payload["model"], "qwen3.5:2b-q4_K_M")
        self.assertEqual(events[0].status, "pulling manifest")
        self.assertIsNone(events[0].percent)
        pcts = [e.percent for e in events if e.percent is not None]
        self.assertEqual(pcts, sorted(pcts))                       # never goes backwards
        self.assertIn(50.0, pcts)
        last = events[-1]
        self.assertEqual((last.status, last.percent, last.completed, last.total), ("success", 100.0, 2000, 2000))
        self.assertTrue(all(isinstance(e, ms.PullProgress) for e in events))

    def test_progress_is_deduplicated(self):
        events = []
        script = [layer(A, 10, 1000)] * 5 + [{"status": "success"}]
        self.make(pulls=[script]).ensure_model(progress_cb=events.append)
        self.assertEqual(len(events), 2)  # one layer update + success

    def test_error_line_is_reported(self):
        r = self.make(pulls=[[{"status": "pulling manifest"}, {"error": "file does not exist"}]]).ensure_model()
        self.assertEqual(r.code, C.PULL_FAILED)
        self.assertIn("file does not exist", r.message)
        self.assertEqual(len(self.t.posts), 1)  # not retried

    def test_disk_full_error_maps_to_insufficient_disk(self):
        r = self.make(pulls=[[{"error": "write blob: no space left on device"}]]).ensure_model()
        self.assertEqual(r.code, C.INSUFFICIENT_DISK)

    def test_http_status_on_pull(self):
        r = self.make(pulls=[[ms.HttpStatus(404, "model not found")]]).ensure_model()
        self.assertEqual(r.code, C.HTTP_ERROR)
        self.assertIn("404", r.message)

    def test_malformed_line(self):
        r = self.make(pulls=[[b"this is not json\n"]]).ensure_model()
        self.assertEqual(r.code, C.BAD_RESPONSE)

    def test_interrupted_stream_retries_and_resumes(self):
        events = []
        first = [{"status": "pulling manifest"}, layer(A, 400, 1000)]          # ends without success
        second = [layer(A, 400, 1000), layer(A, 1000, 1000), {"status": "success"}]
        s = self.make(pulls=[first, second])
        r = s.ensure_model(progress_cb=events.append)
        self.assertEqual(r.code, C.INSTALLED)
        self.assertEqual(len(self.t.posts), 2)
        self.assertEqual(self.sleeps, [2.0])
        pcts = [e.percent for e in events if e.percent is not None]
        self.assertEqual(pcts, sorted(pcts))

    def test_mid_stream_connection_drop_is_retried(self):
        s = self.make(pulls=[[layer(A, 1, 1000), ms.ConnectionFailed("reset")],
                             [{"status": "success"}]])
        self.assertEqual(s.ensure_model().code, C.INSTALLED)
        self.assertEqual(len(self.t.posts), 2)

    def test_retries_exhausted(self):
        s = self.make(pulls=[[layer(A, 1, 1000)]] * 3)
        r = s.ensure_model(max_retries=2)
        self.assertEqual(r.code, C.STREAM_INTERRUPTED)
        self.assertEqual(len(self.t.posts), 3)
        self.assertEqual(self.sleeps, [2.0, 4.0])
        s = self.make(pulls=[[layer(A, 1, 1000)]])
        self.assertEqual(s.ensure_model(max_retries=0).code, C.STREAM_INTERRUPTED)
        self.assertEqual(len(self.t.posts), 1)

    def test_ollama_dies_before_pull_starts(self):
        s = self.make(pulls=[[ms.ConnectionFailed("refused")]] * 3)
        self.assertEqual(s.ensure_model().code, C.OLLAMA_UNREACHABLE)
        self.assertEqual(len(self.t.posts), 3)

    def test_cancel_stops_without_retry(self):
        calls = []

        def cancel():
            calls.append(1)
            return len(calls) >= 2

        r = self.make(pulls=[HAPPY, HAPPY]).ensure_model(cancel_fn=cancel)
        self.assertEqual(r.code, C.CANCELLED)
        self.assertEqual(len(self.t.posts), 1)
        self.assertEqual(self.sleeps, [])

    def test_progress_callback_exception_is_contained(self):
        def bad_cb(p):
            raise RuntimeError("ui bug")
        with self.assertLogs("focus.model_setup", level="ERROR"):
            r = self.make(pulls=[HAPPY]).ensure_model(progress_cb=bad_cb)
        self.assertEqual(r.code, C.INSTALLED)

    def test_unexpected_exception_never_escapes(self):
        s = self.make(tags=None)
        s._transport.get_json = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("kaboom"))
        with self.assertLogs("focus.model_setup", level="ERROR"):
            r = s.ensure_model()
        self.assertEqual(r.code, C.UNEXPECTED_ERROR)
        self.assertIn("kaboom", r.message)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, body, ctype="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send(200, json.dumps({"models": [{"name": "other:1"}]}).encode())
        elif self.path == "/garbage":
            self._send(200, b"<html>")
        else:
            self._send(404, b'{"error":"nope"}')

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.server.last_payload = json.loads(body)
        if self.path == "/api/pull":
            lines = [{"status": "pulling manifest"}, layer(A, 0, 100), layer(A, 100, 100), {"status": "success"}]
            self._send(200, b"".join(json.dumps(x).encode() + b"\n" for x in lines), "application/x-ndjson")
        else:
            self._send(404, b'{"error":"nope"}')


class TestUrllibTransport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), _Handler)
        cls.url = "http://127.0.0.1:%d" % cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.tr = ms.UrllibTransport()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_get_json_ok_404_and_garbage(self):
        self.assertEqual(self.tr.get_json(self.url + "/api/tags")["models"][0]["name"], "other:1")
        with self.assertRaises(ms.HttpStatus) as cm:
            self.tr.get_json(self.url + "/missing")
        self.assertEqual(cm.exception.status, 404)
        with self.assertRaises(ms.BadResponse):
            self.tr.get_json(self.url + "/garbage")

    def test_connection_refused(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        with self.assertRaises(ms.ConnectionFailed):
            self.tr.get_json("http://127.0.0.1:%d/api/tags" % port, timeout=1)
        with self.assertRaises(ms.ConnectionFailed):
            list(self.tr.post_stream("http://127.0.0.1:%d/api/pull" % port, {}, timeout=1))

    def test_post_stream_yields_lines(self):
        lines = list(self.tr.post_stream(self.url + "/api/pull", {"model": "x"}))
        self.assertEqual(len(lines), 4)
        self.assertEqual(json.loads(lines[-1])["status"], "success")
        self.assertEqual(self.server.last_payload["model"], "x")
        with self.assertRaises(ms.HttpStatus):
            list(self.tr.post_stream(self.url + "/nope", {}))

    def test_end_to_end_with_real_transport(self):
        events = []
        s = ms.ModelSetup(model="qwen3.5:2b-q4_K_M", base_url=self.url, disk_free_fn=lambda p: 50 * GB,
                          store_dir="/nonexistent")
        r = s.ensure_model(progress_cb=events.append)
        self.assertEqual(r.code, C.INSTALLED)
        self.assertEqual(events[-1].percent, 100.0)
        self.assertEqual(self.server.last_payload["model"], "qwen3.5:2b-q4_K_M")


if __name__ == "__main__":
    unittest.main()
