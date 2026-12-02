"""Unit tests for the zero-setup Ollama runtime in model_setup.py. Offline: fake probes, fake/real tiny
subprocesses, in-memory tarballs. Never touches the real 11434/11435 servers or the real home folder."""
import io
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
import unittest
from unittest import mock

import model_setup as ms
import vision_engine
from model_setup import RuntimeCode as RC

EXTERNAL, MANAGED = "http://127.0.0.1:11434", "http://127.0.0.1:11435"


class FakeProc:
    pid = 4242

    def __init__(self, exit_code=None, hang=False):
        self.returncode, self.hang = exit_code, hang
        self.terminated = self.killed = 0

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated += 1
        if not self.hang:
            self.returncode = -15

    def kill(self):
        self.killed += 1
        self.returncode = -9

    def wait(self, timeout=None):
        if self.hang and self.returncode is None:
            raise subprocess.TimeoutExpired("ollama", timeout)
        return self.returncode


def make_tgz(path, members):
    """members: (name, bytes) files, (name, None) dirs, (name, ('sym', target)) symlinks."""
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            if data is None:
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                tar.addfile(info)
            elif isinstance(data, tuple):
                info.type, info.linkname = tarfile.SYMTYPE, data[1]
                tar.addfile(info)
            else:
                info.size, info.mode = len(data), 0o755
                tar.addfile(info, io.BytesIO(data))


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.addCleanup(ms.set_active_runtime, ms.OLLAMA_URL)
        patch = mock.patch.object(ms.atexit, "register")
        self.atexit = patch.start()
        self.addCleanup(patch.stop)
        self.popens, self.t = [], 0.0

    def popen(self, cmd, **kw):
        proc = FakeProc()
        self.popens.append((cmd, kw, proc))
        return proc

    def sleep(self, s):
        self.t += s

    def started(self, url):            # a probe that answers on the managed port only once we've spawned a server
        return bool(self.popens) and url == MANAGED

    def runtime(self, up, find=None, **kw):
        kw.setdefault("popen", self.popen)
        return ms.OllamaRuntime(home=self.tmp, up_fn=up, find_fn=find or (lambda: None),
                                sleep_fn=self.sleep, clock=lambda: self.t, **kw)

    def models(self):
        return ms.models_dir(self.tmp)


class TestResolve(Base):
    def test_existing_11434_is_reused_without_spawning(self):
        rt = self.runtime(lambda url: url == EXTERNAL, find=lambda: self.fail("must not search for a binary"))
        res = rt.resolve()
        self.assertEqual((res.code, res.base_url, res.ok), (RC.READY_EXTERNAL, EXTERNAL, True))
        self.assertEqual(ms.get_base_url(), EXTERNAL)
        self.assertEqual(self.popens, [])
        self.atexit.assert_not_called()
        rt.stop()                                     # nothing owned -> no-op

    def test_local_binary_is_launched_on_isolated_port_with_own_model_dir(self):
        rt = self.runtime(self.started, find=lambda: ("/opt/x/ollama", False))
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": "0.0.0.0:9", "OLLAMA_MODELS": "/elsewhere"}):
            res = rt.resolve()
        (cmd, kw, proc), = self.popens
        self.assertEqual(cmd, ["/opt/x/ollama", "serve"])
        self.assertEqual(kw["env"]["OLLAMA_HOST"], "127.0.0.1:11435")       # never the user's port
        self.assertEqual(kw["env"]["OLLAMA_MODELS"], self.models())
        self.assertTrue(os.path.isdir(self.models()))
        self.assertEqual((res.code, res.base_url), (RC.READY_MANAGED, MANAGED))
        self.assertEqual((ms.get_base_url(), ms._active["store"]), (MANAGED, self.models()))
        self.atexit.assert_called_once_with(rt.stop)

    def test_system_ollama_keeps_the_users_model_folder(self):
        rt = self.runtime(self.started, find=lambda: (ms.SYSTEM_APP_BINARY, True))
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("OLLAMA_MODELS", None)
            rt.resolve()
        env = self.popens[0][1]["env"]
        self.assertNotIn("OLLAMA_MODELS", env)
        self.assertEqual(env["OLLAMA_HOST"], "127.0.0.1:11435")
        self.assertIsNone(ms._active["store"])

    def test_managed_server_is_not_started_twice(self):
        rt = self.runtime(self.started, find=lambda: ("/opt/x/ollama", False))
        rt.resolve()
        res = rt.resolve()
        self.assertEqual((len(self.popens), res.code), (1, RC.READY_MANAGED))
        self.assertEqual(ms._active["store"], self.models())

    def test_leftover_managed_server_is_adopted(self):
        rt = self.runtime(lambda url: url == MANAGED, find=lambda: self.fail("no search needed"))
        self.assertEqual(rt.resolve().code, RC.READY_MANAGED)
        self.assertEqual((self.popens, ms.get_base_url()), ([], MANAGED))

    def test_nothing_found_reports_missing(self):
        res = self.runtime(lambda url: False).resolve()
        self.assertEqual((res.code, res.ok), (RC.MISSING, False))
        self.assertEqual(self.popens, [])

    def test_server_that_never_answers_is_stopped_and_reported(self):
        rt = self.runtime(lambda url: False, find=lambda: ("/opt/x/ollama", False), start_timeout=2.0)
        res = rt.resolve()
        self.assertEqual(res.code, RC.START_FAILED)
        self.assertEqual(self.popens[0][2].terminated, 1)
        self.assertIsNone(rt._proc)

    def test_server_that_exits_immediately_is_reported(self):
        rt = self.runtime(lambda url: False, find=lambda: ("/opt/x/ollama", False),
                          popen=lambda cmd, **kw: FakeProc(exit_code=1))
        self.assertEqual(rt.resolve().code, RC.START_FAILED)

    def test_spawn_error_never_raises(self):
        def boom(cmd, **kw):
            raise OSError("exec format error")
        res = self.runtime(lambda url: False, find=lambda: ("/opt/x/ollama", False), popen=boom).resolve()
        self.assertEqual(res.code, RC.START_FAILED)
        self.assertIn("exec format error", res.message)


class TestFindBinary(unittest.TestCase):
    def test_search_order_app_then_path_then_managed(self):
        managed = ms.managed_binary("/h")
        everything = {ms.SYSTEM_APP_BINARY, "/usr/local/bin/ollama", managed}
        find = lambda present: ms.find_ollama_binary("/h", which_fn=lambda: "/usr/local/bin/ollama",
                                                     is_exec=lambda p: p in present)
        self.assertEqual(find(everything), (ms.SYSTEM_APP_BINARY, True))
        self.assertEqual(find(everything - {ms.SYSTEM_APP_BINARY}), ("/usr/local/bin/ollama", True))
        self.assertEqual(find({managed}), (managed, False))
        self.assertIsNone(find(set()))

    def test_managed_binary_lives_under_application_support_not_the_bundle(self):
        path = ms.managed_binary("/h")
        self.assertEqual(path, "/h/Library/Application Support/FocusGuard/bin/ollama")


class TestShutdown(Base):
    def test_stop_terminates_once_and_is_idempotent(self):
        rt = self.runtime(self.started, find=lambda: ("/opt/x/ollama", False))
        rt.resolve()
        proc = self.popens[0][2]
        rt.stop()
        rt.stop()
        self.assertEqual((proc.terminated, proc.killed, rt._proc), (1, 0, None))

    def test_stop_kills_a_server_that_ignores_sigterm(self):
        rt = self.runtime(self.started, find=lambda: ("/opt/x/ollama", False),
                          popen=lambda cmd, **kw: self.popens.append(1) or FakeProc(hang=True))
        rt.resolve()
        proc = rt._proc
        rt.stop(timeout=0.01)
        self.assertEqual((proc.terminated, proc.killed), (1, 1))

    def test_real_subprocess_gets_isolated_env_and_dies_on_stop(self):
        out, script = os.path.join(self.tmp, "env.txt"), os.path.join(self.tmp, "ollama")
        with open(script, "w") as f:
            f.write('#!/bin/sh\necho "$OLLAMA_HOST|$OLLAMA_MODELS|$1" > "$FOCUS_TEST_OUT"\nexec sleep 30\n')
        os.chmod(script, 0o755)
        rt = ms.OllamaRuntime(home=self.tmp, find_fn=lambda: (script, False),
                              up_fn=lambda url: url == MANAGED and rt._proc is not None)
        with mock.patch.dict(os.environ, {"FOCUS_TEST_OUT": out}):
            self.assertEqual(rt.resolve().code, RC.READY_MANAGED)
        proc = rt._proc
        for _ in range(100):
            if os.path.exists(out) and os.path.getsize(out):
                break
            time.sleep(0.02)
        with open(out) as f:
            self.assertEqual(f.read().strip(), "127.0.0.1:11435|%s|serve" % self.models())
        rt.stop()
        self.assertIsNotNone(proc.poll())                 # reaped: no orphan left behind
        with self.assertRaises(ProcessLookupError):
            os.kill(proc.pid, 0)


class TestInstall(Base):
    GOOD = [("ollama", b"#!/bin/sh\n"), ("lib", None), ("lib/libx.dylib", b"x"), ("lib/liby.dylib", ("sym", "libx.dylib"))]

    def fetcher(self, members=None, error=None, calls=None):
        def fetch(url, dest, progress_cb=None, cancel_fn=None):
            if calls is not None:
                calls.append(url)
            if error:
                raise error
            make_tgz(dest, self.GOOD if members is None else members)
            if progress_cb:
                progress_cb(ms.PullProgress(ms.RUNTIME_STATUS, 5, 10, 50.0))
        return fetch

    def leftovers(self):
        return [n for n in os.listdir(ms.app_support_dir(self.tmp)) if n.startswith("runtime-")]

    def test_download_extract_then_start_managed_server(self):
        calls, seen = [], []
        rt = self.runtime(self.started, find=lambda: (ms.managed_binary(self.tmp), False) if os.path.isfile(
            ms.managed_binary(self.tmp)) else None, fetch_fn=self.fetcher(calls=calls))
        self.assertEqual(rt.resolve().code, RC.MISSING)
        res = rt.install(progress_cb=seen.append)
        exe = ms.managed_binary(self.tmp)
        self.assertEqual(calls, ["https://ollama.com/download/ollama-darwin.tgz"])
        self.assertTrue(os.access(exe, os.X_OK))
        self.assertTrue(os.path.islink(os.path.join(ms.bin_dir(self.tmp), "lib", "liby.dylib")))
        self.assertEqual((res.code, res.base_url), (RC.READY_MANAGED, MANAGED))
        self.assertEqual(self.popens[0][0], [exe, "serve"])
        self.assertEqual(self.popens[0][1]["env"]["OLLAMA_MODELS"], self.models())
        self.assertEqual([p.percent for p in seen], [50.0])
        self.assertEqual(self.leftovers(), [])

    def test_cancel_and_download_errors_leave_nothing_behind(self):
        for error, code in ((ms._Cancelled(), RC.CANCELLED), (OSError("offline"), RC.DOWNLOAD_FAILED)):
            res = self.runtime(lambda url: False, fetch_fn=self.fetcher(error=error)).install()
            self.assertEqual(res.code, code)
            self.assertFalse(os.path.exists(ms.bin_dir(self.tmp)))
            self.assertEqual(self.leftovers(), [])
        self.assertEqual(self.popens, [])

    def test_archive_without_ollama_is_rejected(self):
        res = self.runtime(lambda url: False, fetch_fn=self.fetcher(members=[("README", b"hi")])).install()
        self.assertEqual(res.code, RC.DOWNLOAD_FAILED)
        self.assertFalse(os.path.exists(ms.bin_dir(self.tmp)))

    def test_corrupt_archive_is_a_clean_failure(self):
        def fetch(url, dest, progress_cb=None, cancel_fn=None):
            with open(dest, "wb") as f:
                f.write(b"<html>not a tarball</html>")
        res = self.runtime(lambda url: False, fetch_fn=fetch).install()
        self.assertEqual(res.code, RC.DOWNLOAD_FAILED)
        self.assertEqual(self.leftovers(), [])


class TestSafeExtract(Base):
    def extract(self, members):
        archive, dest = os.path.join(self.tmp, "a.tgz"), os.path.join(self.tmp, "dest")
        os.makedirs(dest)
        make_tgz(archive, members)
        ms.safe_extract(archive, dest)
        return dest

    def test_rejects_path_traversal_absolute_paths_and_escaping_links(self):
        outside = os.path.join(self.tmp, "evil")
        for members in ([("../evil", b"x")], [("a/../../evil", b"x")], [(outside, b"x")],
                         [("ln", ("sym", "../evil"))], [("ln", ("sym", outside))],
                         [("d", ("sym", "..")), ("d/evil", b"x")]):
            with self.assertRaises(ValueError, msg=str(members)):
                self.extract(members)
            self.assertFalse(os.path.exists(outside))
            shutil.rmtree(os.path.join(self.tmp, "dest"), ignore_errors=True)

    def test_extracts_files_dirs_and_safe_links_with_modes(self):
        dest = self.extract([("./ollama", b"bin"), ("lib", None), ("lib/a.dylib", b"a"), ("lib/b", ("sym", "a.dylib"))])
        self.assertTrue(os.access(os.path.join(dest, "ollama"), os.X_OK))
        self.assertEqual(os.readlink(os.path.join(dest, "lib", "b")), "a.dylib")


class TestDownloadFile(Base):
    class Resp:
        def __init__(self, data, length=True):
            self.data, self.headers = io.BytesIO(data), ({"Content-Length": str(len(data))} if length else {})

        def read(self, n):
            return self.data.read(min(n, 4))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def test_streams_with_progress(self):
        dest, seen = os.path.join(self.tmp, "f"), []
        ms.download_file("https://x/y", dest, seen.append, opener=lambda req, timeout: self.Resp(b"0123456789"))
        with open(dest, "rb") as f:
            self.assertEqual(f.read(), b"0123456789")
        self.assertEqual([p.percent for p in seen], [40.0, 80.0, 100.0])
        self.assertEqual(seen[0].status, ms.RUNTIME_STATUS)

    def test_cancel_and_truncation(self):
        dest = os.path.join(self.tmp, "f")
        with self.assertRaises(ms._Cancelled):
            ms.download_file("https://x/y", dest, cancel_fn=lambda: True, opener=lambda r, timeout: self.Resp(b"abc"))
        short = self.Resp(b"abcdef")
        short.headers["Content-Length"] = "99"
        with self.assertRaises(OSError):
            ms.download_file("https://x/y", dest, opener=lambda r, timeout: short)


class TestActiveUrlWiring(Base):
    def test_model_setup_follows_the_active_runtime_unless_overridden(self):
        self.assertEqual(ms.ModelSetup().base_url, EXTERNAL)
        ms.set_active_runtime(MANAGED + "/", "/store")
        setup = ms.ModelSetup()
        self.assertEqual((setup.base_url, setup._store_dir), (MANAGED, "/store"))
        self.assertEqual(ms.ModelSetup(base_url="http://h:1", store_dir="/s").base_url, "http://h:1")

    def test_vision_engine_follows_set_base_url(self):
        self.addCleanup(vision_engine.set_base_url, vision_engine.OLLAMA_URL)
        vision_engine.set_base_url(MANAGED + "/")
        with mock.patch.object(vision_engine.urllib.request, "urlopen") as op:
            self.assertTrue(vision_engine.ollama_alive())
        self.assertEqual(op.call_args[0][0], MANAGED + "/api/version")

    def test_ollama_up_probe(self):
        resp = mock.MagicMock()
        resp.__enter__.return_value.status = 200
        with mock.patch.object(ms.urllib.request, "urlopen", return_value=resp) as op:
            self.assertTrue(ms.ollama_up(EXTERNAL + "/"))
        self.assertEqual(op.call_args[0][0], EXTERNAL + "/api/version")
        with mock.patch.object(ms.urllib.request, "urlopen", side_effect=OSError("refused")):
            self.assertFalse(ms.ollama_up(EXTERNAL))


if __name__ == "__main__":
    unittest.main()
