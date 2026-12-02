"""Tests for vision_engine Ollama payloads (no network, no screen capture)."""
import unittest
from unittest import mock

from PIL import Image

import vision_engine as ve

OK = {"message": {"content": '{"s": 1, "r": "coding"}'}}


class TestClassifyPayload(unittest.TestCase):
    def call(self, **kw):
        with mock.patch.object(ve, "_post", return_value=OK) as post:
            verdict = ve.classify("write code", "b64", **kw)
        path, payload = post.call_args[0]
        return verdict, path, payload

    def test_defaults_small_ctx_and_keep_alive(self):
        verdict, path, p = self.call()
        self.assertEqual(p["model"], "qwen3.5:2b-q4_K_M")
        self.assertIs(p["think"], False)
        self.assertEqual(path, "/api/chat")
        self.assertTrue(verdict.on_task)
        self.assertEqual(p["options"]["num_ctx"], 2048)
        self.assertEqual(p["options"]["num_predict"], ve.MAX_TOKENS)
        self.assertEqual(p["keep_alive"], ve.DEFAULT_KEEP_ALIVE)
        self.assertNotEqual(p["keep_alive"], "10m")

    def test_configurable_num_ctx_and_keep_alive(self):
        _, _, p = self.call(num_ctx=4096, keep_alive="45s")
        self.assertEqual(p["options"]["num_ctx"], 4096)
        self.assertEqual(p["keep_alive"], "45s")

    def test_keep_alive_zero_and_int_pass_through(self):
        self.assertEqual(self.call(keep_alive=0)[2]["keep_alive"], 0)
        self.assertEqual(self.call(keep_alive=120)[2]["keep_alive"], 120)

    def test_num_ctx_clamped_to_minimum(self):
        self.assertEqual(self.call(num_ctx=16)[2]["options"]["num_ctx"], ve.MIN_NUM_CTX)

    def test_image_still_sent_in_memory_b64(self):
        self.assertEqual(self.call()[2]["messages"][1]["images"], ["b64"])

    def test_system_prompt_rejects_games_and_entertainment_strictly(self):
        sys_msg = self.call()[2]["messages"][0]
        self.assertEqual(sys_msg["role"], "system")
        text = sys_msg["content"].lower()
        for word in ("strict", "chess", "games", "entertainment", "when unsure, s=0"):
            self.assertIn(word, text)
        self.assertIn('{"s": 1, "r": "reason"}', sys_msg["content"])   # JSON contract unchanged


class TestEngine(unittest.TestCase):
    def setUp(self):
        self.img = Image.new("RGB", (800, 500), "white")
        patcher = mock.patch.object(ve, "capture_screen", return_value=self.img)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_engine_forwards_settings_to_classify(self):
        eng = ve.VisionEngine(model="m", keep_alive="30s", num_ctx=1024)
        with mock.patch.object(ve, "classify", return_value=ve.Verdict(True, "ok")) as cl:
            eng.check("goal")
        args = cl.call_args[0]
        self.assertEqual((args[2], args[3], args[4]), ("m", "30s", 1024))

    def test_engine_defaults(self):
        eng = ve.VisionEngine()
        self.assertEqual((eng.num_ctx, eng.keep_alive), (ve.DEFAULT_NUM_CTX, ve.DEFAULT_KEEP_ALIVE))

    def test_unchanged_frame_skips_model(self):
        eng = ve.VisionEngine()
        with mock.patch.object(ve, "classify", return_value=ve.Verdict(True, "ok")) as cl:
            eng.check("goal")
            second = eng.check("goal")
        self.assertEqual(cl.call_count, 1)
        self.assertTrue(second.skipped)

    def test_suspend_unloads_with_keep_alive_zero_and_resets(self):
        eng = ve.VisionEngine(model="m")
        with mock.patch.object(ve, "classify", return_value=ve.Verdict(True, "ok")):
            eng.check("goal")
        with mock.patch.object(ve, "_post", return_value={}) as post:
            eng.suspend()
        path, payload = post.call_args[0]
        self.assertEqual((path, payload["model"], payload["keep_alive"]), ("/api/generate", "m", 0))
        self.assertIsNone(eng.last)
        with mock.patch.object(ve, "classify", return_value=ve.Verdict(True, "ok")) as cl:
            eng.check("goal")
        self.assertEqual(cl.call_count, 1)        # differ was reset -> model called again

    def test_unload_swallows_ollama_down(self):
        with mock.patch.object(ve, "_post", side_effect=ve.OllamaError("down")):
            ve.unload_model("m")


if __name__ == "__main__":
    unittest.main()
