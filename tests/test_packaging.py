"""Packaging checks: Focus.spec Info.plist keys, and bundle-safe path helpers."""
import os
import sys
import tempfile
import unittest
from unittest import mock

import vision_engine

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class SpecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, "Focus.spec"), encoding="utf-8") as f:
            cls.spec = f.read()

    def test_bundle_keys(self):
        for needle in ('"com.focusguard.focus"', '"LSUIElement": True', '"NSScreenCaptureUsageDescription"', '"NSAppleEventsUsageDescription"',
                       'console=False', 'COLLECT(', 'exclude_binaries=True', 'name="Focus.app"'):
            self.assertIn(needle, self.spec)

    def test_spec_compiles(self):
        compile(self.spec, "Focus.spec", "exec")


class PathTests(unittest.TestCase):
    def test_resource_path_uses_meipass_when_frozen(self):
        with mock.patch.object(sys, "_MEIPASS", "/tmp/_MEI123", create=True):
            self.assertEqual(vision_engine.resource_path("a", "b"), "/tmp/_MEI123/a/b")

    def test_app_support_dir_outside_bundle(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"HOME": home}):
            p = vision_engine.app_support_dir()
            self.assertEqual(p, os.path.join(home, "Library", "Application Support", "FocusGuard"))
            self.assertTrue(os.path.isdir(p))


if __name__ == "__main__":
    unittest.main()
