import unittest

from ui.parser import JobState
from ui.server import _safe_name, build_command
from pathlib import Path


from unittest import mock

ALL = {k: {"file": k, "installed": True} for k in ("fast", "balanced", "accurate")}


@mock.patch("ui.server.available_profiles", lambda: ALL)
class ParserTests(unittest.TestCase):
    def test_direct_flow(self):
        j = JobState(status="running")
        for l in [
            "Input      : a.mp4 (1h 0m)",
            "Audio      : #0 aac | Source: direct",
            "Chunks     : 6 total (0 done, 6 remaining)",
            "[1/6] Extracting 0s -> 10m ...",
            "[1/6] Done in 2m (10 segments) | ETA: 10m 0s",
            "Assembling final transcript(s)...",
            "  [srt] C:\\x\\output\\a.srt",
        ]:
            j.feed(l)
        self.assertFalse(j.uses_mka)
        self.assertEqual(j.done, 1)
        self.assertEqual(j.eta, "")  # cleared on assemble
        self.assertEqual(j.outputs[0]["fmt"], "srt")
        j.finish(0)
        self.assertEqual(j.percent, 100.0)

    def test_mka_flow_and_eta(self):
        j = JobState(status="running")
        j.feed("Prep       : Duration missing in container — extracting audio to audio.mka ...")
        self.assertTrue(j.uses_mka)
        self.assertEqual(j.stage, "mka")
        j.feed("Chunks     : 4 total (1 done, 3 remaining)")
        self.assertEqual(j.percent, 25.0)
        j.feed("[2/4] Done in 1m (5 segments) | ETA: 2m 0s")
        self.assertEqual((j.percent, j.eta), (50.0, "2m 0s"))

    def test_cancel_and_error(self):
        j = JobState(status="running"); j.finish(130)
        self.assertEqual(j.status, "cancelled")
        j = JobState(status="running"); j.feed("Error: boom"); j.finish(1)
        self.assertEqual(j.status, "error")

    def test_helpers(self):
        self.assertEqual(_safe_name("..\\..\\evil:name.mp4"), "evil_name.mp4")
        cmd = build_command({"formats": ["srt", "bad"], "profile": "fast"}, Path("a.mp4"))
        self.assertIn("srt", cmd)
        self.assertIn("fast", cmd)
        cmd = build_command({"prompt": " Zoe ", "translate": True}, Path("a.mp4"))
        self.assertEqual(cmd[cmd.index("--prompt") + 1], "Zoe")
        self.assertIn("--translate", cmd)
        self.assertNotIn("--prompt", build_command({"prompt": " "}, Path("a.mp4")))


if __name__ == "__main__":
    unittest.main()

