import tempfile
import unittest
from pathlib import Path
from unittest import mock

from chunkscribe.checkpoint import CheckpointStore
from chunkscribe.cli import build_parser
from chunkscribe.media import ChunkSpec
from chunkscribe.stt import Segment, TranscriptionResult, run_whisper_chunk


class LanguageLockTests(unittest.TestCase):
    def _store(self, tmp):
        store = CheckpointStore(Path(tmp), "job")
        store.prepare_dirs()
        state, _ = store.load_or_create(
            input_path=Path("x.mp4"), duration_sec=1200, chunk_duration_sec=600,
            overlap_sec=2.5, total_chunks=2, model_name="m", language_mode="auto-lock",
        )
        return store, state

    def test_silent_chunk_does_not_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, state = self._store(tmp)
            c0 = ChunkSpec(0, 0.0, 600.0, 0.0)
            c1 = ChunkSpec(1, 600.0, 600.0, 2.5)
            store.append_chunk(state, c0, TranscriptionResult([], "en", 1.0))
            self.assertIsNone(state.locked_language)
            seg = Segment(601.0, 603.0, "Namaste")
            store.append_chunk(state, c1, TranscriptionResult([seg], "hi", 1.0))
            self.assertEqual(state.locked_language, "hi")


class FlagTests(unittest.TestCase):
    def test_cli_flags(self):
        a = build_parser().parse_args(["v.mp4", "--prompt", "Kubernetes, Zoe", "--translate"])
        self.assertEqual(a.prompt, "Kubernetes, Zoe")
        self.assertTrue(a.translate)

    def test_whisper_cmd_has_flags(self):
        seen = {}

        def fake_popen(cmd, **kw):
            seen["cmd"] = cmd
            raise RuntimeError("stop")

        with mock.patch("chunkscribe.stt.subprocess.Popen", fake_popen):
            with self.assertRaises(RuntimeError):
                run_whisper_chunk(
                    Path("w.exe"), Path("m.bin"), Path("a.wav"), ChunkSpec(0, 0, 10, 0),
                    Path("out"), prompt="Zoe", translate=True,
                )
        cmd = seen["cmd"]
        self.assertEqual(cmd[cmd.index("--prompt") + 1], "Zoe")
        self.assertIn("--translate", cmd)


if __name__ == "__main__":
    unittest.main()
