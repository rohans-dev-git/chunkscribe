import tempfile
import unittest
from pathlib import Path
from unittest import mock

from chunkscribe.assembler import is_corrupted_segment, iter_clean_segments
from chunkscribe.checkpoint import CheckpointStore
from chunkscribe.cli import _config_from_args, build_parser
from chunkscribe.media import ChunkSpec, extract_chunk_wav
from chunkscribe.stt import run_whisper_chunk
from ui.server import build_command


class FakeStore:
    segments_from_record = staticmethod(CheckpointStore.segments_from_record)

    def __init__(self, records):
        self._records = records

    def iter_chunk_records(self):
        return iter(self._records)


class HindiPipelineTests(unittest.TestCase):
    def test_whisper_flags_defaults_and_vad_and_carry_prompt(self):
        seen = {}

        def fake_popen(cmd, **kw):
            seen["cmd"] = cmd
            raise RuntimeError("stop")

        with tempfile.TemporaryDirectory() as tmp:
            vad = Path(tmp) / "vad.bin"
            vad.write_bytes(b"123")
            with mock.patch("chunkscribe.stt.subprocess.Popen", fake_popen):
                with self.assertRaises(RuntimeError):
                    run_whisper_chunk(
                        Path("w.exe"),
                        Path("m.bin"),
                        Path("a.wav"),
                        ChunkSpec(0, 0, 10, 0),
                        Path(tmp) / "out",
                        vad_model_path=vad,
                        prompt="नमस्ते",
                    )

        cmd = seen["cmd"]
        self.assertEqual(cmd[cmd.index("-bs") + 1], "3")
        self.assertEqual(cmd[cmd.index("-mc") + 1], "0")
        self.assertIn("-sns", cmd)
        self.assertIn("--carry-initial-prompt", cmd)
        self.assertEqual(cmd[cmd.index("--vad-speech-pad-ms") + 1], "200")
        self.assertEqual(cmd[cmd.index("--vad-min-silence-duration-ms") + 1], "300")

    def test_cli_script_style_and_enhance_audio(self):
        args = build_parser().parse_args([
            "talk.mkv",
            "--script-style",
            "hinglish",
            "--enhance-audio",
        ])
        cfg = _config_from_args(args)
        self.assertEqual(cfg.beam_size, 3)
        self.assertEqual(cfg.max_context, 0)
        self.assertTrue(cfg.enhance_audio)
        self.assertTrue(cfg.carry_initial_prompt)
        self.assertIn("नमस्ते", cfg.prompt or "")
        self.assertIn("session", cfg.prompt or "")

    def test_extract_chunk_wav_enhance_audio_filter(self):
        seen = {}

        def fake_popen(cmd, **kw):
            seen["cmd"] = cmd
            raise RuntimeError("stop")

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("chunkscribe.media.subprocess.Popen", fake_popen):
                with self.assertRaises(RuntimeError):
                    extract_chunk_wav(
                        Path("a.mp4"),
                        ChunkSpec(0, 0, 10, 0),
                        Path(tmp) / "out.wav",
                        enhance_audio=True,
                    )
        cmd = seen["cmd"]
        self.assertEqual(cmd[cmd.index("-af") + 1], "highpass=f=80,dynaudnorm")

    def test_corrupted_segment_guard(self):
        # Corrupted samples from real runs
        self.assertTrue(is_corrupted_segment("आईिज\ufffdतानुर छवाआidity"))
        self.assertTrue(is_corrupted_segment("छवाआidity और मुझונים कुठा हैं"))
        self.assertTrue(is_corrupted_segment("वनट्यास implemented ke sooja시는"))
        # Legitimate Hindi, English, and Hinglish must survive
        self.assertFalse(is_corrupted_segment("नमस्ते, आज हम इस विषय पर बात करेंगे।"))
        self.assertFalse(is_corrupted_segment("Hello everyone, welcome to the session."))
        self.assertFalse(is_corrupted_segment("आज के session में हम breathing practice करेंगे।"))

        store = FakeStore([
            {
                "start_sec": 0,
                "overlap_leading_sec": 0,
                "segments": [
                    {"start_sec": 0.0, "end_sec": 2.0, "text": "नमस्ते"},
                    {"start_sec": 2.0, "end_sec": 4.0, "text": "खुलहए \ufffd sentido"},
                    {"start_sec": 4.0, "end_sec": 6.0, "text": "शेकुच बंयोर implemented ke sooja시는"},
                    {"start_sec": 6.0, "end_sec": 8.0, "text": "Now breathe in slowly."},
                ],
            }
        ])
        texts = [s.text for s in iter_clean_segments(store)]
        self.assertEqual(texts, ["नमस्ते", "Now breathe in slowly."])

    def test_ui_build_command_script_style_and_enhance(self):
        all_ok = {k: {"file": k, "installed": True} for k in ("fast", "balanced", "accurate")}
        with mock.patch("ui.server.available_profiles", lambda: all_ok):
            cmd = build_command(
                {"profile": "fast", "scriptStyle": "devanagari", "enhanceAudio": True},
                Path("a.webm"),
            )
        self.assertIn("--enhance-audio", cmd)
        self.assertEqual(cmd[cmd.index("--script-style") + 1], "devanagari")


if __name__ == "__main__":
    unittest.main()
