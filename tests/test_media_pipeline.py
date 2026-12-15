"""Unit tests for file-type regex filtering, duration parsing, and .mka routing."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from chunkscribe import cli, config, media
from chunkscribe.stt import Segment, TranscriptionResult


class TestKnownMediaRegex(unittest.TestCase):
    def test_accepts_known_video_and_audio_extensions(self) -> None:
        for name in (
            "clip.mp4",
            "recording.WEBM",
            "movie.mkv",
            "audio.mka",
            "lecture.wav",
            "podcast.mp3",
            "voice.opus",
            "stream.ts",
        ):
            with self.subTest(name=name):
                self.assertTrue(config.is_known_media_file(Path(name)))

    def test_rejects_non_media_extensions(self) -> None:
        for name in ("notes.txt", "slides.pdf", "archive.zip", "app.exe", "README"):
            with self.subTest(name=name):
                self.assertFalse(config.is_known_media_file(Path(name)))


class TestDurationAndProbing(unittest.TestCase):
    def test_parse_duration_value(self) -> None:
        self.assertAlmostEqual(media.parse_duration_value("125.5") or 0.0, 125.5)
        self.assertAlmostEqual(
            media.parse_duration_value("01:02:03.500000000") or 0.0, 3723.5
        )
        self.assertIsNone(media.parse_duration_value("N/A"))
        self.assertIsNone(media.parse_duration_value(None))
        self.assertIsNone(media.parse_duration_value("0"))

    def test_probe_media_returns_none_duration_when_missing(self) -> None:
        fake_payload = {
            "format": {"format_name": "matroska,webm", "duration": "N/A"},
            "streams": [
                {
                    "index": 1,
                    "codec_type": "audio",
                    "codec_name": "opus",
                    "channels": 2,
                    "sample_rate": "48000",
                    "disposition": {"default": 1},
                    "tags": {},
                }
            ],
        }
        fake_proc = mock.Mock(returncode=0, stdout=json.dumps(fake_payload), stderr="")
        with mock.patch("chunkscribe.media.subprocess.run", return_value=fake_proc):
            info = media.probe_media(Path("recorded.webm"))

        self.assertTrue(info.has_audio)
        self.assertIsNone(info.duration_sec)
        self.assertEqual(info.container, "matroska,webm")
        self.assertEqual(len(info.audio_streams), 1)
        self.assertEqual(info.audio_streams[0].codec, "opus")

    def test_select_audio_stream_prefers_explicit_then_default(self) -> None:
        s0 = media.AudioStream(0, 1, "aac", 2, 48000, "eng", "English", False)
        s1 = media.AudioStream(1, 2, "opus", 2, 48000, "jpn", "Japanese", True)
        info = media.MediaInfo(
            duration_sec=100.0,
            has_audio=True,
            audio_codec="aac",
            container="matroska,webm",
            audio_streams=(s0, s1),
        )
        self.assertEqual(media.select_audio_stream(info, None).audio_index, 1)
        self.assertEqual(media.select_audio_stream(info, 0).audio_index, 0)
        with self.assertRaises(ValueError):
            media.select_audio_stream(info, 2)


class TestPipelineRouting(unittest.TestCase):
    def _make_cfg(self, tmp: Path, input_file: Path) -> config.PipelineConfig:
        fake_whisper = tmp / "whisper-cli.exe"
        fake_whisper.write_bytes(b"bin")
        fake_model = tmp / "ggml-small-q5_1.bin"
        fake_model.write_bytes(b"model")
        return config.PipelineConfig(
            input_path=input_file,
            output_dir=tmp / "output",
            work_dir=tmp / "work",
            whisper_bin=fake_whisper,
            model_path=fake_model,
            vad_model_path=None,
            chunk_duration_sec=60.0,
            overlap_sec=2.5,
            keep_awake=False,
        )

    def test_rejects_unsupported_extension_before_probe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            bad_file = tmp / "document.pdf"
            bad_file.write_bytes(b"%PDF-1.4")
            cfg = self._make_cfg(tmp, bad_file)

            with mock.patch("chunkscribe.cli.probe_media") as mock_probe:
                with self.assertRaises(ValueError):
                    cli.run_pipeline(cfg)
                mock_probe.assert_not_called()

    def test_direct_path_skips_mka_when_duration_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            vid = tmp / "clean.mp4"
            vid.write_bytes(b"fake mp4")
            cfg = self._make_cfg(tmp, vid)

            stream = media.AudioStream(0, 1, "aac", 2, 48000, "en", None, True, 30.0)
            info = media.MediaInfo(30.0, True, "aac", "mov,mp4", (stream,))
            fake_stt = TranscriptionResult(
                segments=[Segment(0.0, 2.0, "Hello direct path.")],
                detected_language="en",
                elapsed_sec=0.5,
            )

            with (
                mock.patch("chunkscribe.cli.shutil.which", return_value="ffmpeg"),
                mock.patch("chunkscribe.cli.probe_media", return_value=info),
                mock.patch("chunkscribe.cli.extract_audio_mka") as mock_mka,
                mock.patch("chunkscribe.cli.extract_chunk_wav") as mock_wav,
                mock.patch("chunkscribe.cli.run_whisper_chunk", return_value=fake_stt),
            ):
                rc = cli.run_pipeline(cfg)

            self.assertEqual(rc, 0)
            mock_mka.assert_not_called()
            self.assertEqual(mock_wav.call_args.kwargs["input_path"], vid)
            txt_out = cfg.output_dir / "clean.txt"
            self.assertTrue(txt_out.is_file())
            self.assertIn("Hello direct path.", txt_out.read_text(encoding="utf-8"))

    def test_missing_duration_auto_extracts_mka_then_transcribes_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            vid = tmp / "recorded.webm"
            vid.write_bytes(b"fake webm")
            cfg = self._make_cfg(tmp, vid)

            stream = media.AudioStream(0, 1, "opus", 2, 48000, None, None, True, None)
            info_no_dur = media.MediaInfo(None, True, "opus", "matroska,webm", (stream,))
            info_mka = media.MediaInfo(45.0, True, "opus", "matroska,webm", (stream,))
            fake_stt = TranscriptionResult(
                segments=[Segment(0.0, 3.0, "Hello from webm.")],
                detected_language="en",
                elapsed_sec=0.5,
            )

            def _fake_extract_mka(input_path: Path, out_mka: Path, **kwargs: object) -> Path:
                out_mka.parent.mkdir(parents=True, exist_ok=True)
                out_mka.write_bytes(b"fake mka")
                return out_mka

            with (
                mock.patch("chunkscribe.cli.shutil.which", return_value="ffmpeg"),
                mock.patch("chunkscribe.cli.probe_media", side_effect=[info_no_dur, info_mka]),
                mock.patch("chunkscribe.cli.extract_audio_mka", side_effect=_fake_extract_mka) as mock_mka,
                mock.patch("chunkscribe.cli.extract_chunk_wav") as mock_wav,
                mock.patch("chunkscribe.cli.run_whisper_chunk", return_value=fake_stt),
            ):
                rc = cli.run_pipeline(cfg)

            self.assertEqual(rc, 0)
            mock_mka.assert_called_once()
            # Chunk extraction must read from audio.mka, not the unindexed webm
            wav_source: Path = mock_wav.call_args.kwargs["input_path"]
            self.assertEqual(wav_source.name, "audio.mka")
            # audio.mka should be deleted after final assembly succeeds
            self.assertFalse(wav_source.exists())
            txt_out = cfg.output_dir / "recorded.txt"
            self.assertTrue(txt_out.is_file())
            self.assertIn("Hello from webm.", txt_out.read_text(encoding="utf-8"))

    def test_plan_chunks_folds_tiny_trailing_sliver(self) -> None:
        # 602.0s with 600s chunks -> 2s tail folded into chunk 0
        chunks = media.plan_chunks(602.0, chunk_duration_sec=600.0, overlap_sec=2.5)
        self.assertEqual(len(chunks), 1)
        self.assertAlmostEqual(chunks[0].duration_sec, 602.0)

        # 610.0s with 600s chunks -> 10s tail stays a separate chunk
        chunks_two = media.plan_chunks(610.0, chunk_duration_sec=600.0, overlap_sec=2.5)
        self.assertEqual(len(chunks_two), 2)

        # Very short 3s video -> still 1 chunk
        short = media.plan_chunks(3.0, chunk_duration_sec=600.0, overlap_sec=2.5)
        self.assertEqual(len(short), 1)
        self.assertAlmostEqual(short[0].duration_sec, 3.0)

    def test_final_empty_audio_chunk_completes_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            vid = tmp / "tail_eof.mp4"
            vid.write_bytes(b"fake mp4")
            cfg = self._make_cfg(tmp, vid)

            stream = media.AudioStream(0, 1, "aac", 2, 48000, "en", None, True, 80.0)
            info = media.MediaInfo(80.0, True, "aac", "mov,mp4", (stream,))
            fake_stt = TranscriptionResult(
                segments=[Segment(0.0, 4.0, "First chunk transcript.")],
                detected_language="en",
                elapsed_sec=0.5,
            )

            # Chunk 0 succeeds; Chunk 1 (final) hits EmptyAudioChunkError
            def _extract_side_effect(**kwargs: object) -> Path:
                chunk = kwargs["chunk"]
                if chunk.index == 1:
                    raise media.EmptyAudioChunkError("empty tail wav")
                return kwargs["out_wav"]

            with (
                mock.patch("chunkscribe.cli.shutil.which", return_value="ffmpeg"),
                mock.patch("chunkscribe.cli.probe_media", return_value=info),
                mock.patch("chunkscribe.cli.extract_chunk_wav", side_effect=_extract_side_effect),
                mock.patch("chunkscribe.cli.run_whisper_chunk", return_value=fake_stt) as mock_stt,
            ):
                rc = cli.run_pipeline(cfg)

            self.assertEqual(rc, 0)
            mock_stt.assert_called_once()
            txt_out = cfg.output_dir / "tail_eof.txt"
            self.assertTrue(txt_out.is_file())
            self.assertIn("First chunk transcript.", txt_out.read_text(encoding="utf-8"))

    def test_non_final_empty_audio_chunk_still_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            vid = tmp / "mid_fail.mp4"
            vid.write_bytes(b"fake mp4")
            cfg = self._make_cfg(tmp, vid)

            stream = media.AudioStream(0, 1, "aac", 2, 48000, "en", None, True, 80.0)
            info = media.MediaInfo(80.0, True, "aac", "mov,mp4", (stream,))

            with (
                mock.patch("chunkscribe.cli.shutil.which", return_value="ffmpeg"),
                mock.patch("chunkscribe.cli.probe_media", return_value=info),
                mock.patch(
                    "chunkscribe.cli.extract_chunk_wav",
                    side_effect=media.EmptyAudioChunkError("empty chunk 0"),
                ),
            ):
                with self.assertRaises(media.EmptyAudioChunkError):
                    cli.run_pipeline(cfg)


if __name__ == "__main__":
    unittest.main()
