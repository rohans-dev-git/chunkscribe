"""Stage 0 & 1: FFprobe media inspection, conditional .mka extraction, and WAV chunking."""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .win_utils import get_subprocess_creationflags, terminate_process

_HMS_DURATION_RE = re.compile(r"^\s*(\d+):(\d{2}):(\d{2}(?:\.\d+)?)\s*$")
_FFMPEG_TIME_RE = re.compile(r"time=(\d+):(\d{2}):(\d{2}(?:\.\d+)?)")


class EmptyAudioChunkError(RuntimeError):
    """Raised when FFmpeg produces an empty WAV (e.g. seek past audio EOF)."""


@dataclass(frozen=True)
class AudioStream:
    """Metadata for a single audio stream inside a media container."""

    audio_index: int
    stream_index: int
    codec: str | None
    channels: int | None
    sample_rate: int | None
    language: str | None
    title: str | None
    is_default: bool
    duration_sec: float | None = None


@dataclass(frozen=True)
class MediaInfo:
    """Media metadata probed from the input file."""

    duration_sec: float | None
    has_audio: bool
    audio_codec: str | None
    container: str | None = None
    audio_streams: tuple[AudioStream, ...] = ()


@dataclass(frozen=True)
class ChunkSpec:
    """Defines a single audio chunk window on the global media timeline."""

    index: int
    start_sec: float
    duration_sec: float
    overlap_leading_sec: float

    @property
    def end_sec(self) -> float:
        return self.start_sec + self.duration_sec

    @property
    def logical_start_sec(self) -> float:
        return self.start_sec + self.overlap_leading_sec


def parse_duration_value(raw: object) -> float | None:
    """Parse a float seconds value or MKV 'HH:MM:SS.nnnnnnnnn' DURATION tag."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.upper() == "N/A":
        return None

    try:
        val = float(text)
        return val if val > 0 else None
    except ValueError:
        pass

    match = _HMS_DURATION_RE.match(text)
    if match:
        hours, minutes, seconds = match.groups()
        val = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        return val if val > 0 else None

    return None


def _parse_optional_int(raw: object) -> int | None:
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def probe_media(input_path: Path, ffprobe_bin: str = "ffprobe") -> MediaInfo:
    """Inspect container, audio streams, and duration via ffprobe.

    Returns MediaInfo with duration_sec=None when the container omits duration
    (common in browser/OBS WebM or unindexed MKV files).
    """
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        (
            "format=duration,format_name:"
            "stream=index,codec_type,codec_name,channels,sample_rate,duration:"
            "stream_disposition=default:"
            "stream_tags=language,title,DURATION"
        ),
        "-of",
        "json",
        str(input_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or "unknown ffprobe error"
        raise RuntimeError(f"ffprobe failed for '{input_path}': {detail}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON: {exc}") from exc

    fmt_block = payload.get("format") or {}
    container = fmt_block.get("format_name")
    format_duration = parse_duration_value(fmt_block.get("duration"))

    audio_streams: list[AudioStream] = []
    for stream in payload.get("streams") or []:
        if stream.get("codec_type") != "audio":
            continue
        tags = stream.get("tags") or {}
        disposition = stream.get("disposition") or {}
        stream_dur = parse_duration_value(stream.get("duration"))
        if stream_dur is None:
            for key in ("DURATION", "duration"):
                stream_dur = parse_duration_value(tags.get(key))
                if stream_dur is not None:
                    break

        lang_raw = tags.get("language") or tags.get("LANGUAGE")
        title_raw = tags.get("title") or tags.get("TITLE")
        audio_streams.append(
            AudioStream(
                audio_index=len(audio_streams),
                stream_index=_parse_optional_int(stream.get("index")) or 0,
                codec=stream.get("codec_name"),
                channels=_parse_optional_int(stream.get("channels")),
                sample_rate=_parse_optional_int(stream.get("sample_rate")),
                language=str(lang_raw).strip() if lang_raw else None,
                title=str(title_raw).strip() if title_raw else None,
                is_default=bool(disposition.get("default")),
                duration_sec=stream_dur,
            )
        )

    duration_sec = format_duration
    if duration_sec is None and audio_streams:
        default_stream = next((s for s in audio_streams if s.is_default), audio_streams[0])
        duration_sec = default_stream.duration_sec

    first_codec = audio_streams[0].codec if audio_streams else None
    return MediaInfo(
        duration_sec=duration_sec,
        has_audio=bool(audio_streams),
        audio_codec=first_codec,
        container=str(container) if container else None,
        audio_streams=tuple(audio_streams),
    )


def select_audio_stream(
    info: MediaInfo,
    track_index: int | None = None,
) -> AudioStream:
    """Select an audio stream by explicit 0-based audio index, default flag, or first."""
    if not info.audio_streams:
        raise RuntimeError("Input file contains no audio stream.")

    if track_index is not None:
        if track_index < 0 or track_index >= len(info.audio_streams):
            raise ValueError(
                f"--audio-track {track_index} is out of range "
                f"(file has {len(info.audio_streams)} audio track(s): 0..{len(info.audio_streams) - 1})."
            )
        return info.audio_streams[track_index]

    for stream in info.audio_streams:
        if stream.is_default:
            return stream
    return info.audio_streams[0]


def format_audio_stream(stream: AudioStream) -> str:
    """Format an AudioStream for concise CLI display."""
    parts = [f"#{stream.audio_index}", stream.codec or "unknown"]
    if stream.channels:
        parts.append(f"{stream.channels}ch")
    if stream.sample_rate:
        parts.append(f"{stream.sample_rate}Hz")
    if stream.language:
        parts.append(f"[{stream.language}]")
    if stream.title:
        parts.append(f'"{stream.title}"')
    if stream.is_default:
        parts.append("(default)")
    return " ".join(parts)


def extract_audio_mka(
    input_path: Path,
    out_mka: Path,
    *,
    audio_stream_index: int = 0,
    ffmpeg_bin: str = "ffmpeg",
    below_normal: bool = True,
    on_proc_start: Callable[[subprocess.Popen[str]], None] | None = None,
    on_proc_end: Callable[[], None] | None = None,
) -> Path:
    """Extract the selected audio track into a seekable .mka container.

    Uses lossless stream copy (-c:a copy) first; falls back to FLAC (-c:a flac)
    if the source bitstream cannot be remuxed directly. Writes atomically via a
    temporary file so interrupted runs never leave a corrupt audio.mka behind.
    """
    out_mka.parent.mkdir(parents=True, exist_ok=True)
    tmp_mka = out_mka.with_name(f"{out_mka.stem}.tmp{out_mka.suffix}")

    def _run_extract(codec_args: list[str]) -> tuple[int, str]:
        if tmp_mka.exists():
            tmp_mka.unlink()
        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-err_detect",
            "ignore_err",
            "-i",
            str(input_path),
            "-map",
            f"0:a:{audio_stream_index}",
            "-vn",
            *codec_args,
            str(tmp_mka),
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=get_subprocess_creationflags(below_normal),
        )
        if on_proc_start is not None:
            on_proc_start(proc)
        try:
            _, stderr = proc.communicate()
        except KeyboardInterrupt:
            terminate_process(proc)
            if tmp_mka.exists():
                try:
                    tmp_mka.unlink()
                except OSError:
                    pass
            raise
        finally:
            if on_proc_end is not None:
                on_proc_end()
        return proc.returncode, stderr.strip()

    rc, err = _run_extract(["-c:a", "copy"])
    if rc != 0 or not tmp_mka.is_file() or tmp_mka.stat().st_size == 0:
        rc, err_flac = _run_extract(["-c:a", "flac"])
        if rc != 0 or not tmp_mka.is_file() or tmp_mka.stat().st_size == 0:
            if tmp_mka.exists():
                try:
                    tmp_mka.unlink()
                except OSError:
                    pass
            detail = err_flac or err or f"exit code {rc}"
            raise RuntimeError(f"FFmpeg failed to extract audio .mka: {detail}")

    os.replace(tmp_mka, out_mka)
    return out_mka


def scan_duration_ffmpeg(
    input_path: Path,
    *,
    audio_stream_index: int = 0,
    ffmpeg_bin: str = "ffmpeg",
    below_normal: bool = True,
    on_proc_start: Callable[[subprocess.Popen[str]], None] | None = None,
    on_proc_end: Callable[[], None] | None = None,
) -> float | None:
    """Fallback duration scan via FFmpeg null decode when metadata has no length."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-i",
        str(input_path),
        "-map",
        f"0:a:{audio_stream_index}",
        "-vn",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=get_subprocess_creationflags(below_normal),
    )
    if on_proc_start is not None:
        on_proc_start(proc)
    try:
        _, stderr = proc.communicate()
    except KeyboardInterrupt:
        terminate_process(proc)
        raise
    finally:
        if on_proc_end is not None:
            on_proc_end()

    matches = _FFMPEG_TIME_RE.findall(stderr or "")
    if not matches:
        return None
    hours, minutes, seconds = matches[-1]
    val = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    return val if val > 0 else None


def plan_chunks(
    total_duration_sec: float,
    chunk_duration_sec: float = 600.0,
    overlap_sec: float = 2.5,
    min_tail_sec: float = 5.0,
) -> list[ChunkSpec]:
    """Build a deterministic sequence of chunks with leading overlap after chunk 0.

    Trailing slivers shorter than `min_tail_sec` (clamped to 25% of chunk_duration_sec)
    are folded into the previous chunk so we don't spawn an extra STT pass for a
    sub-second tail or seek past the end of a slightly shorter audio track.
    """
    if total_duration_sec <= 0:
        raise ValueError("total_duration_sec must be > 0")
    if chunk_duration_sec <= 0:
        raise ValueError("chunk_duration_sec must be > 0")
    if overlap_sec < 0 or overlap_sec >= chunk_duration_sec:
        raise ValueError("overlap_sec must be >= 0 and < chunk_duration_sec")

    effective_min_tail = max(0.0, min(min_tail_sec, chunk_duration_sec * 0.25))
    chunks: list[ChunkSpec] = []
    index = 0
    logical_start = 0.0

    while logical_start < total_duration_sec:
        remaining_logical = total_duration_sec - logical_start
        if chunks and remaining_logical <= effective_min_tail:
            prev = chunks[-1]
            chunks[-1] = ChunkSpec(
                index=prev.index,
                start_sec=prev.start_sec,
                duration_sec=round(total_duration_sec - prev.start_sec, 3),
                overlap_leading_sec=prev.overlap_leading_sec,
            )
            break

        if index == 0:
            actual_start = 0.0
            leading_overlap = 0.0
        else:
            actual_start = max(0.0, logical_start - overlap_sec)
            leading_overlap = logical_start - actual_start

        logical_end = min(logical_start + chunk_duration_sec, total_duration_sec)
        actual_duration = max(0.0, logical_end - actual_start)
        if actual_duration <= 0.05:
            break

        chunks.append(
            ChunkSpec(
                index=index,
                start_sec=round(actual_start, 3),
                duration_sec=round(actual_duration, 3),
                overlap_leading_sec=round(leading_overlap, 3),
            )
        )
        index += 1
        logical_start = logical_end

    return chunks


def extract_chunk_wav(
    input_path: Path,
    chunk: ChunkSpec,
    out_wav: Path,
    ffmpeg_bin: str = "ffmpeg",
    audio_stream_index: int = 0,
    enhance_audio: bool = False,
    below_normal: bool = True,
    on_proc_start: Callable[[subprocess.Popen[str]], None] | None = None,
    on_proc_end: Callable[[], None] | None = None,
) -> Path:
    """Extract a single 16 kHz mono 16-bit PCM WAV chunk directly to disk."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if out_wav.exists():
        out_wav.unlink()

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-err_detect",
        "ignore_err",
        "-ss",
        f"{chunk.start_sec:.3f}",
        "-i",
        str(input_path),
        "-t",
        f"{chunk.duration_sec:.3f}",
        "-map",
        f"0:a:{audio_stream_index}",
        "-vn",
    ]
    if enhance_audio:
        cmd.extend(["-af", "highpass=f=80,dynaudnorm"])
    cmd.extend([
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=get_subprocess_creationflags(below_normal),
    )
    if on_proc_start is not None:
        on_proc_start(proc)

    try:
        _, stderr = proc.communicate()
    except KeyboardInterrupt:
        terminate_process(proc)
        raise
    finally:
        if on_proc_end is not None:
            on_proc_end()

    if proc.returncode != 0:
        detail = stderr.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"FFmpeg failed on chunk {chunk.index}: {detail}")

    if not out_wav.is_file() or out_wav.stat().st_size <= 44:
        raise EmptyAudioChunkError(
            f"FFmpeg produced an empty WAV for chunk {chunk.index} at '{out_wav}'."
        )

    return out_wav
