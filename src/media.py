"""Stage 0 & 1: FFprobe media inspection and on-demand FFmpeg WAV chunk extraction."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .win_utils import get_subprocess_creationflags, terminate_process


@dataclass(frozen=True)
class MediaInfo:
    """Basic media metadata probed from the input file."""

    duration_sec: float
    has_audio: bool
    audio_codec: str | None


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


def probe_media(input_path: Path, ffprobe_bin: str = "ffprobe") -> MediaInfo:
    """Inspect duration and audio stream presence via ffprobe."""
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,codec_name",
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

    streams = payload.get("streams") or []
    audio_codec: str | None = None
    for stream in streams:
        if stream.get("codec_type") == "audio":
            audio_codec = stream.get("codec_name")
            break

    raw_duration = (payload.get("format") or {}).get("duration")
    try:
        duration_sec = float(raw_duration)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Could not determine duration for '{input_path}' (got {raw_duration!r})."
        ) from exc

    if duration_sec <= 0:
        raise RuntimeError(f"Media duration must be positive (got {duration_sec:.2f}s).")

    return MediaInfo(
        duration_sec=duration_sec,
        has_audio=audio_codec is not None,
        audio_codec=audio_codec,
    )


def plan_chunks(
    total_duration_sec: float,
    chunk_duration_sec: float = 600.0,
    overlap_sec: float = 2.5,
) -> list[ChunkSpec]:
    """Build a deterministic sequence of chunks with leading overlap after chunk 0."""
    if total_duration_sec <= 0:
        raise ValueError("total_duration_sec must be > 0")
    if chunk_duration_sec <= 0:
        raise ValueError("chunk_duration_sec must be > 0")
    if overlap_sec < 0 or overlap_sec >= chunk_duration_sec:
        raise ValueError("overlap_sec must be >= 0 and < chunk_duration_sec")

    chunks: list[ChunkSpec] = []
    index = 0
    logical_start = 0.0

    while logical_start < total_duration_sec:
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
        "-ss",
        f"{chunk.start_sec:.3f}",
        "-i",
        str(input_path),
        "-t",
        f"{chunk.duration_sec:.3f}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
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

    if proc.returncode != 0:
        detail = stderr.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"FFmpeg failed on chunk {chunk.index}: {detail}")

    if not out_wav.is_file() or out_wav.stat().st_size <= 44:
        raise RuntimeError(
            f"FFmpeg produced an empty WAV for chunk {chunk.index} at '{out_wav}'."
        )

    return out_wav
