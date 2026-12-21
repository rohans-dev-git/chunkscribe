"""Stage 2: Isolated whisper.cpp subprocess runner and JSON output parser."""

from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .media import ChunkSpec
from .win_utils import get_subprocess_creationflags, terminate_process

_TS_RE = re.compile(r"^\s*(\d+):(\d{2}):(\d{2})[,.](\d{1,3})\s*$")


@dataclass(frozen=True)
class Segment:
    """A single timestamped transcript segment in global media seconds."""

    start_sec: float
    end_sec: float
    text: str


@dataclass(frozen=True)
class TranscriptionResult:
    """Output of a single whisper.cpp chunk transcription run."""

    segments: list[Segment]
    detected_language: str | None
    elapsed_sec: float


def parse_whisper_timestamp(ts: str) -> float:
    """Parse whisper.cpp timestamp ('HH:MM:SS,mmm' or 'HH:MM:SS.mmm') to seconds."""
    match = _TS_RE.match(ts)
    if not match:
        raise ValueError(f"Unrecognized whisper timestamp: {ts!r}")
    hours, minutes, seconds, millis = match.groups()
    ms_val = int(millis.ljust(3, "0"))
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + ms_val / 1000.0


def _parse_whisper_json(json_path: Path, offset_sec: float) -> tuple[list[Segment], str | None]:
    """Parse whisper-cli.exe -oj JSON output and shift timestamps by chunk offset."""
    raw = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))

    detected_lang: str | None = None
    result_block = raw.get("result")
    if isinstance(result_block, dict):
        lang_val = result_block.get("language")
        if isinstance(lang_val, str) and lang_val.strip():
            detected_lang = lang_val.strip().lower()

    segments: list[Segment] = []
    for entry in raw.get("transcription") or []:
        text = str(entry.get("text") or "").strip()
        if not text:
            continue

        offsets = entry.get("offsets")
        timestamps = entry.get("timestamps")
        if isinstance(offsets, dict) and "from" in offsets and "to" in offsets:
            local_start = float(offsets["from"]) / 1000.0
            local_end = float(offsets["to"]) / 1000.0
        elif isinstance(timestamps, dict) and "from" in timestamps and "to" in timestamps:
            local_start = parse_whisper_timestamp(str(timestamps["from"]))
            local_end = parse_whisper_timestamp(str(timestamps["to"]))
        else:
            continue

        global_start = max(0.0, round(offset_sec + local_start, 3))
        global_end = max(global_start, round(offset_sec + local_end, 3))
        segments.append(Segment(start_sec=global_start, end_sec=global_end, text=text))

    return segments, detected_lang


def run_whisper_chunk(
    whisper_bin: Path,
    model_path: Path,
    wav_path: Path,
    chunk: ChunkSpec,
    output_prefix: Path,
    *,
    language: str = "auto",
    threads: int = 2,
    beam_size: int = 3,
    best_of: int = 1,
    max_context: int = 0,
    suppress_nst: bool = True,
    vad_model_path: Path | None = None,
    prompt: str | None = None,
    carry_initial_prompt: bool = True,
    translate: bool = False,
    below_normal: bool = True,
    on_proc_start: Callable[[subprocess.Popen[str]], None] | None = None,
    on_proc_end: Callable[[], None] | None = None,
) -> TranscriptionResult:
    """Run whisper-cli.exe in an isolated subprocess for one WAV chunk."""
    json_out = output_prefix.with_suffix(".json")
    if json_out.exists():
        json_out.unlink()

    cmd = [
        str(whisper_bin),
        "-m",
        str(model_path),
        "-f",
        str(wav_path),
        "-t",
        str(threads),
        "-bs",
        str(beam_size),
        "-bo",
        str(best_of),
        "-mc",
        str(max_context),
        "-l",
        language,
        "-oj",
        "-of",
        str(output_prefix),
        "-np",
    ]
    if suppress_nst:
        cmd.append("-sns")
    if prompt:
        cmd.extend(["--prompt", prompt])
        if carry_initial_prompt:
            cmd.append("--carry-initial-prompt")
    if translate:
        cmd.append("--translate")
    if vad_model_path is not None and vad_model_path.is_file():
        cmd.extend([
            "--vad",
            "--vad-model",
            str(vad_model_path),
            "--vad-speech-pad-ms",
            "200",
            "--vad-min-silence-duration-ms",
            "300",
        ])

    start_wall = time.monotonic()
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
        stdout, stderr = proc.communicate()
    except KeyboardInterrupt:
        terminate_process(proc)
        raise
    finally:
        if on_proc_end is not None:
            on_proc_end()

    elapsed = time.monotonic() - start_wall

    if proc.returncode != 0:
        detail = stderr.strip() or stdout.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"whisper-cli failed on chunk {chunk.index}: {detail}")

    if not json_out.is_file():
        raise RuntimeError(
            f"whisper-cli succeeded on chunk {chunk.index} but did not create '{json_out}'."
        )

    segments, detected_lang = _parse_whisper_json(json_out, offset_sec=chunk.start_sec)
    return TranscriptionResult(
        segments=segments,
        detected_language=detected_lang,
        elapsed_sec=round(elapsed, 2),
    )
