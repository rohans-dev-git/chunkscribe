"""Stage 3: Atomic job state and append-only JSONL checkpoint persistence."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from .media import ChunkSpec
from .stt import Segment, TranscriptionResult

_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def compute_job_id(input_path: Path) -> str:
    """Derive a deterministic, filesystem-safe job ID from file identity."""
    resolved = input_path.resolve()
    stat = resolved.stat()
    fingerprint = f"{resolved.name}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8")
    digest = hashlib.sha256(fingerprint).hexdigest()[:12]
    slug = _SLUG_RE.sub("_", resolved.stem).strip("._-")[:40] or "video"
    return f"{slug}_{digest}"


@dataclass
class JobState:
    """Resumable metadata persisted to state.json."""

    job_id: str
    input_path: str
    duration_sec: float
    chunk_duration_sec: float
    overlap_sec: float
    total_chunks: int
    model_name: str
    language_mode: str
    audio_stream_index: int = 0
    used_mka_remux: bool = False
    locked_language: str | None = None
    completed_chunks: list[int] = field(default_factory=list)
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    updated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class CheckpointStore:
    """Manages per-job state.json, chunks.jsonl, and temp/ directory."""

    def __init__(self, work_root: Path, job_id: str) -> None:
        self.job_dir = work_root / job_id
        self.temp_dir = self.job_dir / "temp"
        self.state_path = self.job_dir / "state.json"
        self.chunks_path = self.job_dir / "chunks.jsonl"
        self.remux_path = self.job_dir / "audio.mka"
        self.job_id = job_id

    def prepare_dirs(self) -> None:
        self.job_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def reset(self) -> None:
        if self.job_dir.exists():
            shutil.rmtree(self.job_dir)
        self.prepare_dirs()

    def cleanup_temp(self) -> None:
        """Delete temporary WAV/JSON files from temp/ without touching checkpoints."""
        if not self.temp_dir.exists():
            return
        for child in self.temp_dir.iterdir():
            try:
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            except OSError:
                pass

    def delete_remux(self) -> None:
        """Delete the intermediate audio.mka file while preserving checkpoints."""
        for candidate in (
            self.remux_path,
            self.remux_path.with_name(f"{self.remux_path.stem}.tmp{self.remux_path.suffix}"),
        ):
            if candidate.exists():
                try:
                    candidate.unlink()
                except OSError:
                    pass

    def delete_job_dir(self) -> None:
        if self.job_dir.exists():
            shutil.rmtree(self.job_dir, ignore_errors=True)

    def load_state(self) -> JobState | None:
        if not self.state_path.is_file():
            return None
        data = json.loads(self.state_path.read_text(encoding="utf-8"))
        valid_keys = {f.name for f in fields(JobState)}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return JobState(**filtered)

    def save_state(self, state: JobState) -> None:
        """Atomically write state.json via temp file + os.replace."""
        self.prepare_dirs()
        state.updated_at = datetime.now(timezone.utc).isoformat()
        tmp_path = self.state_path.with_suffix(".json.tmp")
        payload = json.dumps(asdict(state), ensure_ascii=False, indent=2)
        with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, self.state_path)

    def load_or_create(
        self,
        *,
        input_path: Path,
        duration_sec: float,
        chunk_duration_sec: float,
        overlap_sec: float,
        total_chunks: int,
        model_name: str,
        language_mode: str,
        audio_stream_index: int = 0,
        used_mka_remux: bool = False,
        force_restart: bool = False,
    ) -> tuple[JobState, bool]:
        """Load an existing compatible checkpoint or initialize a new one.

        Returns (state, resumed).
        """
        if force_restart:
            self.reset()
        else:
            existing = self.load_state()
            if existing is not None:
                compatible = (
                    abs(existing.chunk_duration_sec - chunk_duration_sec) < 1e-3
                    and abs(existing.overlap_sec - overlap_sec) < 1e-3
                    and existing.total_chunks == total_chunks
                    and existing.audio_stream_index == audio_stream_index
                )
                if compatible:
                    self.prepare_dirs()
                    self.cleanup_temp()
                    return existing, True
                raise RuntimeError(
                    f"Existing checkpoint at '{self.job_dir}' used different settings "
                    f"(chunk={existing.chunk_duration_sec}s, overlap={existing.overlap_sec}s, "
                    f"audio_track={existing.audio_stream_index}). "
                    f"Re-run with matching settings or pass --force-restart."
                )

        self.prepare_dirs()
        state = JobState(
            job_id=self.job_id,
            input_path=str(input_path.resolve()),
            duration_sec=duration_sec,
            chunk_duration_sec=chunk_duration_sec,
            overlap_sec=overlap_sec,
            total_chunks=total_chunks,
            model_name=model_name,
            language_mode=language_mode,
            audio_stream_index=audio_stream_index,
            used_mka_remux=used_mka_remux,
        )
        self.save_state(state)
        return state, False

    def append_chunk(
        self,
        state: JobState,
        chunk: ChunkSpec,
        result: TranscriptionResult,
    ) -> None:
        """Append one completed chunk to chunks.jsonl and atomically update state.json."""
        record = {
            "chunk_index": chunk.index,
            "start_sec": chunk.start_sec,
            "duration_sec": chunk.duration_sec,
            "overlap_leading_sec": chunk.overlap_leading_sec,
            "detected_language": result.detected_language,
            "elapsed_sec": result.elapsed_sec,
            "segments": [
                {"start_sec": s.start_sec, "end_sec": s.end_sec, "text": s.text}
                for s in result.segments
            ],
        }

        with self.chunks_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

        if chunk.index not in state.completed_chunks:
            state.completed_chunks.append(chunk.index)
            state.completed_chunks.sort()

        if (
            state.language_mode == "auto-lock"
            and state.locked_language is None
            and result.detected_language
            and len(result.segments) > 0  # silent/music intros default to "en"; don't lock on them
        ):
            state.locked_language = result.detected_language

        self.save_state(state)

    def iter_chunk_records(self) -> Iterator[dict]:
        """Stream chunks.jsonl line-by-line (O(1) RAM), deduplicating chunk_index."""
        if not self.chunks_path.is_file():
            return

        seen: set[int] = set()
        with self.chunks_path.open("r", encoding="utf-8", errors="replace") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                idx = record.get("chunk_index")
                if not isinstance(idx, int) or idx in seen:
                    continue
                seen.add(idx)
                yield record

    @staticmethod
    def segments_from_record(record: dict) -> list[Segment]:
        segments: list[Segment] = []
        for item in record.get("segments") or []:
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            segments.append(
                Segment(
                    start_sec=float(item["start_sec"]),
                    end_sec=float(item["end_sec"]),
                    text=text,
                )
            )
        return segments
