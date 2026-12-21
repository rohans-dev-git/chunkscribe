"""Stage 4: O(1)-RAM streaming text assembler, seam deduplicator, and exporter."""

from __future__ import annotations

import re
from contextlib import ExitStack
from pathlib import Path
from typing import Iterator, TextIO

from .checkpoint import CheckpointStore
from .stt import Segment

_WORD_CLEAN_RE = re.compile(r"[^\w]+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")


def _char_script(ch: str) -> str | None:
    """Return a coarse script bucket for letters, or None for digits/punctuation."""
    cp = ord(ch)
    if (0x0041 <= cp <= 0x007A) or (0x00C0 <= cp <= 0x024F):
        return "latin"
    if 0x0900 <= cp <= 0x097F:
        return "devanagari"
    if (0xAC00 <= cp <= 0xD7AF) or (0x1100 <= cp <= 0x11FF) or (0x3130 <= cp <= 0x318F):
        return "hangul"
    if 0x0590 <= cp <= 0x05FF:
        return "hebrew"
    if (0x0600 <= cp <= 0x06FF) or (0x0750 <= cp <= 0x077F):
        return "arabic"
    if (0x4E00 <= cp <= 0x9FFF) or (0x3040 <= cp <= 0x30FF):
        return "cjk"
    if 0x0400 <= cp <= 0x04FF:
        return "cyrillic"
    return None


def is_corrupted_segment(text: str) -> bool:
    """Detect broken UTF-8 (\ufffd) or impossible mixed-script hallucination bursts."""
    if "\ufffd" in text:
        return True
    scripts = {s for ch in text if (s := _char_script(ch)) is not None}
    # Devanagari mixed with Hangul/Hebrew/CJK/Cyrillic or 3+ scripts in one cue = token collapse
    if len(scripts) >= 3:
        return True
    if "devanagari" in scripts and (scripts - {"devanagari", "latin"}):
        return True
    return False


def _normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _normalize_word(word: str) -> str:
    return _WORD_CLEAN_RE.sub("", word).lower()


def _trim_seam_word_overlap(prev_text: str, curr_text: str, max_words: int = 12) -> str:
    """Drop leading words in curr_text that duplicate the tail of prev_text."""
    prev_words = prev_text.split()
    curr_words = curr_text.split()
    if not prev_words or not curr_words:
        return curr_text

    prev_norm = [_normalize_word(w) for w in prev_words[-max_words:]]
    curr_norm = [_normalize_word(w) for w in curr_words[:max_words]]

    max_k = min(len(prev_norm), len(curr_norm))
    for k in range(max_k, 0, -1):
        if prev_norm[-k:] == curr_norm[:k] and any(prev_norm[-k:]):
            remaining = " ".join(curr_words[k:]).strip()
            return remaining
    return curr_text


def _format_srt_time(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _format_vtt_time(seconds: float) -> str:
    return _format_srt_time(seconds).replace(",", ".")


def _format_hhmmss(seconds: float) -> str:
    total_sec = max(0, int(seconds))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def iter_clean_segments(store: CheckpointStore) -> Iterator[Segment]:
    """Stream deduplicated, hallucination-filtered segments from chunks.jsonl."""
    prev_chunk_end = -1.0
    prev_emitted_text = ""
    prev_norm_key = ""
    consecutive_repeats = 0
    last_emitted_end = 0.0

    for record in store.iter_chunk_records():
        overlap_leading = float(record.get("overlap_leading_sec") or 0.0)
        chunk_start = float(record.get("start_sec") or 0.0)
        logical_start = chunk_start + overlap_leading
        is_seam_zone = overlap_leading > 0.0 and prev_chunk_end >= 0.0
        seam_trimmed_once = False

        segments = store.segments_from_record(record)
        for seg in segments:
            text = _normalize_text(seg.text)
            if not text or is_corrupted_segment(text):
                continue

            # Drop segments that fall inside the already-covered overlap window
            if is_seam_zone:
                midpoint = 0.5 * (seg.start_sec + seg.end_sec)
                if seg.end_sec <= prev_chunk_end + 0.35 or midpoint < logical_start:
                    continue

                # For the first segment crossing the seam, trim duplicated tail/head words
                if not seam_trimmed_once and prev_emitted_text:
                    text = _trim_seam_word_overlap(prev_emitted_text, text)
                    seam_trimmed_once = True
                    if not text:
                        continue

            # Collapse identical consecutive Whisper hallucination repeats
            norm_key = _WORD_CLEAN_RE.sub("", text).lower()
            if norm_key and norm_key == prev_norm_key:
                consecutive_repeats += 1
                # Allow one genuine back-to-back repeat ("Yes." / "Yes.");
                # drop the 3rd+ identical line (Whisper hallucination loops).
                if consecutive_repeats >= 2:
                    continue
            else:
                prev_norm_key = norm_key
                consecutive_repeats = 0

            # Keep cues strictly monotonic: never start before the previous cue ended.
            start_sec = max(seg.start_sec, last_emitted_end)
            end_sec = max(seg.end_sec, start_sec + 0.05)
            last_emitted_end = end_sec

            prev_emitted_text = text
            yield Segment(start_sec=start_sec, end_sec=end_sec, text=text)

        if segments:
            prev_chunk_end = max(prev_chunk_end, segments[-1].end_sec)
        else:
            chunk_duration = float(record.get("duration_sec") or 0.0)
            prev_chunk_end = max(prev_chunk_end, chunk_start + chunk_duration)


def assemble_outputs(
    store: CheckpointStore,
    output_dir: Path,
    base_name: str,
    formats: tuple[str, ...] = ("txt",),
    timestamps_in_txt: bool = False,
) -> dict[str, Path]:
    """Stream segments from chunks.jsonl directly into .txt / .srt / .vtt files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    with ExitStack() as stack:
        txt_fh: TextIO | None = None
        srt_fh: TextIO | None = None
        vtt_fh: TextIO | None = None

        if "txt" in formats:
            txt_path = output_dir / f"{base_name}.txt"
            txt_fh = stack.enter_context(
                txt_path.open("w", encoding="utf-8", newline="\n")
            )
            written["txt"] = txt_path

        if "srt" in formats:
            srt_path = output_dir / f"{base_name}.srt"
            srt_fh = stack.enter_context(
                srt_path.open("w", encoding="utf-8", newline="\n")
            )
            written["srt"] = srt_path

        if "vtt" in formats:
            vtt_path = output_dir / f"{base_name}.vtt"
            vtt_fh = stack.enter_context(
                vtt_path.open("w", encoding="utf-8", newline="\n")
            )
            vtt_fh.write("WEBVTT\n\n")
            written["vtt"] = vtt_path

        cue_index = 0
        for seg in iter_clean_segments(store):
            cue_index += 1

            if txt_fh is not None:
                if timestamps_in_txt:
                    txt_fh.write(f"[{_format_hhmmss(seg.start_sec)}] {seg.text}\n")
                else:
                    txt_fh.write(f"{seg.text}\n")

            if srt_fh is not None:
                srt_fh.write(
                    f"{cue_index}\n"
                    f"{_format_srt_time(seg.start_sec)} --> {_format_srt_time(seg.end_sec)}\n"
                    f"{seg.text}\n\n"
                )

            if vtt_fh is not None:
                vtt_fh.write(
                    f"{_format_vtt_time(seg.start_sec)} --> {_format_vtt_time(seg.end_sec)}\n"
                    f"{seg.text}\n\n"
                )

    return written
