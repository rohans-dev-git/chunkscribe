"""CLI entry point and sequential chunk-by-chunk transcription orchestrator."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__
from .assembler import assemble_outputs
from .checkpoint import CheckpointStore, compute_job_id
from .config import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_WORK_DIR,
    KNOWN_MEDIA_EXTENSIONS,
    MODEL_PROFILES,
    SCRIPT_STYLE_PROMPTS,
    SUPPORTED_FORMATS,
    PipelineConfig,
    is_known_media_file,
    resolve_model_path,
    resolve_vad_model_path,
    resolve_whisper_bin,
)
from .media import (
    EmptyAudioChunkError,
    extract_audio_mka,
    extract_chunk_wav,
    format_audio_stream,
    plan_chunks,
    probe_media,
    scan_duration_ffmpeg,
    select_audio_stream,
)
from .stt import TranscriptionResult, run_whisper_chunk
from .win_utils import KeepAwake, configure_utf8_stdio, terminate_process


def _format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def _parse_formats(raw: str) -> tuple[str, ...]:
    items = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if not items:
        raise argparse.ArgumentTypeError("At least one output format is required.")
    invalid = [fmt for fmt in items if fmt not in SUPPORTED_FORMATS]
    if invalid:
        raise argparse.ArgumentTypeError(
            f"Unsupported format(s): {', '.join(invalid)}. "
            f"Choose from: {', '.join(SUPPORTED_FORMATS)}."
        )
    # Deduplicate while preserving order
    return tuple(dict.fromkeys(items))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m chunkscribe",
        description=(
            "chunkscribe: low-RAM, CPU-only video-to-text transcription using FFmpeg + "
            "whisper.cpp with disk-backed JSONL checkpointing."
        ),
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to the input video or audio file (.mp4, .mkv, .webm, .wav, etc.).",
    )
    parser.add_argument(
        "--profile",
        choices=tuple(MODEL_PROFILES.keys()),
        default="fast",
        help=(
            "Model preset: fast=small-q5_0 (~600 MB RAM, default), "
            "balanced=medium-q5_0 (~1.3 GB), accurate=large-v3-turbo-q5_0 (~1.6 GB)."
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Explicit path to a GGML Whisper model file (overrides --profile).",
    )
    parser.add_argument(
        "--whisper-bin",
        type=str,
        default=None,
        help="Explicit path to whisper-cli.exe (defaults to bin/whisper/whisper-cli.exe or PATH).",
    )
    parser.add_argument(
        "--vad-model",
        type=str,
        default=None,
        help="Path to Silero VAD GGML model (auto-detected in models/ if present).",
    )
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable whisper.cpp built-in Silero VAD silence stripping.",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="auto-lock",
        help=(
            "Language mode: 'auto-lock' (detect on chunk 1 and lock, default), "
            "'per-chunk' (auto-detect every chunk for mixed-language videos), "
            "or a fixed ISO-639-1 code (e.g. 'en', 'hi', 'es')."
        ),
    )
    parser.add_argument(
        "--chunk-minutes",
        type=float,
        default=10.0,
        help="Chunk duration in minutes (default: 10.0).",
    )
    parser.add_argument(
        "--overlap-seconds",
        type=float,
        default=2.5,
        help="Overlap in seconds at chunk boundaries for clean stitching (default: 2.5).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="CPU threads for whisper.cpp (default: 2 for physical cores on dual-core CPUs).",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=3,
        help="Beam size for decoding (default: 3; use 5 for max accuracy or 1 for fastest greedy).",
    )
    parser.add_argument(
        "--max-context",
        type=int,
        default=0,
        help="Max previous text tokens carried between 30s windows (default: 0 to prevent hallucination spirals).",
    )
    parser.add_argument(
        "--formats",
        type=_parse_formats,
        default=("txt",),
        help="Comma-separated output formats: txt, srt, vtt (default: txt).",
    )
    parser.add_argument(
        "--timestamps-in-txt",
        action="store_true",
        help="Prefix each line in .txt output with [HH:MM:SS].",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for final transcripts (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK_DIR,
        help=f"Directory for resumable job checkpoints (default: {DEFAULT_WORK_DIR}).",
    )
    parser.add_argument(
        "--no-keep-awake",
        action="store_true",
        help="Allow Windows to enter idle sleep during long runs.",
    )
    parser.add_argument(
        "--normal-priority",
        action="store_true",
        help="Run child processes at normal priority instead of BELOW_NORMAL.",
    )
    parser.add_argument(
        "--force-restart",
        action="store_true",
        help="Discard any existing checkpoint for this input file and start from chunk 1.",
    )
    parser.add_argument(
        "--clean-work",
        action="store_true",
        help="Delete the job checkpoint folder in work/ after final assembly succeeds.",
    )
    parser.add_argument(
        "--assemble-only",
        action="store_true",
        help="Skip transcription and re-assemble outputs from an existing checkpoint.",
    )
    parser.add_argument(
        "--list-tracks",
        action="store_true",
        help="List audio tracks in the input file and exit.",
    )
    parser.add_argument(
        "--audio-track",
        type=int,
        default=None,
        help="0-based audio track index to transcribe (default: default-flagged or track 0).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Initial prompt for whisper (custom vocabulary, names, jargon).",
    )
    parser.add_argument(
        "--script-style",
        choices=tuple(SCRIPT_STYLE_PROMPTS.keys()),
        default="auto",
        help=(
            "Script style anchor carried across windows via --carry-initial-prompt: "
            "auto (none), devanagari, hinglish (mixed Devanagari+English), or romanized."
        ),
    )
    parser.add_argument(
        "--no-carry-prompt",
        action="store_true",
        help="Do not pass --carry-initial-prompt when a prompt/script-style is set.",
    )
    parser.add_argument(
        "--enhance-audio",
        action="store_true",
        help="Apply FFmpeg speech conditioning (highpass=80Hz + dynaudnorm) when extracting chunks.",
    )
    parser.add_argument(
        "--translate",
        action="store_true",
        help="Translate foreign speech directly to English.",
    )
    parser.add_argument(
        "--remux-audio",
        action="store_true",
        help="Force one-time .mka audio extraction before chunking even when duration is present.",
    )
    parser.add_argument(
        "--allow-unknown-ext",
        action="store_true",
        help="Bypass the known video/audio file extension regex check.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _config_from_args(args: argparse.Namespace) -> PipelineConfig:
    if args.chunk_minutes <= 0:
        raise ValueError("--chunk-minutes must be > 0.")
    if args.overlap_seconds < 0 or args.overlap_seconds >= args.chunk_minutes * 60:
        raise ValueError("--overlap-seconds must be >= 0 and less than chunk duration.")
    if args.threads < 1:
        raise ValueError("--threads must be >= 1.")
    if args.beam_size < 1:
        raise ValueError("--beam-size must be >= 1.")
    if args.max_context < -1:
        raise ValueError("--max-context must be >= -1.")
    if args.audio_track is not None and args.audio_track < 0:
        raise ValueError("--audio-track must be >= 0.")

    style_prompt = SCRIPT_STYLE_PROMPTS.get(args.script_style, "")
    user_prompt = (args.prompt or "").strip()
    combined_prompt = " ".join(p for p in (style_prompt, user_prompt) if p) or None

    return PipelineConfig(
        input_path=args.input.expanduser().resolve(),
        output_dir=args.output_dir.expanduser().resolve(),
        work_dir=args.work_dir.expanduser().resolve(),
        whisper_bin=resolve_whisper_bin(args.whisper_bin),
        model_path=resolve_model_path(profile=args.profile, explicit_path=args.model),
        vad_model_path=resolve_vad_model_path(
            explicit_path=args.vad_model, disable_vad=args.no_vad
        ),
        chunk_duration_sec=args.chunk_minutes * 60.0,
        overlap_sec=args.overlap_seconds,
        threads=args.threads,
        beam_size=args.beam_size,
        best_of=1,
        max_context=args.max_context,
        suppress_nst=True,
        prompt=combined_prompt,
        carry_initial_prompt=not args.no_carry_prompt,
        translate=args.translate,
        enhance_audio=args.enhance_audio,
        language_mode=args.lang.strip().lower(),
        formats=args.formats,
        timestamps_in_txt=args.timestamps_in_txt,
        keep_awake=not args.no_keep_awake,
        below_normal_priority=not args.normal_priority,
        force_restart=args.force_restart,
        clean_work=args.clean_work,
        assemble_only=args.assemble_only,
        audio_track=args.audio_track,
        force_remux=args.remux_audio,
        allow_unknown_ext=args.allow_unknown_ext,
        list_tracks=args.list_tracks,
    )


def _validate_environment(cfg: PipelineConfig) -> None:
    if not cfg.input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {cfg.input_path}")

    if not cfg.allow_unknown_ext and not is_known_media_file(cfg.input_path):
        supported = ", ".join(f".{ext}" for ext in KNOWN_MEDIA_EXTENSIONS)
        raise ValueError(
            f"Unsupported file type '{cfg.input_path.suffix or '<none>'}' for '{cfg.input_path.name}'.\n"
            f"Supported extensions: {supported}\n"
            "Pass --allow-unknown-ext to bypass this check."
        )

    if cfg.assemble_only:
        return

    if shutil.which(cfg.ffprobe_bin) is None:
        raise FileNotFoundError(
            "FFprobe not found on PATH. Install FFmpeg on Windows via: choco install ffmpeg -y"
        )

    if cfg.list_tracks:
        return

    if shutil.which(cfg.ffmpeg_bin) is None:
        raise FileNotFoundError(
            "FFmpeg not found on PATH. Install it on Windows via: choco install ffmpeg -y"
        )
    if not cfg.whisper_bin.is_file():
        raise FileNotFoundError(
            f"whisper-cli binary not found at: {cfg.whisper_bin}\n"
            "Download whisper-bin-x64.zip from ggml-org/whisper.cpp releases "
            "and extract into bin/whisper/, or pass --whisper-bin."
        )
    if not cfg.model_path.is_file():
        raise FileNotFoundError(
            f"Whisper GGML model not found at: {cfg.model_path}\n"
            "Place the quantized model in models/ or pass --model."
        )


def _resolve_chunk_language(language_mode: str, locked_language: str | None) -> str:
    if language_mode == "auto-lock":
        return locked_language if locked_language else "auto"
    if language_mode == "per-chunk":
        return "auto"
    return language_mode


def run_pipeline(cfg: PipelineConfig) -> int:
    """Execute the full chunk-by-chunk transcription and assembly pipeline."""
    _validate_environment(cfg)

    job_id = compute_job_id(cfg.input_path)
    store = CheckpointStore(cfg.work_dir, job_id)

    if cfg.assemble_only:
        if not store.chunks_path.is_file():
            raise FileNotFoundError(
                f"No checkpoint found at '{store.chunks_path}' for --assemble-only."
            )
        written = assemble_outputs(
            store=store,
            output_dir=cfg.output_dir,
            base_name=cfg.input_path.stem,
            formats=cfg.formats,
            timestamps_in_txt=cfg.timestamps_in_txt,
        )
        print("Assembled outputs from existing checkpoint:")
        for fmt, path in written.items():
            print(f"  [{fmt}] {path}")
        return 0

    media_info = probe_media(cfg.input_path, ffprobe_bin=cfg.ffprobe_bin)
    if cfg.list_tracks:
        dur_str = (
            _format_duration(media_info.duration_sec)
            if media_info.duration_sec is not None
            else "N/A (auto .mka extraction will be used)"
        )
        print(f"File       : {cfg.input_path.name}")
        print(f"Container  : {media_info.container or 'unknown'} | Duration: {dur_str}")
        if not media_info.audio_streams:
            print("Audio      : none")
            return 1
        print("Audio tracks:")
        for stream in media_info.audio_streams:
            print(f"  {format_audio_stream(stream)}")
        return 0

    if not media_info.has_audio:
        raise RuntimeError(f"Input file contains no audio stream: {cfg.input_path}")

    selected_stream = select_audio_stream(media_info, cfg.audio_track)
    duration_sec = (
        media_info.duration_sec
        if media_info.duration_sec is not None
        else selected_stream.duration_sec
    )
    needs_mka = (duration_sec is None) or cfg.force_remux

    if cfg.force_restart:
        store.reset()

    active_proc: list[subprocess.Popen[str] | None] = [None]

    def _on_start(proc: subprocess.Popen[str]) -> None:
        active_proc[0] = proc

    def _on_end() -> None:
        active_proc[0] = None

    chunk_times: list[float] = []

    try:
        with KeepAwake(enabled=cfg.keep_awake):
            if needs_mka:
                store.prepare_dirs()
                if store.remux_path.is_file() and store.remux_path.stat().st_size > 0:
                    print(f"Prep       : Reusing existing audio remux ({store.remux_path.name})", flush=True)
                else:
                    reason = (
                        "Duration missing in container"
                        if duration_sec is None
                        else "--remux-audio requested"
                    )
                    print(
                        f"Prep       : {reason} — extracting audio to {store.remux_path.name} ...",
                        flush=True,
                    )
                    extract_audio_mka(
                        input_path=cfg.input_path,
                        out_mka=store.remux_path,
                        audio_stream_index=selected_stream.audio_index,
                        ffmpeg_bin=cfg.ffmpeg_bin,
                        below_normal=cfg.below_normal_priority,
                        on_proc_start=_on_start,
                        on_proc_end=_on_end,
                    )

                remux_info = probe_media(store.remux_path, ffprobe_bin=cfg.ffprobe_bin)
                duration_sec = remux_info.duration_sec
                if duration_sec is None:
                    print("Prep       : Scanning audio length via FFmpeg ...", flush=True)
                    duration_sec = scan_duration_ffmpeg(
                        store.remux_path,
                        audio_stream_index=0,
                        ffmpeg_bin=cfg.ffmpeg_bin,
                        below_normal=cfg.below_normal_priority,
                        on_proc_start=_on_start,
                        on_proc_end=_on_end,
                    )
                if duration_sec is None:
                    raise RuntimeError(
                        f"Could not determine audio duration for '{cfg.input_path}' even after .mka extraction."
                    )
                chunk_source_path = store.remux_path
                source_audio_index = 0
            else:
                chunk_source_path = cfg.input_path
                source_audio_index = selected_stream.audio_index

            chunks = plan_chunks(
                total_duration_sec=duration_sec,
                chunk_duration_sec=cfg.chunk_duration_sec,
                overlap_sec=cfg.overlap_sec,
            )
            state, resumed = store.load_or_create(
                input_path=cfg.input_path,
                duration_sec=duration_sec,
                chunk_duration_sec=cfg.chunk_duration_sec,
                overlap_sec=cfg.overlap_sec,
                total_chunks=len(chunks),
                model_name=cfg.model_path.name,
                language_mode=cfg.language_mode,
                audio_stream_index=selected_stream.audio_index,
                used_mka_remux=needs_mka,
                force_restart=False,
            )

            print(f"Input      : {cfg.input_path.name} ({_format_duration(duration_sec)})")
            print(
                f"Audio      : {format_audio_stream(selected_stream)} | "
                f"Source: {'audio.mka (auto-extracted)' if needs_mka else 'direct'}"
            )
            if len(media_info.audio_streams) > 1 and cfg.audio_track is None:
                print(
                    f"Notice     : {len(media_info.audio_streams)} audio tracks found; "
                    f"auto-selected #{selected_stream.audio_index} (use --list-tracks / --audio-track to change)."
                )
            print(f"Job ID     : {job_id} ({'RESUMED' if resumed else 'NEW'})")
            print(
                f"Model      : {cfg.model_path.name} | Threads: {cfg.threads} | Beam: {cfg.beam_size}"
            )
            print(
                f"VAD        : {cfg.vad_model_path.name if cfg.vad_model_path else 'disabled (no VAD model found)'}"
            )
            print(
                f"Chunks     : {len(chunks)} total "
                f"({len(state.completed_chunks)} done, {len(chunks) - len(state.completed_chunks)} remaining)"
            )

            completed_set = set(state.completed_chunks)

            for chunk in chunks:
                if chunk.index in completed_set:
                    continue

                chunk_label = f"[{chunk.index + 1}/{len(chunks)}]"
                chunk_lang = _resolve_chunk_language(cfg.language_mode, state.locked_language)
                temp_wav = store.temp_dir / f"chunk_{chunk.index:04d}.wav"
                temp_prefix = store.temp_dir / f"chunk_{chunk.index:04d}"

                print(
                    f"{chunk_label} Extracting {_format_duration(chunk.start_sec)} -> "
                    f"{_format_duration(chunk.end_sec)} ...",
                    flush=True,
                )
                try:
                    extract_chunk_wav(
                        input_path=chunk_source_path,
                        chunk=chunk,
                        out_wav=temp_wav,
                        ffmpeg_bin=cfg.ffmpeg_bin,
                        audio_stream_index=source_audio_index,
                        enhance_audio=cfg.enhance_audio,
                        below_normal=cfg.below_normal_priority,
                        on_proc_start=_on_start,
                        on_proc_end=_on_end,
                    )
                except EmptyAudioChunkError as exc:
                    if chunk.index == len(chunks) - 1:
                        print(
                            f"{chunk_label} Warning: final chunk has no audio ({exc}); "
                            "marking complete with 0 segments.",
                            file=sys.stderr,
                            flush=True,
                        )
                        empty_result = TranscriptionResult(
                            segments=[],
                            detected_language=None,
                            elapsed_sec=0.0,
                        )
                        store.append_chunk(state, chunk, empty_result)
                        store.cleanup_temp()
                        completed_set.add(chunk.index)
                        continue
                    raise

                print(
                    f"{chunk_label} Transcribing (lang={chunk_lang}) ...",
                    flush=True,
                )
                result = run_whisper_chunk(
                    whisper_bin=cfg.whisper_bin,
                    model_path=cfg.model_path,
                    wav_path=temp_wav,
                    chunk=chunk,
                    output_prefix=temp_prefix,
                    language=chunk_lang,
                    threads=cfg.threads,
                    beam_size=cfg.beam_size,
                    best_of=cfg.best_of,
                    max_context=cfg.max_context,
                    suppress_nst=cfg.suppress_nst,
                    prompt=cfg.prompt,
                    carry_initial_prompt=cfg.carry_initial_prompt,
                    translate=cfg.translate,
                    vad_model_path=cfg.vad_model_path,
                    below_normal=cfg.below_normal_priority,
                    on_proc_start=_on_start,
                    on_proc_end=_on_end,
                )

                store.append_chunk(state, chunk, result)
                store.cleanup_temp()
                completed_set.add(chunk.index)
                chunk_times.append(result.elapsed_sec)

                remaining = len(chunks) - len(completed_set)
                avg_time = sum(chunk_times) / len(chunk_times)
                eta_str = _format_duration(avg_time * remaining)
                lang_note = (
                    f" | lang={result.detected_language}" if result.detected_language else ""
                )
                print(
                    f"{chunk_label} Done in {_format_duration(result.elapsed_sec)} "
                    f"({len(result.segments)} segments{lang_note}) | ETA: {eta_str}",
                    flush=True,
                )
    except KeyboardInterrupt:
        terminate_process(active_proc[0])
        store.cleanup_temp()
        print(
            "\nInterrupted by user. Progress saved up to the last completed chunk.\n"
            "Re-run the same command to resume automatically.",
            file=sys.stderr,
        )
        return 130

    print("Assembling final transcript(s)...", flush=True)
    written = assemble_outputs(
        store=store,
        output_dir=cfg.output_dir,
        base_name=cfg.input_path.stem,
        formats=cfg.formats,
        timestamps_in_txt=cfg.timestamps_in_txt,
    )
    for fmt, path in written.items():
        print(f"  [{fmt}] {path}")

    if cfg.clean_work:
        store.delete_job_dir()
        print(f"Cleaned checkpoint directory: {store.job_dir}")
    elif needs_mka:
        store.delete_remux()

    return 0


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = _config_from_args(args)
        return run_pipeline(cfg)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
