# chunkscribe

**Low-RAM, CPU-only, resumable video-to-text transcription for long videos.**

`chunkscribe` transcribes multi-hour videos chunk by chunk using FFmpeg and quantized `whisper.cpp` models. Peak RAM stays under ~1.5 GB, there is no PyTorch, and it has zero pip dependencies. Progress is checkpointed after every chunk, so you can stop at any time and resume later.

See [PLAN.md](PLAN.md) for the full architecture, hardware analysis, and RAM budget, and [PLAN_MKV_WEBM.md](PLAN_MKV_WEBM.md) for the planned MKV/WebM improvements.

## Project Layout

```text
chunk-scribe/
├── chunkscribe/      # Stdlib-only Python CLI & pipeline package
├── bin/whisper/      # whisper-cli.exe + DLLs (whisper.cpp Windows x64 release; Release/ subfolder also supported)
├── models/           # ggml-small-q5_1.bin, ggml-silero-v5.1.2.bin, etc.
├── work/             # Per-video resumable checkpoints (state.json, chunks.jsonl, temp/)
├── output/           # Final transcripts (.txt, .srt, .vtt)
├── requirements.txt  # Documents the zero-pip-dependency design
└── PLAN.md           # Architecture & implementation plan
```

## Prerequisites (Windows)

1. **Python 3.11+** (`choco install python -y` or python.org)
2. **FFmpeg & FFprobe** (`choco install ffmpeg -y`)
3. **`whisper.cpp` Windows x64 binaries**: download `whisper-bin-x64.zip` from the `ggml-org/whisper.cpp` releases and extract it into `bin/whisper/`.
4. **Models**: place in `models/`:
   - `ggml-small-q5_1.bin` (default `fast` profile, ~600 MB peak RAM)
   - `ggml-silero-v5.1.2.bin` (Silero VAD for silence stripping)
   - Optional: `ggml-medium-q5_0.bin` (`balanced`) or `ggml-large-v3-turbo-q5_0.bin` (`accurate`)

## CLI Usage

Run from the repository root:

```powershell
# Default: fast profile, 10-min chunks, 2 threads, auto-lock language, .txt output
python -m chunkscribe "path\to\video.mp4"

# Export .txt, .srt, and .vtt with explicit language
python -m chunkscribe "path\to\video.mp4" --lang en --formats txt,srt,vtt

# Mixed-language video with high-accuracy model (close heavy browser tabs first)
python -m chunkscribe "path\to\video.mp4" --profile accurate --lang per-chunk --formats txt,srt

# Re-export formats from an existing checkpoint without re-running STT
python -m chunkscribe "path\to\video.mp4" --assemble-only --formats txt,srt,vtt

# Inspect audio tracks in a multi-track .mkv and transcribe a specific track
python -m chunkscribe "path\to\movie.mkv" --list-tracks
python -m chunkscribe "path\to\movie.mkv" --audio-track 1 --formats txt,srt

# All options
python -m chunkscribe --help
```

### Supported Formats & Automatic `.mka` Handling
- **Known media extensions** are validated upfront via regex (`.mp4`, `.mkv`, `.webm`, `.mov`, `.avi`, `.mka`, `.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.opus`, etc.; pass `--allow-unknown-ext` to override).
- **Direct vs. automatic `.mka` extraction:** if `ffprobe` finds the audio duration, transcription starts directly. If duration is missing (common in browser/OBS `.webm` recordings), `chunkscribe` automatically extracts a seekable `work/<job>/audio.mka` (lossless stream copy) and continues directly into transcription in the same command, then removes `audio.mka` after final assembly.

Press `Ctrl+C` at any time to stop safely. Re-running the same command resumes automatically from the last completed chunk.
