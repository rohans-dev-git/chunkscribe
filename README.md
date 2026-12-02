# Local CPU-Only Video-to-Text Pipeline (Windows)

A lightweight, disk-backed, zero-PyTorch video transcription CLI built for low-RAM, CPU-only Windows machines (~2.5–3 GB free RAM).

See [PLAN.md](PLAN.md) for the full architecture, hardware analysis, and RAM budget.

## Project Layout

```text
├── bin/whisper/      # Place whisper-cli.exe (+ DLLs from whisper.cpp Windows x64 release)
├── models/           # Place ggml-small-q5_0.bin, ggml-silero-v5.1.2.bin, etc.
├── src/              # Stdlib-only Python CLI & pipeline modules
├── work/             # Per-video resumable checkpoints (state.json, chunks.jsonl, temp/)
├── output/           # Final transcripts (.txt, .srt, .vtt)
├── requirements.txt  # Documents zero-pip-dependency design
└── PLAN.md           # Architecture & implementation plan
```

## Prerequisites (Windows)

1. **Python 3.11+** (`choco install python -y` or python.org)
2. **FFmpeg & FFprobe** (`choco install ffmpeg -y`)
3. **`whisper.cpp` Windows x64 binaries**: download `whisper-bin-x64.zip` from `ggml-org/whisper.cpp` releases and extract into `bin/whisper/`.
4. **Models**: place in `models/`:
   - `ggml-small-q5_0.bin` (default `fast` profile, ~600 MB peak RAM)
   - `ggml-silero-v5.1.2.bin` (Silero VAD for silence stripping)
   - Optional: `ggml-medium-q5_0.bin` (`balanced`) or `ggml-large-v3-turbo-q5_0.bin` (`accurate`)

## CLI Usage

```powershell
# Default: fast profile (small-q5_0), 10-min chunks, 2 threads, auto-lock language, .txt output
python -m src "path\to\video.mp4"

# Export .txt, .srt, and .vtt with explicit language
python -m src "path\to\video.mp4" --lang en --formats txt,srt,vtt

# Mixed-language video with high-accuracy model (close heavy browser tabs first)
python -m src "path\to\video.mp4" --profile accurate --lang per-chunk --formats txt,srt

# Re-export formats from an existing checkpoint without re-running STT
python -m src "path\to\video.mp4" --assemble-only --formats txt,srt,vtt
```

Press `Ctrl+C` at any time to stop safely; re-running the same command resumes automatically from the last completed chunk.
