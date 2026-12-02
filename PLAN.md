# Local CPU-Only Video-to-Text Pipeline — Windows Implementation Plan

## 1. Machine & Environment Analysis

Before building, we inspected the current Windows environment to ground the architecture in actual hardware limits:

| Resource / Tool | Current State | Architectural Implication |
| :--- | :--- | :--- |
| **OS** | Windows 10 Pro (x64) | Use Windows x64 prebuilt `whisper.cpp` binaries, explicit UTF-8 I/O, and Windows process priority controls. |
| **CPU** | Intel Core i5-4310U @ 2.00 GHz (**2 physical cores / 4 logical threads**, Haswell, AVX2/FMA) | Cap `whisper.cpp` to **2 threads (`-t 2`)** by default (physical cores only) to avoid thermal throttling and keep Windows responsive. |
| **RAM** | **7.91 GB total / ~2.47 GB currently free** | Tighter than 3 GB free. **Target peak pipeline RAM ≤ 1.5 GB.** Zero-PyTorch + subprocess-per-chunk isolation is mandatory. |
| **Python** | Not installed (`python`/`python3` hit WindowsApps Store stub) | Install Python 3.11+ (e.g., via `choco install python` or python.org) and disable Store execution aliases if needed. |
| **FFmpeg** | Not installed | Install via `choco install ffmpeg` (or official Windows release build). |
| **Package Managers** | `choco` (Chocolatey) & `git` available | Can install Python and FFmpeg cleanly via Chocolatey. |
| **Workspace** | `c:\Users\Administrator\Desktop\projects` (currently empty) | Clean slate for a self-contained project layout. |

### Key Reality Check for This Hardware
* Because free RAM is **~2.5 GB**, **`ggml-small-q5_0.bin`** (~500–650 MB peak RAM) should be the **safe default model**.
* **`ggml-medium-q5_0.bin`** (~1.2–1.4 GB peak RAM) and **`ggml-large-v3-turbo-q5_0.bin`** (~1.5–1.8 GB peak RAM) should be supported as **opt-in profiles** when heavy apps/browser tabs are closed.
* On a dual-core i5-4310U, expect `small-q5_0` (greedy decoding, `-t 2`) to run roughly around **0.5×–1.5× real-time**; benchmarking one 10-minute chunk in Phase 1 will establish exact speed and RAM headroom before full implementation.

---

## 2. Refined Windows Pipeline Architecture

```text
[ Long Video (.mp4 / .mkv / .webm) ]
                 │
                 ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 0: Media Probe (ffprobe)                             │
│  • Reads total duration & audio stream info (~0 MB RAM)     │
│  • Computes deterministic chunk plan (10 min + 2.5s overlap)│
│  • Loads/creates resumable job state (state.json)           │
└─────────────────────────────────────────────────────────────┘
                 │  (Loop: 1 unfinished chunk at a time)
                 ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 1: On-Demand Audio Chunk Extractor (FFmpeg)          │
│  • Fast seek (-ss before -i) extracts ONLY the active chunk │
│  • 16 kHz, Mono, 16-bit PCM WAV (~19 MB on disk)            │
│  • Exits before STT starts (RAM spikes never stack)         │
└─────────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 2: Isolated STT Worker (whisper-cli.exe subprocess)  │
│  • Runs at BELOW_NORMAL_PRIORITY_CLASS on Windows           │
│  • Quantized GGML model (Q5_0) + Silero VAD                 │
│  • Greedy decoding (-bs 1 --best-of 1), -t 2 threads        │
│  • Emits structured JSON (-oj) for exact timestamps         │
│  • Process exits → Windows reclaims 100% of working set RAM │
└─────────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 3: Append-Only Checkpoint & Cleanup (Python stdlib)  │
│  • Adjusts segment timestamps by chunk start offset         │
│  • Appends 1 JSON record to chunks.jsonl (flush + fsync)    │
│  • Atomically updates state.json (write temp → os.replace)  │
│  • Immediately deletes temp WAV & temp whisper JSON         │
└─────────────────────────────────────────────────────────────┘
                 │  (After final chunk)
                 ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 4: Streaming Text Assembler (Python stdlib)          │
│  • Reads chunks.jsonl line-by-line (O(1) RAM)               │
│  • Deduplicates 2.5s overlap seams & collapses repetitions  │
│  • Exports UTF-8 .txt (and optional .srt / .vtt)            │
└─────────────────────────────────────────────────────────────┘
```

### Why On-Demand Chunk Extraction Beats Pre-Splitting All Chunks
Instead of splitting a 4-hour video into 24 WAV files up front (~450 MB of temp disk usage), extracting **one chunk at a time** via `ffmpeg -ss <start> -t <chunk_len> -i <video>` keeps peak temp disk usage at **~19 MB** and makes resuming instant.

---

## 3. Proposed Project Structure

```text
c:\Users\Administrator\Desktop\projects\
├── PLAN.md                     # This implementation plan
├── bin\                        # Local portable tools (gitignored)
│   └── whisper\
│       ├── whisper-cli.exe     # Prebuilt whisper.cpp Windows x64 binary + DLLs
│       └── ...
├── models\                     # Quantized GGML & VAD models (gitignored)
│   ├── ggml-small-q5_0.bin
│   ├── ggml-large-v3-turbo-q5_0.bin   # Optional high-accuracy profile
│   └── ggml-silero-v5.1.2.bin         # Silero VAD model for whisper.cpp
├── src\
│   ├── __init__.py
│   ├── cli.py                  # Entry point & CLI argument parser
│   ├── config.py               # Model profiles, defaults, Windows paths
│   ├── media.py                # ffprobe duration check & FFmpeg chunk extractor
│   ├── stt.py                  # whisper-cli.exe subprocess wrapper & JSON parser
│   ├── checkpoint.py           # Atomic state.json + append-only chunks.jsonl
│   ├── assembler.py            # Streaming JSONL reader, seam dedup, .txt/.srt/.vtt export
│   └── win_utils.py            # Windows process priority, optional sleep-inhibit (ctypes)
├── work\                       # Per-video resumable job folders (gitignored)
│   └── <video_slug>_<hash>\
│       ├── state.json
│       ├── chunks.jsonl
│       └── temp\               # Active chunk WAV/JSON only (auto-cleaned)
└── output\                     # Final transcripts (.txt, .srt, .vtt)
```

---

## 4. Phased Implementation Plan

### Phase 0: Windows Prerequisites & Tooling Setup
1. **Install Python 3.11+**: Install via `choco install python -y` (or official Windows installer with "Add to PATH"). Verify `python --version` resolves to the real binary rather than the WindowsApps stub.
2. **Install FFmpeg**: Install via `choco install ffmpeg -y`. Verify `ffmpeg -version` and `ffprobe -version`.
3. **Download `whisper.cpp` Windows x64 Release**: Grab the latest precompiled `whisper-bin-x64.zip` from `ggml-org/whisper.cpp` GitHub Releases and extract into `bin\whisper\`. Verify `whisper-cli.exe --help`.
4. **Download Models**:
   * `ggml-small-q5_0.bin` (default fast/low-RAM model)
   * `ggml-silero-v5.1.2.bin` (for `--vad` silence stripping)
   * Optional: `ggml-large-v3-turbo-q5_0.bin` (for high-accuracy multilingual / code-switching)

### Phase 1: Single-Chunk Benchmark & RAM Verification
Before writing orchestrator code, validate the exact commands on a real 10-minute clip:
1. Run FFmpeg to extract 10 minutes of 16 kHz mono 16-bit WAV.
2. Run `whisper-cli.exe` on that WAV with:
   * `-m models\ggml-small-q5_0.bin`
   * `-t 2` (2 physical cores)
   * `-bs 1 --best-of 1` (greedy decoding)
   * `--vad --vad-model models\ggml-silero-v5.1.2.bin`
   * `-oj` (JSON output)
3. Record **Peak Working Set RAM** and **Wall-Clock Time** (Real-Time Factor).
4. Optionally repeat with `large-v3-turbo-q5_0` to verify whether it stays safely below 1.8 GB on this 8 GB machine.

### Phase 2: Core Python Orchestrator (Stdlib Only)
Implement the modular Python package under `src\` with **zero third-party pip dependencies**:
1. **`config.py`**: Define model presets (`fast` = `small-q5_0`, `balanced` = `medium-q5_0`, `accurate` = `large-v3-turbo-q5_0`), default chunk length (`600s`), overlap (`2.5s`), threads (`2`), and language mode (`auto-lock` vs `per-chunk`).
2. **`media.py`**:
   * `probe_duration(video_path)` using `ffprobe -v error -show_entries format=duration -of json`.
   * `extract_chunk(video_path, start_sec, duration_sec, out_wav)` using FFmpeg fast input seeking (`-ss` before `-i`).
3. **`stt.py`**:
   * Build `whisper-cli.exe` command cleanly (no shell injection, list args).
   * Capture detected language on Chunk 1 when in `auto-lock` mode so subsequent chunks pass `-l <lang>` directly.
   * Parse the emitted `.json` file with explicit `encoding="utf-8"` into normalized `{start, end, text}` segments.
4. **`checkpoint.py`**:
   * Job ID derived from filename + file size/mtime hash so re-running the same command automatically resumes.
   * Append completed chunk record to `chunks.jsonl` with `flush()` + `os.fsync()`.
   * Atomic `state.json` updates (`state.json.tmp` → `os.replace()`).
5. **`assembler.py`**:
   * Stream `chunks.jsonl` line-by-line.
   * Deduplicate the `2.5s` boundary overlap by comparing timestamps in the overlap window and trimming repeated word sequences at chunk seams.
   * Strip common Whisper silence/repetition artifacts (e.g., identical phrases repeated 3+ times consecutively).
   * Write `.txt` (default), plus optional `--formats txt,srt,vtt`.
6. **`cli.py`**:
   * Clean CLI interface, e.g.:
     ```powershell
     python -m src.cli "path\to\video.mp4" --profile fast --lang auto-lock --formats txt,srt
     ```

### Phase 3: Windows Reliability & Usability Polish
* **UTF-8 Everywhere**: Force `encoding="utf-8"` on all file I/O and subprocess pipes (prevents Windows `cp1252` `UnicodeEncodeError` on non-Latin scripts).
* **CPU Friendliness**: Launch FFmpeg and `whisper-cli.exe` with `subprocess.BELOW_NORMAL_PRIORITY_CLASS` so the laptop remains responsive.
* **Prevent Sleep During Long Runs**: Optional `--keep-awake` flag using `ctypes.windll.kernel32.SetThreadExecutionState` (no external libraries needed), restored in a `finally` block.
* **Graceful Interruption**: Catch `KeyboardInterrupt`, terminate the active child subprocess cleanly, delete the incomplete temp WAV, and print a clear resume message.
* **Progress & ETA**: Print chunk index (`[3/18]`), elapsed time per chunk, rolling ETA, and output path.

### Phase 4: Verification & Acceptance Tests
1. **Short Smoke Test**: Run on a 2–5 minute video and verify `.txt` and `.srt` outputs.
2. **Crash/Resume Test**: Interrupt (`Ctrl+C`) mid-way through Chunk 2, re-run the exact command, and verify Chunk 1 is skipped and Chunk 2 resumes cleanly without duplicate text.
3. **Seam Overlap Test**: Confirm words spoken across a chunk boundary are neither cut off nor duplicated in the final `.txt`.
4. **Multilingual / UTF-8 Test**: Verify non-ASCII scripts render properly in `.txt` / `.srt`.
5. **Memory Stability Test**: Monitor Task Manager / PowerShell across 3+ consecutive chunks to verify RAM returns to baseline (~40–60 MB) between chunks and never exceeds 1.5–1.8 GB.

---

## 5. Risks & Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| **RAM spike > 2.2 GB on 8 GB laptop** | OS swap thrashing / freeze | Default to `small-q5_0` (~600 MB); subprocess isolation frees 100% RAM between chunks; never run FFmpeg and Whisper simultaneously. |
| **Thermal throttling on i5-4310U** | Slowdown or loud fan | Default to `-t 2` (physical cores only) + `BELOW_NORMAL_PRIORITY_CLASS`. |
| **Hallucination loops during music/silence** | Garbage repeated lines | Enable Silero VAD (`--vad`) in `whisper.cpp` + repetition filter in Stage 4 assembler. |
| **Words sliced at 10-min boundary** | Missing/garbled words | Use `2.5s` chunk overlap + timestamp/n-gram seam deduplication in Stage 4. |
| **Windows `cp1252` encoding crashes** | Crash on non-English text | Explicitly pass `encoding="utf-8"` on all file opens and subprocess streams. |
| **Sleep mode / battery loss mid-video** | Lost hours of work | Append-only `chunks.jsonl` checkpoint after every chunk + optional `SetThreadExecutionState` keep-awake. |

---

## 6. Open Decisions Before Implementation

Before moving to Phase 0/1, confirm:
1. **Primary languages** in your videos (and whether a single video switches languages mid-way or stays in one language).
2. **Desired output formats**: `.txt` only, or also `.srt` / `.vtt` subtitles?
3. **Model priority**: Start with `small-q5_0` only for speed & safety, or also download `large-v3-turbo-q5_0` for benchmarking?
