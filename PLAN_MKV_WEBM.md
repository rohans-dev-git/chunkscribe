# Plan: Full `.mkv` and `.webm` Support

## 1. Current State (What Already Works)

The pipeline does **not** filter by file extension. `probe_media()` and `extract_chunk_wav()` in `chunkscribe/media.py` pass any file straight to FFmpeg, so a "clean" `.mkv` or `.webm` (single audio track, proper duration header, seek index present) **already transcribes today**.

Your FFmpeg 9.1 (gyan.dev essentials build) can already decode the usual audio codecs in these containers: Opus, Vorbis, AAC, AC3/E-AC3, FLAC, MP3, DTS.

So the job isn't adding a decoder. It's **handling the container quirks that make MKV/WebM fail or come out wrong** where MP4 usually doesn't.

---

## 2. Gaps Specific to MKV / WebM

| # | Problem | Where it hits | Typical source | Symptom today |
|---|---------|---------------|----------------|---------------|
| G1 | **Missing duration**: `format.duration` is `N/A` | `probe_media()` | Browser/OBS/MediaRecorder `.webm`, live-stream dumps, interrupted recordings | Hard crash: `Could not determine duration ... (got None)` |
| G2 | **No Cues (seek index)**: `-ss` before `-i` can't jump | `extract_chunk_wav()` | Same as G1, plus remuxed/truncated MKV | Each chunk decodes from 0 → later chunks get very slow (chunk 18 of a 3h file re-reads ~3h) and may land at the wrong offset |
| G3 | **Multiple audio tracks** (dub languages, commentary, AD) | `extract_chunk_wav()` | Anime/movie `.mkv` releases | FFmpeg picks the track with the *most channels*, not the one you want → wrong-language transcript |
| G4 | **No way to list/choose tracks** | `cli.py` | — | You can't see or pick the track |
| G5 | **Non-zero `start_time`** (e.g. starts at 1.4s or 3600s) | timestamp offset math | OBS/stream captures, cut MKVs | `.srt`/`.vtt` drift from the video |
| G6 | **Weird channel layouts** (5.1/7.1, mono-on-one-side) | downmix `-ac 1` | Movie MKVs | Usually OK; center-channel dialog can get quieter in some 5.1 downmixes |
| G7 | **Corrupt/truncated tail** | last chunk | Interrupted recordings | FFmpeg error on the final chunk kills the run |
| G8 | **Opus decode → audio pre-roll/skip** | chunk boundaries | `.webm` (Opus) | Tiny (≤80 ms) offset at chunk starts; the 2.5s overlap absorbs it, no action needed |

---

## 3. Proposed Changes

### 3.1 `chunkscribe/media.py`: stronger probing (G1, G3, G5)
- Expand `MediaInfo` to:
  ```text
  duration_sec, start_time_sec, container (format_name),
  audio_streams: list[AudioStream(index, codec, channels, sample_rate,
                                  language, title, is_default, duration_sec)]
  seekable: bool
  ```
- Ask ffprobe for `format=duration,start_time,format_name` and per-stream `index,codec_type,codec_name,channels,sample_rate,duration,disposition:stream_tags=language,title,DURATION`.
- **Duration fallback chain** (first valid value wins):
  1. `format.duration`
  2. Selected audio stream's `duration`
  3. MKV tag `DURATION` (`HH:MM:SS.nnnnnnnnn`, which MKV muxers write per stream)
  4. **Last resort:** a fast scan with `ffprobe -select_streams a:N -show_entries packet=pts_time -read_intervals "%+#1"` from the end, or a full `ffmpeg -i ... -map 0:a:N -f null -` pass parsing the final `time=`. Slow (reads the whole file once) but light on RAM (~40–80 MB); prints a warning first.
- **Seekability check (G2):** for `matroska,webm`, run a cheap probe seek (`ffprobe -read_intervals <mid>%+1`) and time it. Slow or failed → `seekable=False`.

### 3.2 `chunkscribe/media.py`: audio track selection (G3)
- New `select_audio_stream(info, track=None, lang=None) -> AudioStream`, priority:
  1. `--audio-track N` (0-based index *among audio streams*, same as FFmpeg's `0:a:N`)
  2. `--audio-lang xx` (match the ISO-639-1/2 language tag, e.g. `en`/`eng`, `hi`/`hin`, `ja`/`jpn`)
  3. Stream flagged `disposition.default=1`
  4. First audio stream
- `extract_chunk_wav()` adds an explicit `-map 0:a:<N>` so FFmpeg stops auto-picking.
- Selected track is saved in `state.json`. Resuming with a *different* track raises an error (like a chunk-setting mismatch does now) unless `--force-restart` is passed.

### 3.3 `chunkscribe/media.py`: non-seekable WebM/MKV strategy (G2, G7)
Two modes, chosen automatically:

| Mode | When | How | Cost |
|------|------|-----|------|
| **Fast seek** (current) | `seekable=True` (normal MKV/WebM/MP4) | `-ss` before `-i`, per chunk | No extra disk |
| **One-time audio remux** | `seekable=False` *or* `--remux-audio` flag | Once per job: `ffmpeg -i in.webm -map 0:a:N -vn -c:a copy work/<job>/audio.mka` (stream copy, no re-encode, takes seconds). Then chunk from `audio.mka`, which FFmpeg *can* seek. | Temp disk ≈ size of the audio track only (~1 MB/min Opus, ~1.5 MB/min AAC). RAM ~40–80 MB |

- If `-c:a copy` fails (rare broken bitstreams), fall back to `-c:a flac`, which is lossless, still small, and always seekable.
- `audio.mka` is kept in the job folder so resumes stay fast, and deleted when `--clean-work` runs or the job finishes.
- **Tail tolerance (G7):** add `-err_detect ignore_err` plus `-fflags +discardcorrupt+genpts` to the extract command. If the **last** chunk fails or comes out empty, log a warning and mark it done with 0 segments instead of aborting the whole run.

### 3.4 Timestamp correctness (G5)
- If `start_time_sec > 0`, chunk planning stays in **0-based media time** and FFmpeg's `-ss` is given relative to that start (FFmpeg's input-seek is already start-time aware). Subtitles stay 0-based, the way players expect. Covered by a unit test with a synthetic offset.

### 3.5 Downmix quality (G6)
- Keep `-ac 1` by default (fast, fine for most content).
- Add an opt-in `--dialog-boost` flag for 5.1/7.1 sources: `-af "pan=mono|c0=0.5*FC+0.25*FL+0.25*FR"` (center-weighted), applied only when `channels >= 6`.

### 3.6 `chunkscribe/cli.py`: new flags and UX (G4)
```text
--list-tracks          Print audio tracks (index, codec, channels, language, title, default) and exit
--audio-track N        Pick audio stream N (0-based among audio streams)
--audio-lang CODE      Pick first audio stream with language tag CODE (en/eng, hi/hin, ...)
--remux-audio          Force one-time audio remux (fixes slow/broken seeking)
--dialog-boost         Center-weighted mono downmix for 5.1/7.1 audio
```
- Startup banner adds: `Container : matroska,webm | Audio: #1 opus 2ch [jpn] "Japanese" (default) | Seek: fast / remux`.
- If there's more than one audio track and the user gave neither `--audio-track` nor `--audio-lang`, print a one-line notice listing the tracks and which one was auto-selected.
- **Optional input extension guard:** warn (don't block) on unknown extensions. Known list: `.mp4 .m4v .mov .mkv .mka .webm .avi .flv .ts .wav .mp3 .m4a .flac .ogg .opus`.

### 3.7 `chunkscribe/checkpoint.py`
- `JobState` gains `audio_stream_index`, `container`, `seek_mode`, `start_time_sec`.
- Compatibility check also compares `audio_stream_index`.
- `cleanup_temp()` leaves `audio.mka` alone. A new `delete_remux()` removes it on finish or `--clean-work`.

### 3.8 Docs
- `README.md`: add a "MKV / WebM tips" section (multi-track example, `--list-tracks`, `--remux-audio`).
- `PLAN.md`: link to this plan from Stage 0/1.

---

## 4. Files Touched

| File | Change |
|------|--------|
| `chunkscribe/media.py` | `AudioStream` dataclass, richer `probe_media()`, duration fallback chain, seekability probe, `select_audio_stream()`, `remux_audio_track()`, `-map` and error-tolerant flags in `extract_chunk_wav()`, optional dialog-boost filter |
| `chunkscribe/cli.py` | New flags, `--list-tracks` early exit, banner info, remux step before the chunk loop, last-chunk tolerance |
| `chunkscribe/checkpoint.py` | New `JobState` fields, compatibility check, remux file lifecycle |
| `chunkscribe/config.py` | New `PipelineConfig` fields (`audio_track`, `audio_lang`, `force_remux`, `dialog_boost`), `KNOWN_MEDIA_EXTENSIONS` |
| `README.md` | MKV/WebM usage section |
| `tests/` *(new, stdlib `unittest`)* | Pure-logic tests that need no FFmpeg: duration-tag parsing, track selection priority, chunk plan with `start_time`, last-chunk tolerance |

No new pip dependencies. Still stdlib-only.

---

## 5. Verification Plan (after you approve, run manually)

Generate test files locally with FFmpeg (no downloads needed):

| Test | How to create | Expected |
|------|---------------|----------|
| T1 clean MKV | `ffmpeg -f lavfi -i sine=d=1500 -c:a aac t1.mkv` | Fast-seek mode, 3 chunks |
| T2 multi-track MKV | 2 audio tracks tagged `eng`/`jpn`, `jpn` default | `--list-tracks` shows both; default picks `jpn`; `--audio-lang en` picks track 0 |
| T3 WebM without duration | Opus `.webm` muxed with `-live 1` / piped output (no Cues, no duration) | Duration fallback works; auto-switches to remux mode |
| T4 non-zero start | `-output_ts_offset 30` | SRT timestamps start near 0, not 30s |
| T5 truncated tail | Cut the last ~100 KB off a file | Run completes; warning on last chunk |
| T6 real-world | One of your own `.mkv` / `.webm` videos | Transcript quality and RAM peak below 1.5 GB (Task Manager) |
| T7 resume | `Ctrl+C` during chunk 2 of T3, re-run | Reuses `audio.mka`, resumes at chunk 2 |

---

## 6. Open Questions

1. **Multi-track default:** when an MKV has several audio tracks and you don't pass a flag, should it (a) auto-pick the *default-flagged* track (proposed), or (b) stop and ask you to choose with `--audio-track`?
2. **Remux temp file:** OK to keep `work/<job>/audio.mka` (audio-only, ~60–90 MB for 1 hour) until the job finishes, so resumes stay fast?
3. **`--dialog-boost`:** include now, or skip to keep scope small?
4. **Tests folder:** want the stdlib `unittest` tests added, or code only for now?
