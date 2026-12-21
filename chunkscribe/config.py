"""Configuration dataclasses, model profiles, and path resolution."""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN_DIR = PROJECT_ROOT / "bin" / "whisper"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_WORK_DIR = PROJECT_ROOT / "work"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"

DEFAULT_VAD_MODEL_FILENAME = "ggml-silero-v5.1.2.bin"

SCRIPT_STYLE_PROMPTS: dict[str, str] = {
    "auto": "",
    "devanagari": "नमस्ते, आज हम इस विषय पर विस्तार से बात करेंगे।",
    "hinglish": "नमस्ते, आज के session में हम practical steps और breathing techniques के बारे में बात करेंगे।",
    "romanized": "Namaste, aaj ke session mein hum is topic ke baare mein baat karenge.",
}
SUPPORTED_FORMATS = ("txt", "srt", "vtt")

KNOWN_VIDEO_EXTENSIONS = (
    "mp4",
    "m4v",
    "mov",
    "mkv",
    "webm",
    "avi",
    "flv",
    "wmv",
    "ts",
    "m2ts",
    "mpeg",
    "mpg",
    "3gp",
    "ogv",
)
KNOWN_AUDIO_EXTENSIONS = (
    "mka",
    "wav",
    "mp3",
    "m4a",
    "flac",
    "ogg",
    "opus",
    "aac",
    "wma",
    "amr",
    "aiff",
)
KNOWN_MEDIA_EXTENSIONS = KNOWN_VIDEO_EXTENSIONS + KNOWN_AUDIO_EXTENSIONS
KNOWN_MEDIA_EXT_RE = re.compile(
    r"\.(" + "|".join(KNOWN_MEDIA_EXTENSIONS) + r")$",
    re.IGNORECASE,
)


def is_known_media_file(path: Path) -> bool:
    """Return True if the filename ends with a known video or audio extension."""
    return bool(KNOWN_MEDIA_EXT_RE.search(path.name))


@dataclass(frozen=True)
class ModelProfile:
    """Describes a quantized GGML Whisper model profile."""

    name: str
    filename: str
    estimated_ram_mb: int
    description: str


MODEL_PROFILES: dict[str, ModelProfile] = {
    "fast": ModelProfile(
        name="fast",
        filename="ggml-small-q5_1.bin",
        estimated_ram_mb=600,
        description="Safe default for ~2.5 GB free RAM; fastest on dual-core CPU.",
    ),
    "balanced": ModelProfile(
        name="balanced",
        filename="ggml-medium-q5_0.bin",
        estimated_ram_mb=1300,
        description="Stronger multilingual accuracy; close heavy apps first.",
    ),
    "accurate": ModelProfile(
        name="accurate",
        filename="ggml-large-v3-turbo-q5_0.bin",
        estimated_ram_mb=1600,
        description="Best multilingual & code-switching accuracy; tight on 8 GB RAM.",
    ),
}


@dataclass
class PipelineConfig:
    """Runtime configuration for a single transcription job."""

    input_path: Path
    output_dir: Path
    work_dir: Path
    whisper_bin: Path
    model_path: Path
    vad_model_path: Path | None
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    chunk_duration_sec: float = 600.0
    overlap_sec: float = 2.5
    threads: int = 2
    beam_size: int = 3
    best_of: int = 1
    max_context: int = 0
    suppress_nst: bool = True
    prompt: str | None = None
    carry_initial_prompt: bool = True
    translate: bool = False
    enhance_audio: bool = False
    language_mode: str = "auto-lock"
    formats: tuple[str, ...] = ("txt",)
    timestamps_in_txt: bool = False
    keep_awake: bool = True
    below_normal_priority: bool = True
    force_restart: bool = False
    clean_work: bool = False
    assemble_only: bool = False
    audio_track: int | None = None
    force_remux: bool = False
    allow_unknown_ext: bool = False
    list_tracks: bool = False


def resolve_whisper_bin(explicit_path: str | None = None) -> Path:
    """Resolve whisper-cli.exe from an explicit path, local bin/, or PATH."""
    if explicit_path:
        return Path(explicit_path).expanduser().resolve()

    local_candidates = (
        DEFAULT_BIN_DIR / "whisper-cli.exe",
        DEFAULT_BIN_DIR / "Release" / "whisper-cli.exe",
        DEFAULT_BIN_DIR / "main.exe",
        DEFAULT_BIN_DIR / "Release" / "main.exe",
        DEFAULT_BIN_DIR / "whisper-cli",
    )
    for candidate in local_candidates:
        if candidate.is_file():
            return candidate

    for name in ("whisper-cli.exe", "whisper-cli"):
        found = shutil.which(name)
        if found:
            return Path(found)

    return DEFAULT_BIN_DIR / "whisper-cli.exe"


def resolve_model_path(
    profile: str = "fast",
    explicit_path: str | None = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> Path:
    """Resolve the GGML model path from an explicit path or named profile."""
    if explicit_path:
        return Path(explicit_path).expanduser().resolve()

    if profile not in MODEL_PROFILES:
        valid = ", ".join(MODEL_PROFILES)
        raise ValueError(f"Unknown model profile '{profile}'. Choose from: {valid}")

    return models_dir / MODEL_PROFILES[profile].filename


def resolve_vad_model_path(
    explicit_path: str | None = None,
    disable_vad: bool = False,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> Path | None:
    """Resolve the Silero VAD GGML model path, or None if disabled/unavailable."""
    if disable_vad:
        return None
    if explicit_path:
        return Path(explicit_path).expanduser().resolve()
    default_path = models_dir / DEFAULT_VAD_MODEL_FILENAME
    return default_path if default_path.is_file() else None
