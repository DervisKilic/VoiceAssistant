"""
Central runtime configuration for the Voice project.

The rest of the codebase imports simple module-level constants from here, so
this module keeps those names stable while grouping the actual configuration by
concern.
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
VOICE_ASSETS_DIR = ASSETS_DIR / "voices"
LEXICON_DIR = ASSETS_DIR / "lexicons"
MODEL_DIR = ASSETS_DIR / "models"
STATE_DIR = ASSETS_DIR / "state"
VENDOR_DIR = ASSETS_DIR / "vendor"
DOWNLOADS_DIR = Path.home() / "Downloads"
_REAL_ENV_KEYS = set(os.environ.keys())


def _load_dotenv_file(path: Path) -> None:
    if not path.exists() or not path.is_file():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue

        name, value = line.split("=", 1)
        name = name.strip()
        if not name or name in _REAL_ENV_KEYS:
            continue

        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        os.environ[name] = value


_load_dotenv_file(PROJECT_ROOT / ".env")
_load_dotenv_file(PROJECT_ROOT / ".env.local")


def _env(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    if value is None:
        return default
    stripped = value.strip()
    return stripped if stripped else default


def _env_as_int(name: str, default: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_as_float(name: str, default: float) -> float:
    raw = _env(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_as_bool(name: str, default: bool) -> bool:
    raw = _env(name)
    if not raw:
        return default
    lowered = raw.lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    return default


def _env_as_path(name: str) -> Path | None:
    raw = _env(name)
    if not raw:
        return None
    return Path(raw).expanduser()


def _env_as_device(name: str) -> int | str | None:
    raw = _env(name)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return raw


def _resolve_existing_path(*candidates: Path) -> Path:
    for candidate in candidates:
        expanded = candidate.expanduser()
        if expanded.exists():
            return expanded.resolve()
    return candidates[0].expanduser()


def _voice_candidates(*filenames: str) -> tuple[Path, ...]:
    candidates = [VOICE_ASSETS_DIR / filename for filename in filenames]
    candidates.extend(DOWNLOADS_DIR / filename for filename in filenames)
    return tuple(candidates)


# Audio recognition and command timing
SAMPLE_RATE = 16_000
BLOCK_SIZE = 4_000
COMMAND_TIMEOUT_SECONDS = 15.0
INPUT_DEVICE = _env_as_device("INPUT_DEVICE")
OUTPUT_DEVICE = None

WAKE_WORD_DEFAULT = "hej bamse"
DEFAULT_LOCATION = "Göteborg"

WAKE_WORD_THRESHOLD = _env_as_int("WAKE_WORD_THRESHOLD", 70)
COMMAND_THRESHOLD = 68
WAKE_DUCK_RMS_THRESHOLD = _env_as_int("WAKE_DUCK_RMS_THRESHOLD", 450)
WAKE_DUCK_DURATION_SECONDS = _env_as_float("WAKE_DUCK_DURATION_SECONDS", 4.0)
WAKE_DUCK_COOLDOWN_SECONDS = _env_as_float("WAKE_DUCK_COOLDOWN_SECONDS", 2.5)
WAKE_INFERENCE_COOLDOWN_SECONDS = _env_as_float("WAKE_INFERENCE_COOLDOWN_SECONDS", 1.5)
WAKE_MIN_SECONDS = _env_as_float("WAKE_MIN_SECONDS", 2.0)
WAKE_MAX_SECONDS = _env_as_float("WAKE_MAX_SECONDS", 6.0)
WAKE_RMS_THRESHOLD = _env_as_int("WAKE_RMS_THRESHOLD", 250)
COMMAND_RMS_THRESHOLD = _env_as_int("COMMAND_RMS_THRESHOLD", 200)
COMMAND_SILENCE_SECONDS = _env_as_float("COMMAND_SILENCE_SECONDS", 1.2)
COMMAND_MIN_SECONDS = _env_as_float("COMMAND_MIN_SECONDS", 1.4)
COMMAND_MAX_SECONDS = _env_as_float("COMMAND_MAX_SECONDS", 10.0)
WHISPER_MODEL_ID = _env("WHISPER_MODEL_ID", "KBLab/kb-whisper-medium")
WHISPER_BEAM_SIZE = max(1, _env_as_int("WHISPER_BEAM_SIZE", 1))

# LLM intent routing / fallback chat (Ollama)
INTENT_ROUTER_ENABLED = _env_as_bool("INTENT_ROUTER_ENABLED", True)
INTENT_CONFIDENCE_THRESHOLD = min(
    1.0, max(0.0, _env_as_float("INTENT_CONFIDENCE_THRESHOLD", 0.75))
)
OLLAMA_BASE_URL = _env("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_INTENT_MODEL = _env("OLLAMA_INTENT_MODEL", "qwen3:4b")
OLLAMA_FALLBACK_MODEL = _env("OLLAMA_FALLBACK_MODEL", OLLAMA_INTENT_MODEL)
OLLAMA_REQUEST_TIMEOUT_SECONDS = max(
    2.0, _env_as_float("OLLAMA_REQUEST_TIMEOUT_SECONDS", 20.0)
)
OLLAMA_INTENT_TIMEOUT_SECONDS = max(
    2.0, _env_as_float("OLLAMA_INTENT_TIMEOUT_SECONDS", 12.0)
)
OLLAMA_FALLBACK_TIMEOUT_SECONDS = max(
    2.0, _env_as_float("OLLAMA_FALLBACK_TIMEOUT_SECONDS", 45.0)
)

# Voice / TTS
VOICE_MODEL_PATH = _env_as_path("VOICE_MODEL_PATH") or _resolve_existing_path(
    *_voice_candidates(
        "bamse.onnx",
        "dervis.onnx",
        "sv_SE-lisa-medium.onnx",
        "sv_SE-alma-medium.onnx",
    ),
)
VOICE_CONFIG_PATH = _env_as_path("VOICE_CONFIG_PATH") or _resolve_existing_path(
    *_voice_candidates(
        "bamse.onnx.json",
        "dervis.onnx.json",
        "sv_SE-lisa-medium.onnx.json",
        "sv_SE-alma-medium.onnx.json",
    ),
)

# Spotify
SPOTIFY_CLIENT_ID = _env("SPOTIFY_CLIENT_ID")
SPOTIFY_CLIENT_SECRET = _env("SPOTIFY_CLIENT_SECRET")
SPOTIFY_REFRESH_TOKEN = _env("SPOTIFY_REFRESH_TOKEN")
SPOTIFY_DEVICE_ID = _env("SPOTIFY_DEVICE_ID")
SPOTIFY_MARKET = _env("SPOTIFY_MARKET", "SE")

# Västtrafik
VASTTRAFIK_CLIENT_ID = _env("VASTTRAFIK_CLIENT_ID")
VASTTRAFIK_CLIENT_SECRET = _env("VASTTRAFIK_CLIENT_SECRET")
VASTTRAFIK_DEVICE_ID = _env("VASTTRAFIK_DEVICE_ID", "voice")
VASTTRAFIK_DEFAULT_ORIGIN = _env("VASTTRAFIK_DEFAULT_ORIGIN", "Brunnsparken, Göteborg")
VASTTRAFIK_BASE_URL = _env("VASTTRAFIK_BASE_URL", "https://ext-api.vasttrafik.se").rstrip("/")
VASTTRAFIK_USE_CURRENT_LOCATION = _env_as_bool("VASTTRAFIK_USE_CURRENT_LOCATION", True)
VASTTRAFIK_CURRENT_LOCATION_URL = _env(
    "VASTTRAFIK_CURRENT_LOCATION_URL", "https://ipapi.co/json/"
).rstrip("/")
VASTTRAFIK_LOCATION_CACHE_SECONDS = max(
    30.0, _env_as_float("VASTTRAFIK_LOCATION_CACHE_SECONDS", 300.0)
)
VASTTRAFIK_CURRENT_LAT = _env("VASTTRAFIK_CURRENT_LAT")
VASTTRAFIK_CURRENT_LON = _env("VASTTRAFIK_CURRENT_LON")
