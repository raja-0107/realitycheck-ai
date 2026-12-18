"""Centralized configuration for REALITYCHECK AI backend services."""

from __future__ import annotations

import os
import secrets
import sys
from dataclasses import dataclass, field
from pathlib import Path


def _resolve_project_root() -> Path:
    """Resolve the repository root directory from this module's location."""
    return Path(__file__).resolve().parents[3]


_ENV_PLACEHOLDERS = {
    "",
    "MY_GROQ_API_KEY",
    "your_actual_groq_api_key",
    "your_groq_api_key",
    "<YOUR_GROQ_API_KEY>",
    "MY_GEMINI_API_KEY",
    "your_actual_gemini_api_key",
    "your_gemini_api_key",
    "your_api_key_here",
    "paste_your_gemini_api_key_here",
    "paste_your_groq_api_key_here",
    "REPLACE_ME",
    "YOUR_API_KEY",
    "<YOUR_GEMINI_API_KEY>",
}


def _strip_quotes(val: str) -> str:
    cleaned = val.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        return cleaned[1:-1].strip()
    return cleaned


def _read_env_candidates() -> dict[str, str]:
    """Read key=value entries from .env/.env.local and backend/.env/.env.local (UTF-8 BOM safe)."""
    root = _resolve_project_root()
    merged: dict[str, str] = {}
    for env_path in (
        root / ".env",
        root / ".env.local",
        root / "backend" / ".env",
        root / "backend" / ".env.local",
    ):
        if not env_path.is_file():
            continue
        try:
            lines = env_path.read_text(encoding="utf-8-sig").splitlines()
        except OSError:
            continue
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            key, val = line.split("=", 1)
            key = key.strip().lstrip("\ufeff")
            val = _strip_quotes(val)
            if not key or not val or val in _ENV_PLACEHOLDERS:
                continue
            merged[key] = val
    return merged


def _load_env_files() -> None:
    """Populate os.environ from .env files without overriding real runtime values."""
    for key, val in _read_env_candidates().items():
        existing = _strip_quotes(os.environ.get(key, ""))
        if not existing or existing in _ENV_PLACEHOLDERS:
            os.environ[key] = val


_load_env_files()


def _resolve_path(env_var: str, default_relative: str, root: Path) -> Path:
    """Resolve an environment-configured path relative to project root when needed."""
    raw = os.getenv(env_var, default_relative).strip()
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else (root / candidate).resolve()


@dataclass(frozen=True)
class Settings:
    """Immutable application settings loaded from environment with safe defaults."""

    project_name: str = "REALITYCHECK AI"
    project_tagline: str = "Analyse. Investigate. Verify."
    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    api_host: str = field(default_factory=lambda: os.getenv("API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: int(os.getenv("API_PORT", "8001")))

    project_root: Path = field(default_factory=_resolve_project_root)
    trained_models_dir: Path = field(init=False)
    efficientnet_dir: Path = field(init=False)
    manipulation_dir: Path = field(init=False)
    unet_dir: Path = field(init=False)
    audio_detector_dir: Path = field(init=False)
    speech_detector_dir: Path = field(init=False)
    reports_dir: Path = field(init=False)
    artifacts_dir: Path = field(init=False)
    temp_dir: Path = field(init=False)
    database_path: Path = field(init=False)

    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            origin.strip()
            for origin in os.getenv(
                "CORS_ORIGINS",
                "http://localhost:3000,http://127.0.0.1:3000",
            ).split(",")
            if origin.strip()
        )
    )

    allowed_image_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
    allowed_image_formats: tuple[str, ...] = ("JPEG", "PNG", "WEBP")
    allowed_video_extensions: tuple[str, ...] = (".mp4", ".avi", ".mov")
    allowed_audio_extensions: tuple[str, ...] = (".mp3", ".wav", ".m4a", ".flac", ".ogg")
    allowed_attribution_video_extensions: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv", ".webm")
    allowed_attribution_audio_extensions: tuple[str, ...] = (".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg")

    max_image_size_bytes: int = field(
        default_factory=lambda: int(os.getenv("MAX_IMAGE_SIZE_MB", "20")) * 1024 * 1024
    )
    max_video_size_bytes: int = field(
        default_factory=lambda: int(os.getenv("MAX_VIDEO_SIZE_MB", "150")) * 1024 * 1024
    )
    max_audio_size_bytes: int = field(
        default_factory=lambda: int(os.getenv("MAX_AUDIO_SIZE_MB", "50")) * 1024 * 1024
    )
    max_image_pixels: int = 40_000_000
    min_image_dimension: int = 16

    audio_analysis_sample_rate: int = 16_000
    audio_max_duration_seconds: float = field(
        default_factory=lambda: float(os.getenv("AUDIO_MAX_DURATION_SEC", "300"))
    )
    audio_segment_seconds: float = field(
        default_factory=lambda: float(os.getenv("AUDIO_SEGMENT_SECONDS", "2.0"))
    )

    max_concurrent_video_jobs: int = field(
        default_factory=lambda: int(os.getenv("MAX_CONCURRENT_VIDEO_JOBS", "1"))
    )
    default_video_sample_interval_sec: float = field(
        default_factory=lambda: float(
            os.getenv("DEFAULT_VIDEO_SAMPLE_INTERVAL_SEC", "1.0")
        )
    )
    groq_model: str = field(
        default_factory=lambda: (
            os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b"
        )
    )
    groq_timeout_ms: int = field(
        default_factory=lambda: int(os.getenv("GROQ_TIMEOUT_MS", "25000"))
    )
    gemini_model: str = field(
        default_factory=lambda: (
            os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
        )
    )
    gemini_timeout_ms: int = field(
        default_factory=lambda: int(os.getenv("GEMINI_TIMEOUT_MS", "25000"))
    )
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = field(
        default_factory=lambda: int(os.getenv("JWT_EXPIRE_MINUTES", "1440"))
    )

    def __post_init__(self) -> None:
        root = self.project_root
        models_dir = _resolve_path("TRAINED_MODELS_DIR", "trained_models", root)
        object.__setattr__(self, "trained_models_dir", models_dir)
        object.__setattr__(self, "efficientnet_dir", models_dir / "efficientnet")
        object.__setattr__(
            self, "manipulation_dir", models_dir / "manipulation_classifier"
        )
        object.__setattr__(self, "unet_dir", models_dir / "unet")
        object.__setattr__(self, "audio_detector_dir", models_dir / "audio_detector")
        object.__setattr__(self, "speech_detector_dir", models_dir / "speech_detector")
        object.__setattr__(
            self, "reports_dir", _resolve_path("REPORTS_DIR", "reports", root)
        )
        object.__setattr__(
            self, "artifacts_dir", _resolve_path("ARTIFACTS_DIR", "backend/data/artifacts", root)
        )
        object.__setattr__(
            self, "temp_dir", _resolve_path("TEMP_DIR", "backend/tmp", root)
        )
        object.__setattr__(
            self,
            "database_path",
            _resolve_path("DATABASE_PATH", "backend/data/realitycheck.db", root),
        )


_PROCESS_JWT_SECRET: str = secrets.token_urlsafe(48)


def get_jwt_secret_key() -> str:
    """Read JWT_SECRET_KEY from environment, falling back to an in-process random secret."""
    configured = os.getenv("JWT_SECRET_KEY", "").strip()
    return configured or _PROCESS_JWT_SECRET


def _is_running_under_pytest() -> bool:
    return "PYTEST_CURRENT_TEST" in os.environ or "pytest" in sys.modules


def get_groq_api_key() -> str:
    """Read GROQ_API_KEY from server environment (or latest .env outside tests), ignoring placeholders."""
    raw = _strip_quotes(os.getenv("GROQ_API_KEY", ""))
    if raw and raw not in _ENV_PLACEHOLDERS:
        return raw

    if not _is_running_under_pytest():
        _load_env_files()
        reloaded = _strip_quotes(os.getenv("GROQ_API_KEY", ""))
        if reloaded and reloaded not in _ENV_PLACEHOLDERS:
            return reloaded

    return ""


def get_groq_model() -> str:
    """Read GROQ_MODEL from server environment (or latest .env outside tests), defaulting to openai/gpt-oss-120b."""
    if not _is_running_under_pytest():
        env_model = _read_env_candidates().get("GROQ_MODEL", "").strip()
        runtime_model = _strip_quotes(os.getenv("GROQ_MODEL", ""))
        if env_model and (not runtime_model or runtime_model == "openai/gpt-oss-120b"):
            return env_model
    configured = _strip_quotes(os.getenv("GROQ_MODEL", ""))
    return configured or settings.groq_model or "openai/gpt-oss-120b"


def get_groq_timeout_ms() -> int:
    """Read GROQ_TIMEOUT_MS from environment, falling back to settings.groq_timeout_ms."""
    raw = _strip_quotes(os.getenv("GROQ_TIMEOUT_MS", ""))
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return settings.groq_timeout_ms


def get_gemini_api_key() -> str:
    """Read GEMINI_API_KEY from server environment (or latest .env outside tests), ignoring placeholders."""
    raw = _strip_quotes(os.getenv("GEMINI_API_KEY", ""))
    if raw and raw not in _ENV_PLACEHOLDERS:
        return raw

    if not _is_running_under_pytest():
        _load_env_files()
        reloaded = _strip_quotes(os.getenv("GEMINI_API_KEY", ""))
        if reloaded and reloaded not in _ENV_PLACEHOLDERS:
            return reloaded

    return ""


def get_gemini_model() -> str:
    """Read GEMINI_MODEL from server environment (or latest .env outside tests), defaulting to gemini-4-hydrogen."""
    if not _is_running_under_pytest():
        env_model = _read_env_candidates().get("GEMINI_MODEL", "").strip()
        runtime_model = _strip_quotes(os.getenv("GEMINI_MODEL", ""))
        if env_model and (not runtime_model or runtime_model == "gemini-4-hydrogen"):
            return env_model
    configured = _strip_quotes(os.getenv("GEMINI_MODEL", ""))
    return configured or settings.gemini_model or "gemini-4-hydrogen"


settings = Settings()
