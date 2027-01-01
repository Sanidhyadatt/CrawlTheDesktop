"""Configuration management combining YAML, Pydantic v2 validation, and .env overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, Field

ENV_PREFIX = "SPIDY_"


class AppConfig(BaseModel):
    """General application settings."""

    name: str = "spidy"
    environment: Literal["development", "testing", "production"] = "development"
    debug: bool = False


class PrivacyConfig(BaseModel):
    """Privacy & local-first guardrails."""

    local_only: bool = True
    allow_external_calls: bool = False


class LoggingConfig(BaseModel):
    """Loguru logging configuration."""

    level: Literal["TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_dir: str = "logs"
    file_enabled: bool = False
    rotation: str = "10 MB"
    retention: str = "7 days"
    serialize: bool = False


class DeviceConfig(BaseModel):
    """Hardware acceleration preferences."""

    prefer_gpu: bool = True
    force_cpu: bool = False


class LLMConfig(BaseModel):
    """Multi-LLM provider configuration (Gemini primary + local Ollama fallback)."""

    provider: str = "ollama"
    provider_order: list[str] = Field(
        default_factory=lambda: ["gemini_helium", "gemini_flash_lite", "ollama"]
    )
    gemini_models: list[str] = Field(
        default_factory=lambda: ["gemini-helium", "gemini-3.5-flash-lite"]
    )
    gemini_api_key: str = ""
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2:3b"
    timeout_seconds: float = Field(default=30.0, gt=0)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    num_ctx: int = Field(default=2048, ge=128)
    num_gpu: int = Field(default=0, ge=0)


def default_app_data_dir() -> Path:
    """Resolve the default local Spidy data directory (%APPDATA%\\Spidy on Windows)."""
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "Spidy"
    return Path.home() / ".local" / "share" / "spidy"


def default_models_dir() -> Path:
    """Resolve the default local model cache directory (%APPDATA%\\Spidy\\models on Windows)."""
    return default_app_data_dir() / "models"


class VoiceConfig(BaseModel):
    """Local offline voice pipeline configuration (wake word, STT, TTS)."""

    enabled: bool = False
    input_device: int | str | None = None
    wake_sensitivity: float = Field(default=0.5, ge=0.0, le=1.0)
    vad_rms_threshold: float = Field(default=0.008, ge=0.0, le=1.0)
    allow_interruptions: bool = True
    stt_model: str = "base.en"
    tts_voice: str = "en_US-lessac-high"
    models_dir: str = ""
    sample_rate: int = Field(default=16000, gt=0)
    ptt_max_seconds: float = Field(default=8.0, gt=0.0)
    ptt_silence_seconds: float = Field(default=1.2, gt=0.0)

    def resolved_models_dir(self) -> Path:
        if self.models_dir.strip():
            return Path(self.models_dir).expanduser()
        return default_models_dir()


class ObserversConfig(BaseModel):
    """Desktop context observers configuration (M2)."""

    enabled: bool = True
    poll_interval_seconds: float = Field(default=5.0, gt=0.1)
    top_process_count: int = Field(default=5, ge=1, le=50)


class MemoryConfig(BaseModel):
    """3-Tier Memory Engine configuration (M8)."""

    enabled: bool = True
    db_path: str = ""
    chroma_dir: str = ""
    working_max_items: int = Field(default=20, ge=1)
    semantic_enabled: bool = True
    embedding_model: str = "all-MiniLM-L6-v2"
    recall_top_k: int = Field(default=5, ge=1, le=20)

    def resolved_db_path(self) -> Path:
        if self.db_path.strip():
            return Path(self.db_path).expanduser()
        return default_app_data_dir() / "spidy_memory.db"

    def resolved_chroma_dir(self) -> Path:
        if self.chroma_dir.strip():
            return Path(self.chroma_dir).expanduser()
        return default_app_data_dir() / "chroma_memory"


class VisionConfig(BaseModel):
    """Screen capture and OCR configuration (M9)."""

    enabled: bool = True
    mode: Literal["auto", "gemini", "local"] = "auto"
    live_screen_enabled: bool = False
    sensitive_window_keywords: list[str] = Field(
        default_factory=lambda: [
            "password",
            "bitwarden",
            "1password",
            "bank",
            "incognito",
            "private",
            ".env",
        ]
    )
    gemini_max_width: int = Field(default=1280, ge=320)
    ocr_languages: list[str] = Field(default_factory=lambda: ["en"])
    max_ocr_chars: int = Field(default=2000, ge=100)


class SpidyConfig(BaseModel):
    """Root validated configuration schema for Spidy."""

    app: AppConfig = Field(default_factory=AppConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    device: DeviceConfig = Field(default_factory=DeviceConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    observers: ObserversConfig = Field(default_factory=ObserversConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dictionary into a copy of base."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


DIRECT_ENV_ALIASES: dict[str, tuple[str, str]] = {
    "OLLAMA_BASE_URL": ("llm", "ollama_base_url"),
    "OLLAMA_MODEL": ("llm", "ollama_model"),
    "GEMINI_API_KEY": ("llm", "gemini_api_key"),
}


def _parse_env_overrides(env_map: dict[str, str | None], prefix: str = ENV_PREFIX) -> dict[str, Any]:
    """Convert SPIDY_SECTION__KEY and standard OLLAMA_* pairs into nested dictionaries."""
    nested: dict[str, Any] = {}

    # Apply direct standard aliases first (e.g. OLLAMA_BASE_URL, OLLAMA_MODEL)
    for env_key, (section, field_name) in DIRECT_ENV_ALIASES.items():
        val = env_map.get(env_key)
        if val is not None and val != "":
            nested.setdefault(section, {})[field_name] = val

    # Apply SPIDY_-prefixed overrides (take precedence over aliases)
    for raw_key, raw_value in env_map.items():
        if raw_value is None or not raw_key.startswith(prefix):
            continue
        trimmed = raw_key[len(prefix) :]
        parts = [p.lower() for p in trimmed.split("__") if p]
        if not parts:
            continue
        cursor = nested
        for part in parts[:-1]:
            existing = cursor.get(part)
            if not isinstance(existing, dict):
                existing = {}
                cursor[part] = existing
            cursor = existing
        cursor[parts[-1]] = raw_value
    return nested


class ConfigManager:
    """Loads, merges, and validates Spidy configuration.

    Precedence (highest to lowest):
    1. Process environment variables (`SPIDY_<SECTION>__<KEY>`)
    2. `.env` file values (`SPIDY_<SECTION>__<KEY>`)
    3. YAML configuration file (`config/spidy_config.yaml`)
    4. Pydantic model defaults
    """

    def __init__(
        self,
        config_path: Path | str = Path("config/spidy_config.yaml"),
        env_path: Path | str | None = Path(".env"),
        *,
        strict: bool = False,
        use_os_environ: bool = True,
    ) -> None:
        self._config_path = Path(config_path)
        self._env_path = Path(env_path) if env_path is not None else None
        self._strict = strict
        self._use_os_environ = use_os_environ
        self._config: SpidyConfig | None = None

    @property
    def config_path(self) -> Path:
        return self._config_path

    @property
    def config(self) -> SpidyConfig:
        if self._config is None:
            return self.load()
        return self._config

    def load(self) -> SpidyConfig:
        """Load YAML + .env + environment overrides and validate via Pydantic."""
        data: dict[str, Any] = {}

        if self._config_path.exists():
            raw_yaml = yaml.safe_load(self._config_path.read_text(encoding="utf-8"))
            if raw_yaml is not None:
                if not isinstance(raw_yaml, dict):
                    raise ValueError(f"YAML config at {self._config_path} must be a mapping")
                data = _deep_merge(data, raw_yaml)
        elif self._strict:
            raise FileNotFoundError(f"Configuration file not found: {self._config_path}")

        if self._env_path is not None and self._env_path.exists():
            dotenv_map = dotenv_values(self._env_path)
            data = _deep_merge(data, _parse_env_overrides(dict(dotenv_map)))

        if self._use_os_environ:
            data = _deep_merge(data, _parse_env_overrides(dict(os.environ)))

        self._config = SpidyConfig.model_validate(data)
        return self._config

    def reload(self) -> SpidyConfig:
        """Force re-reading configuration from disk and environment."""
        self._config = None
        return self.load()
