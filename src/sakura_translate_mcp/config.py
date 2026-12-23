"""Validated runtime settings. Relative TOML paths belong to the config directory."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import tomllib
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    PrivateAttr,
    field_validator,
)

CONFIG_NAME = "sakura-translate-mcp.toml"
Port = Annotated[int, Field(ge=1, le=65535)]
_ALIASES = {
    "llama_server_path": "LLAMA_SERVER",
    "parallel_slots": "PARALLEL",
    "kv_cache_type": "KV_CACHE",
    "default_prompt_profile": "PROMPT_PROFILE",
    "default_source_lang": "SOURCE_LANG",
    "default_target_lang": "TARGET_LANG",
    "startup_timeout_seconds": "STARTUP_TIMEOUT",
    "request_timeout_seconds": "REQUEST_TIMEOUT",
    "idle_timeout_seconds": "IDLE_TIMEOUT",
}


def _env(name: str) -> str | None:
    for prefix in ("SAKURA_TRANSLATE_", "TRANSLATE_MCP_"):
        for key in (name.upper(), _ALIASES.get(name)):
            if key and prefix + key in os.environ:
                return os.environ[prefix + key]
    return None


def find_config() -> Path | None:
    explicit = _env("config")
    if explicit:
        return Path(explicit).expanduser().resolve()
    for path in (
        Path.cwd() / CONFIG_NAME,
        Path.home() / ".config/sakura-translate-mcp/config.toml",
    ):
        if path.is_file():
            return path.resolve()
    return None


class ModelProfile(BaseModel):
    """Named model/backend override for multi-model switching via `[models.<name>]`."""

    model_config = ConfigDict(
        extra="forbid", validate_default=True, allow_inf_nan=False, hide_input_in_errors=True
    )
    description: str | None = None
    model_path: Path | None = None
    model_alias: str | None = Field(default=None, min_length=1)
    external_base_url: str | None = Field(
        default=None, validation_alias=AliasChoices("base_url", "external_base_url")
    )
    api_key_env: str | None = None
    device: str | None = None
    ctx_size: PositiveInt | None = None
    parallel_slots: PositiveInt | None = None
    threads: PositiveInt | None = None
    batch_size: PositiveInt | None = None
    ubatch_size: PositiveInt | None = None
    kv_cache_type: str | None = None
    disable_reasoning: bool | None = None
    extra_args: list[str] | None = None
    default_prompt_profile: Literal["sakura_v2", "sakura_v1", "generic"] | None = None
    default_source_lang: str | None = None
    default_target_lang: str | None = None

    @field_validator("external_base_url")
    @classmethod
    def _url(cls, value: str | None) -> str | None:
        if not value:
            return None
        url = urlsplit(value)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
            or url.port == 0
        ):
            raise ValueError("Use an HTTP(S) base_url without credentials, query or fragment")
        return value.rstrip("/")

    @field_validator("model_path", mode="before")
    @classmethod
    def _resolve_model_path(cls, value: str | Path | None) -> Path | None:
        if value is None:
            return None
        return Path(value).expanduser().resolve()


class ServerConfig(BaseModel):
    """Use load_config() to apply file and environment settings."""

    model_config = ConfigDict(
        extra="forbid", validate_default=True, allow_inf_nan=False, hide_input_in_errors=True
    )
    _profile_base: ServerConfig | None = PrivateAttr(default=None)

    config_file: Path | None = None
    llama_server_path: Path = Path("llama-server")
    model_path: Path = Path("models/sakura-14b-qwen3-v2.0beta1-q6k.gguf")
    model_alias: str = Field(default="Sakura-14B-Qwen3-v2.0beta1-Q6_K", min_length=1)
    host: str = "127.0.0.1"
    port: Port = 8082
    external_base_url: str | None = Field(
        default=None, validation_alias=AliasChoices("base_url", "external_base_url")
    )
    api_key: str | None = Field(default=None, exclude=True, repr=False)
    device: str = ""
    ctx_size: PositiveInt = 8192
    parallel_slots: PositiveInt = 4
    threads: PositiveInt = 8
    batch_size: PositiveInt = 2048
    ubatch_size: PositiveInt = 512
    kv_cache_type: str = "q8_0"
    disable_reasoning: bool = True
    extra_args: list[str] = Field(default_factory=list)
    conflict_check_ports: list[Port] = Field(default_factory=lambda: [8080])
    startup_timeout_seconds: float = Field(default=120, gt=0)
    request_timeout_seconds: float = Field(default=180, gt=0)
    idle_timeout_seconds: float = Field(default=600, ge=0)
    auto_start: bool = True
    default_prompt_profile: Literal["sakura_v2", "sakura_v1", "generic"] = "sakura_v2"
    default_source_lang: str = "ja"
    default_target_lang: str = "zh-CN"
    cache_dir: Path = Path(".cache")
    log_dir: Path = Path("logs")
    default_model: str | None = None
    active_model: str | None = None
    models: dict[str, ModelProfile] = Field(default_factory=dict)

    @field_validator("external_base_url")
    @classmethod
    def _url(cls, value: str | None) -> str | None:
        if not value:
            return None
        url = urlsplit(value)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
            or url.port == 0
        ):
            raise ValueError("Use an HTTP(S) base_url without credentials, query or fragment")
        return value.rstrip("/")

    @field_validator("llama_server_path", "model_path", "cache_dir", "log_dir", mode="before")
    @classmethod
    def _absolute(cls, value: str | Path, info) -> Path:
        path = Path(value).expanduser()
        if info.field_name == "llama_server_path" and str(value) == path.name:
            found = shutil.which(str(value))
            if not found:
                return path
            path = Path(found)
        return path.resolve()

    @property
    def managed_mode(self) -> bool:
        return self.external_base_url is None

    @property
    def base_url(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return self.external_base_url or f"http://{host}:{self.port}"

    @property
    def openai_base_url(self) -> str:
        return self.base_url if self.base_url.endswith("/v1") else f"{self.base_url}/v1"

    @property
    def headers(self) -> dict[str, str]:
        return (
            {"Authorization": f"Bearer {self.api_key}"}
            if self.api_key and not self.managed_mode
            else {}
        )

    @property
    def cache_db_path(self) -> Path:
        return self.cache_dir / "cache.db"

    def with_model_profile(self, name: str) -> ServerConfig:
        """Return a copy of this config with the named `[models.<name>]` profile applied."""
        base = self._profile_base or self
        if name not in base.models:
            available = ", ".join(sorted(base.models)) or "(none configured)"
            raise ValueError(
                f"Unknown model profile {name!r}. Available profiles: {available}."
            )
        profile = base.models[name]
        updates: dict[str, Any] = {"active_model": name}
        for field_name in (
            "model_path",
            "model_alias",
            "device",
            "ctx_size",
            "parallel_slots",
            "threads",
            "batch_size",
            "ubatch_size",
            "kv_cache_type",
            "disable_reasoning",
            "extra_args",
            "default_prompt_profile",
            "default_source_lang",
            "default_target_lang",
        ):
            val = getattr(profile, field_name)
            if val is not None:
                updates[field_name] = val

        # Switching between managed and external profiles must not leak the previous endpoint.
        if profile.external_base_url is not None:
            updates["external_base_url"] = profile.external_base_url
            # Top-level credentials belong only to the configured destination.
            if profile.external_base_url != base.external_base_url:
                updates["api_key"] = None
        elif profile.model_path is not None:
            updates["external_base_url"] = None
            updates["api_key"] = None
        if profile.api_key_env and (
            updates.get("external_base_url", base.external_base_url) is not None
        ):
            updates["api_key"] = os.environ.get(profile.api_key_env)
        if profile.model_path is not None and profile.model_alias is None:
            updates["model_alias"] = profile.model_path.stem
        resolved = base.model_copy(update=updates)
        resolved._profile_base = base
        return resolved

    def available_models(self) -> list[dict[str, Any]]:
        """Describe all configured model profiles (or the single default config)."""
        if not self.models:
            return [
                {
                    "name": "default",
                    "active": True,
                    "is_default": True,
                    "managed_mode": self.managed_mode,
                    "model_alias": self.model_alias,
                    "model_path": str(self.model_path) if self.managed_mode else None,
                    "model_exists": self.model_path.is_file() if self.managed_mode else None,
                    "base_url": None if self.managed_mode else self.openai_base_url,
                    "default_prompt_profile": self.default_prompt_profile,
                    "default_source_lang": self.default_source_lang,
                    "default_target_lang": self.default_target_lang,
                    "description": None,
                }
            ]
        items: list[dict[str, Any]] = []
        for name in self.models:
            resolved = self.with_model_profile(name)
            profile = self.models[name]
            items.append(
                {
                    "name": name,
                    "active": self.active_model == name,
                    "is_default": self.default_model == name,
                    "managed_mode": resolved.managed_mode,
                    "model_alias": resolved.model_alias,
                    "model_path": str(resolved.model_path) if resolved.managed_mode else None,
                    "model_exists": resolved.model_path.is_file()
                    if resolved.managed_mode
                    else None,
                    "base_url": None if resolved.managed_mode else resolved.openai_base_url,
                    "default_prompt_profile": resolved.default_prompt_profile,
                    "default_source_lang": resolved.default_source_lang,
                    "default_target_lang": resolved.default_target_lang,
                    "description": profile.description,
                }
            )
        return items


def load_config(path: Path | None = None) -> ServerConfig:
    path = path.expanduser().resolve() if path else find_config()
    values: dict[str, Any] = {}
    raw_models: dict[str, dict[str, Any]] = {}
    if path:
        config = tomllib.loads(path.read_text(encoding="utf-8-sig"))
        for section, entries in config.items():
            if section == "default_model":
                if not isinstance(entries, str):
                    raise ValueError(f"default_model must be a string in {path}")
                values["default_model"] = entries
                continue
            if section == "models":
                if not isinstance(entries, dict):
                    raise ValueError(f"[models] must be a table of named profiles in {path}")
                for model_name, model_entries in entries.items():
                    if not isinstance(model_entries, dict):
                        raise ValueError(
                            f"[models.{model_name}] must be a table in {path}"
                        )
                    resolved_entries = dict(model_entries)
                    if "api_key" in resolved_entries:
                        raise ValueError(
                            f"Use api_key_env instead of api_key in [models.{model_name}] ({path})."
                        )
                    if "model_path" in resolved_entries and resolved_entries["model_path"]:
                        resolved_entries["model_path"] = (
                            path.parent / Path(resolved_entries["model_path"]).expanduser()
                        )
                    raw_models[model_name] = resolved_entries
                continue
            if section not in {"backend", "translation", "storage"} or not isinstance(
                entries, dict
            ):
                raise ValueError(f"Unexpected config section {section!r} in {path}")
            for key, value in entries.items():
                if key in values or key in {"config_file", "api_key", "active_model", "models"}:
                    raise ValueError(
                        f"Duplicate or reserved setting {key!r}. Set API keys via SAKURA_TRANSLATE_API_KEY."
                    )
                if key in {"model_path", "cache_dir", "log_dir", "llama_server_path"}:
                    if key != "llama_server_path" or Path(value).name != value:
                        value = path.parent / Path(value).expanduser()
                values[key] = value
    if raw_models:
        values["models"] = {
            name: ModelProfile(**entries) for name, entries in raw_models.items()
        }
    for name in ServerConfig.model_fields:
        if name in {"config_file", "active_model", "models"}:
            continue
        key = "base_url" if name == "external_base_url" else name
        raw = _env(key)
        if raw is None:
            continue
        if key in {"extra_args", "conflict_check_ports"}:
            if raw.lstrip().startswith("["):
                values[key] = json.loads(raw)
            elif key == "extra_args":
                values[key] = shlex.split(raw)
            else:
                values[key] = [int(n) for n in raw.split(",") if n.strip()]
        else:
            values[key] = raw
    cfg = ServerConfig(config_file=path, **values)
    if cfg.default_model is not None:
        return cfg.with_model_profile(cfg.default_model)
    return cfg
