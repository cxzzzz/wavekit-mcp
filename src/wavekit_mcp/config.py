from __future__ import annotations

import logging
import os
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

# ── config paths ───────────────────────────────────────────────────────────────

CONFIG_DIR = Path.home() / ".config" / "wavekit-mcp"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "settings.toml"

_DEPRECATED_SECTIONS = frozenset({"file_access", "sandbox"})
_DEPRECATED_KEYS: dict[str, frozenset[str]] = {
    "limits": frozenset({"history_max", "result_str_max"}),
    "server": frozenset({"plots_dir"}),
}

DEFAULT_CONFIG_TEMPLATE = """\
# wavekit-mcp configuration
# https://github.com/cxzzzz/wavekit-mcp
#
# All values shown below are defaults. Uncomment only the settings you want to override.

# [limits]
# max_sessions = 5
# run_timeout_sec = 0          # 0 or unset = no timeout (recommended; rely on client cancellation)
# output_max_chars = 16000

# [log]
# file = ""                    # empty = log to stderr only
# level = "INFO"               # DEBUG | INFO | WARNING | ERROR

# [server]
# transport = "stdio"          # stdio | streamable-http
# host = "127.0.0.1"
# port = 8080
"""


def init_config(config_path: str | Path | None = None, *, overwrite: bool = False) -> Path:
    """Write a commented default settings.toml template to disk."""
    target = Path(config_path).expanduser() if config_path else DEFAULT_CONFIG_PATH
    if target.exists() and not overwrite:
        raise FileExistsError(f"Config file already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(DEFAULT_CONFIG_TEMPLATE, encoding="utf-8")
    return target


# ── config dataclasses ─────────────────────────────────────────────────────────


@dataclass
class LimitsConfig:
    max_sessions: int = 5
    run_timeout_sec: int | None = None
    output_max_chars: int = 16000

    def __post_init__(self) -> None:
        if self.max_sessions < 1:
            raise ValueError(f"limits.max_sessions must be >= 1, got {self.max_sessions}")
        if self.output_max_chars < 1:
            raise ValueError(
                f"limits.output_max_chars must be >= 1, got {self.output_max_chars}"
            )
        if self.run_timeout_sec is not None and self.run_timeout_sec <= 0:
            self.run_timeout_sec = None


@dataclass
class LogConfig:
    file: str = ""
    level: str = "INFO"


@dataclass
class ServerConfig:
    transport: str = "stdio"
    host: str = "127.0.0.1"
    port: int = 8080


@dataclass
class Config:
    limits: LimitsConfig = field(default_factory=LimitsConfig)
    log: LogConfig = field(default_factory=LogConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    @classmethod
    def load(cls, config_path: str | Path | None = None) -> Config:
        """Load configuration from file (if present) and apply env overrides.

        When ``config_path`` is omitted and the default file does not exist,
        defaults are used directly without creating a file. When an explicit
        ``config_path`` is provided, a missing file raises ``FileNotFoundError``.
        """
        explicit = config_path is not None and str(config_path) != ""
        path = Path(config_path).expanduser() if explicit else DEFAULT_CONFIG_PATH
        data: dict[str, Any] = {}

        if explicit and not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")

        if path.is_file():
            with open(path, "rb") as f:
                loaded = tomllib.load(f)

            deprecated = _find_deprecated_entries(loaded)
            if deprecated:
                if not explicit:
                    backup_path = _backup_legacy_config(path)
                    logger.warning(
                        "Legacy config detected at %s (deprecated: %s). "
                        "Backed up to %s and using new defaults. "
                        "Run 'wavekit-mcp --init-config' if you need a fresh template.",
                        path,
                        ", ".join(deprecated),
                        backup_path,
                    )
                else:
                    logger.warning(
                        "Legacy config detected at %s (deprecated: %s). "
                        "Ignoring deprecated entries and using new defaults.",
                        path,
                        ", ".join(deprecated),
                    )
            else:
                data = loaded

        limits_data = dict(data.get("limits", {})) if isinstance(data.get("limits"), dict) else {}
        log_data = dict(data.get("log", {})) if isinstance(data.get("log"), dict) else {}
        server_data = dict(data.get("server", {})) if isinstance(data.get("server"), dict) else {}

        # Environment variable overrides
        env_map: list[tuple[dict[str, Any], str, str, Callable[[str], Any]]] = [
            (limits_data, "max_sessions", "WAVEKIT_MCP_MAX_SESSIONS", int),
            (limits_data, "run_timeout_sec", "WAVEKIT_MCP_RUN_TIMEOUT_SEC", int),
            (limits_data, "output_max_chars", "WAVEKIT_MCP_OUTPUT_MAX_CHARS", int),
            (server_data, "port", "WAVEKIT_MCP_PORT", int),
            (server_data, "host", "WAVEKIT_MCP_HOST", str),
            (server_data, "transport", "WAVEKIT_MCP_TRANSPORT", str),
            (log_data, "level", "WAVEKIT_MCP_LOG_LEVEL", str),
            (log_data, "file", "WAVEKIT_MCP_LOG_FILE", str),
        ]
        for target_dict, key, env_name, cast in env_map:
            raw = os.environ.get(env_name)
            if raw is None or raw == "":
                continue
            try:
                target_dict[key] = cast(raw)
            except ValueError as exc:
                raise ValueError(f"Invalid value for {env_name}={raw!r}: {exc}") from exc

        limits = _build_dataclass(LimitsConfig, limits_data)
        log = _build_dataclass(LogConfig, log_data)
        server = _build_dataclass(ServerConfig, server_data)

        return cls(limits=limits, log=log, server=server)


# ── helpers ───────────────────────────────────────────────────────────────────


def _find_deprecated_entries(data: dict[str, Any]) -> list[str]:
    found: list[str] = []
    for section in sorted(_DEPRECATED_SECTIONS):
        if section in data:
            found.append(f"[{section}]")
    for section, keys in _DEPRECATED_KEYS.items():
        sec_data = data.get(section)
        if isinstance(sec_data, dict):
            for key in sorted(keys):
                if key in sec_data:
                    found.append(f"{section}.{key}")
    return found


def _backup_legacy_config(path: Path) -> Path:
    backup = path.with_name(f"{path.name}.bak")
    if backup.exists():
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = path.with_name(f"{path.name}.{ts}.bak")
    path.rename(backup)
    return backup


def _build_dataclass(cls: type, data: dict[str, Any]):
    known = set(cls.__dataclass_fields__)
    return cls(**{k: v for k, v in data.items() if k in known})
