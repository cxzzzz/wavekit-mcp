"""Tests for configuration loading, --init-config template, and legacy backup migration."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from wavekit_mcp.config import Config, init_config


def test_defaults_without_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    missing = tmp_path / "settings.toml"
    monkeypatch.setattr("wavekit_mcp.config.DEFAULT_CONFIG_PATH", missing)
    cfg = Config.load()

    assert not missing.exists(), "Config.load should not auto-create settings.toml"
    assert cfg.limits.max_sessions == 5
    assert cfg.limits.run_timeout_sec is None
    assert cfg.limits.output_max_chars == 16000
    assert cfg.server.transport == "stdio"
    assert cfg.server.host == "127.0.0.1"
    assert cfg.server.port == 8080
    assert cfg.log.level == "INFO"
    assert cfg.log.file == ""


def test_explicit_missing_config_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        Config.load(tmp_path / "does_not_exist.toml")


def test_load_custom_values_and_zero_timeout(tmp_path: Path):
    cfg_file = tmp_path / "settings.toml"
    cfg_file.write_text(
        """
[limits]
max_sessions = 3
run_timeout_sec = 0
output_max_chars = 32000

[server]
transport = "streamable-http"
port = 9090
""",
        encoding="utf-8",
    )

    cfg = Config.load(cfg_file)
    assert cfg.limits.max_sessions == 3
    assert cfg.limits.run_timeout_sec is None
    assert cfg.limits.output_max_chars == 32000
    assert cfg.server.transport == "streamable-http"
    assert cfg.server.host == "127.0.0.1"
    assert cfg.server.port == 9090


def test_env_overrides_and_empty_env_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("wavekit_mcp.config.DEFAULT_CONFIG_PATH", tmp_path / "missing.toml")
    monkeypatch.setenv("WAVEKIT_MCP_MAX_SESSIONS", "9")
    monkeypatch.setenv("WAVEKIT_MCP_RUN_TIMEOUT_SEC", "")
    monkeypatch.setenv("WAVEKIT_MCP_HOST", "0.0.0.0")
    monkeypatch.setenv("WAVEKIT_MCP_LOG_LEVEL", "DEBUG")

    cfg = Config.load()
    assert cfg.limits.max_sessions == 9
    assert cfg.limits.run_timeout_sec is None
    assert cfg.server.host == "0.0.0.0"
    assert cfg.log.level == "DEBUG"


def test_limits_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("wavekit_mcp.config.DEFAULT_CONFIG_PATH", tmp_path / "missing.toml")
    monkeypatch.setenv("WAVEKIT_MCP_MAX_SESSIONS", "0")
    with pytest.raises(ValueError, match="max_sessions"):
        Config.load()

    monkeypatch.delenv("WAVEKIT_MCP_MAX_SESSIONS")
    monkeypatch.setenv("WAVEKIT_MCP_OUTPUT_MAX_CHARS", "-10")
    with pytest.raises(ValueError, match="output_max_chars"):
        Config.load()


def test_init_config_creates_commented_template(tmp_path: Path):
    target = tmp_path / "nested" / "settings.toml"
    created = init_config(target)

    assert created == target
    assert target.exists()

    # Loading the commented template should yield pure defaults
    cfg = Config.load(target)
    assert cfg.limits.output_max_chars == 16000
    assert cfg.limits.run_timeout_sec is None

    with pytest.raises(FileExistsError):
        init_config(target)


def test_legacy_config_backed_up_and_warned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    legacy = tmp_path / "settings.toml"
    legacy.write_text(
        """
[limits]
run_timeout_sec = 120
output_max_chars = 500
result_str_max = 500
history_max = 500

[file_access]
read_enabled = false

[server]
host = "0.0.0.0"
""",
        encoding="utf-8",
    )
    monkeypatch.setattr("wavekit_mcp.config.DEFAULT_CONFIG_PATH", legacy)

    with caplog.at_level(logging.WARNING, logger="wavekit_mcp.config"):
        cfg = Config.load()

    assert not legacy.exists()
    backup = tmp_path / "settings.toml.bak"
    assert backup.exists()
    assert "[file_access]" in backup.read_text(encoding="utf-8")

    # New defaults are used instead of stale legacy values
    assert cfg.limits.output_max_chars == 16000
    assert cfg.limits.run_timeout_sec is None
    assert cfg.server.host == "127.0.0.1"
    assert "Legacy config detected" in caplog.text


def test_explicit_legacy_config_warns_without_renaming(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    explicit = tmp_path / "custom.toml"
    explicit.write_text("[sandbox]\nallowed_imports = ['*']\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="wavekit_mcp.config"):
        cfg = Config.load(explicit)

    assert explicit.exists(), "Explicit --config file must not be renamed"
    assert cfg.limits.output_max_chars == 16000
    assert "Legacy config detected" in caplog.text
