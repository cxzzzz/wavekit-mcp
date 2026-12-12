# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project follows [Semantic Versioning](https://semver.org/).

## Unreleased

## v0.6.0 - 2026-12-13

### Added
- Upgrade to FastMCP 4.2+ with async tools, `lifespan` cleanup, `instructions`, `ToolAnnotations`, and Pydantic structured outputs (`RunOutput`, `SessionInfo`).
- Support Skills over MCP (`SkillCatalogProvider`): automatically builds and serves the `wavekit-usage` skill from `wavekit`'s bundled `wavekit/docs/` Markdown files.
- Support optional MCP background tasks (`fastmcp-tasks` `TasksExtension` + `task=True` / `mode="optional"` on `run_code`).
- Add `--init-config` CLI flag to generate a commented default `settings.toml` template.
- Add automatic backup (`settings.toml.bak`) and warning when a legacy pre-0.6 config file is detected.

### Changed
- Require Python >= 3.11 and `wavekit >= 0.8.5` (uses stdlib `tomllib`, drops `tomli`).
- Simplify tool surface to 4 unified tools: `run_code`, `list_sessions`, `close_session`, `get_api_docs`.
- Lazily create the `"default"` session on first `run_code` call and support `reset=True`.
- Make `get_api_docs` fully dynamic via runtime introspection of `wavekit` exports and public submodules.
- Merge last-expression `result` into unified REPL `output` (removing `result_str_max`), increase default `output_max_chars` from `500` to `16000`, disable default execution timeout (`run_timeout_sec = None`), and bind `streamable-http` to `127.0.0.1` by default.
- Serialize concurrent calls per session with `asyncio.Lock` and reliably terminate/kill worker processes on MCP cancellation or configured timeout.

### Removed
- Remove `viewer/` (Surfer WCP client, VCD export) and `pyvcd` dependency.
- Remove `RestrictedPython` AST sandbox, `[file_access]`, and `[sandbox]` config sections (keeping worker process isolation for crash safety).
- Remove `open_session`, `get_history`, `wavekit://guide` resource, `serializer.py`, and `skills/wavekit-usage/`.

## v0.5.0 - 2026-07-27

### Changed
- Require wavekit 0.7.0 or newer.
- Keep session pre-injection minimal: only `wavekit` and `Viewer` are injected; import readers and `wavekit.pattern` symbols explicitly.
- Rework `get_api_docs` to render public wavekit Reader/Waveform/pattern docs with introspection instead of hand-maintained topic objects.
- Rewrite README, Chinese README, MCP guide, and wavekit usage skill for wavekit 0.7.0 APIs.

### Fixed
- Simplify result serialization to REPL-like truncated `repr(...)` output.
- Keep `sandbox.allowed_imports` additive so local config extends the default wavekit/numpy imports instead of replacing them.

### Removed
- Remove documentation for old `Pattern().match()`, `.timeout(...)`, `filter_valid()`, `clock_pattern=`, and top-level pattern symbols.

## v0.4.1 - 2026-06-28

### Fixed
- Fix sandbox import whitelist bypass: the first `run` call in a session used the unrestricted real `builtins.__import__` instead of the guarded one, allowing arbitrary module imports (e.g. `import os`) on the first execution round. The guarded `__builtins__` is now built before the namespace is constructed.

### Security
- Close an import-whitelist bypass where the first exec round in a newly opened session was not subject to `sandbox.allowed_imports` restrictions.

## v0.4.0 - 2026-05-23

### Added
- Add `FstReader` support for analysing FST waveform files through the MCP session API.
- Add `Channel` support for routing `Pattern.wait()` matches with wavekit 0.6.1.
- Add wavekit usage skill documentation for waveform analysis workflows.

### Changed
- Require wavekit 0.6.1 or newer.
- Update waveform analysis docs and MCP guide examples for FST files and the new pattern capture and require APIs.

### Fixed
- Fall back to VCD export mode when Surfer exits in headless Wayland environments.
