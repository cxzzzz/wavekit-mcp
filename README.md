# wavekit-mcp

English | [中文](./README_ZH.md)

An MCP server that gives AI assistants a persistent, sandboxed Python session for waveform analysis with [wavekit](https://github.com/cxzzzz/wavekit).

## Overview

Waveform files are often too large to send directly to an AI assistant. Raw values are also difficult to interpret without timing and signal context. wavekit-mcp lets the assistant load only the signals needed for a question, analyze them in a persistent Python session, and return a compact result instead of the full trace.

## Features

- Persistent Python sessions for multi-step analysis
- VCD, FST, and FSDB analysis through wavekit
- Sandboxed execution in an isolated worker process
- Optional waveform viewing through Surfer

## Installation

```bash
pip install wavekit-mcp
```

Start the server:

```bash
wavekit-mcp
```

## Configure an MCP client

Claude Code:

```bash
claude mcp add --scope user wavekit -- wavekit-mcp
```

Codex CLI:

```bash
codex mcp add wavekit -- wavekit-mcp
```

Both commands configure a local stdio server. The server reads its default configuration from `~/.config/wavekit-mcp/settings.toml`, which it creates on first start.

## Tools

| Tool | Description |
|------|-------------|
| `open_session(description?)` | Create a persistent Python execution session. |
| `close_session(session_id)` | Close a session and release its resources. |
| `list_sessions()` | List active sessions. |
| `run(session_id, code)` | Execute Python and return the result, captured output, errors, and duration. |
| `get_history(session_id, last_n)` | Return recent execution records. |
| `get_api_docs(topic?)` | Inspect the wavekit API available in the current runtime. |

For wavekit usage guides and examples, see the [wavekit documentation](https://cxzzzz.github.io/wavekit/). Use `get_api_docs()` when you need to check the API available in the running session.

## Usage

A typical analysis uses three calls:

1. `open_session()` creates a persistent Python session.
2. `run(session_id, code)` executes code while keeping state between calls.
3. `close_session(session_id)` releases the session and its resources.

When visual inspection is needed, create a `Viewer` in the session and keep the session open until viewing is complete.

## Configuration

The server can start with default settings. To analyze waveform files, enable file access for the directories you need. Edit `~/.config/wavekit-mcp/settings.toml` after the first start, or copy [`wavekit_mcp.toml.example`](./wavekit_mcp.toml.example) if you want to prepare a separate file.

The main configuration areas are:

- `[file_access]` controls which paths user code can read or write. File access is disabled by default.
- `[limits]` controls sessions, execution time, output size, and history.
- `[sandbox]` allows additional Python modules.
- `[server]` selects the transport and network settings.

Scalar settings can also be overridden with `WAVEKIT_MCP_*` environment variables.

## Security

User code runs in an isolated worker process under RestrictedPython. Imports are limited by the sandbox allowlist, and file access stays disabled unless it is explicitly enabled.

This reduces accidental access and keeps a crashed analysis process from taking down the MCP server. It is not intended to be a complete sandbox for hostile code.
