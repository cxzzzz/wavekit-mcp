# wavekit-mcp

English | [中文](./README_ZH.md)

An MCP server for hardware waveform analysis in a persistent Python environment, powered by [wavekit](https://github.com/cxzzzz/wavekit).

## Installation

```bash
pip install wavekit-mcp
```

## Client setup

```json
{
  "mcpServers": {
    "wavekit": {
      "command": "wavekit-mcp"
    }
  }
}
```

Or via CLI:

```bash
# Claude Code
claude mcp add --scope user wavekit -- wavekit-mcp

# Codex CLI
codex mcp add wavekit -- wavekit-mcp
```

## Tools

| Tool | Description |
|------|-------------|
| `run_code(code, session_id="default", reset=False)` | Run Python in a persistent session with `wavekit` pre-imported. |
| `list_sessions()` | List active sessions. |
| `close_session(session_id="default")` | Close a session and free its resources. |
| `get_api_docs(topic="")` | Inspect the installed `wavekit` API. |

## Configuration

Optional. Run `wavekit-mcp --init-config` to generate `~/.config/wavekit-mcp/settings.toml`, or pass `--config PATH`.
