# wavekit-mcp

[English](./README.md) | 中文

基于 [wavekit](https://github.com/cxzzzz/wavekit) 的 MCP 服务器，为 AI 助手提供持久化的 Python 硬件波形分析环境。

## 安装

```bash
pip install wavekit-mcp
```

## 客户端配置

```json
{
  "mcpServers": {
    "wavekit": {
      "command": "wavekit-mcp"
    }
  }
}
```

或通过 CLI 添加：

```bash
# Claude Code
claude mcp add --scope user wavekit -- wavekit-mcp

# Codex CLI
codex mcp add wavekit -- wavekit-mcp
```

## 工具

| 工具 | 说明 |
|------|------|
| `run_code(code, session_id="default", reset=False)` | 在持久化会话中执行 Python 代码（已预加载 `wavekit`）。 |
| `list_sessions()` | 列出当前活跃会话。 |
| `close_session(session_id="default")` | 关闭会话并释放资源。 |
| `get_api_docs(topic="")` | 查看当前已安装 `wavekit` 的 API 文档。 |

## 配置

配置文件可选。运行 `wavekit-mcp --init-config` 生成 `~/.config/wavekit-mcp/settings.toml`，或通过 `--config PATH` 指定。
