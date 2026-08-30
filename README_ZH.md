# wavekit-mcp

[English](./README.md) | 中文

一个基于 [wavekit](https://github.com/cxzzzz/wavekit) 的 MCP 服务器，为 AI 提供持久化、受限的 Python 波形分析环境。

## 简介

波形文件往往很大，不能直接交给 AI。即使只看一段原始数值，如果没有信号关系和时序信息，也很难判断发生了什么。wavekit-mcp 提供一个持久化的 Python 会话，让 AI 按需读取信号并完成分析，只返回分析结果。

## 主要功能

- 持久化 Python 会话，支持分步骤分析
- 通过 wavekit 分析 VCD、FST 和 FSDB 波形
- 在独立 worker 进程中运行受限代码
- 可选的 Surfer 波形查看器集成

## 安装

```bash
pip install wavekit-mcp
```

启动服务器：

```bash
wavekit-mcp
```

## 配置 MCP 客户端

Claude Code：

```bash
claude mcp add --scope user wavekit -- wavekit-mcp
```

Codex CLI：

```bash
codex mcp add wavekit -- wavekit-mcp
```

这两个命令配置的都是本地 stdio 服务器。服务器默认读取配置文件 `~/.config/wavekit-mcp/settings.toml`，首次启动时会自动创建。

## 工具

| 工具 | 说明 |
|------|------|
| `open_session(description?)` | 创建持久化 Python 执行会话。 |
| `close_session(session_id)` | 关闭会话并释放资源。 |
| `list_sessions()` | 列出当前会话。 |
| `run(session_id, code)` | 执行 Python，返回结果、输出、错误和耗时。 |
| `get_history(session_id, last_n)` | 返回最近的执行记录。 |
| `get_api_docs(topic?)` | 查看当前运行环境中 wavekit 提供的 API。 |

具体的波形分析用法请参考 [wavekit 文档](https://cxzzzz.github.io/wavekit/)。需要确认当前会话提供了哪些 API 时，使用 `get_api_docs()`。

## 使用方式

一次分析通常只需要三个调用：

1. `open_session()` 创建持久化 Python 会话。
2. `run(session_id, code)` 执行代码，并在多次调用之间保留状态。
3. `close_session(session_id)` 关闭会话并释放资源。

需要查看波形时，可以在会话中创建 `Viewer`。在用户看完之前不要关闭会话。

## 配置

服务器可以使用默认配置启动。要分析波形文件，需要先为相应目录开启文件读取权限。首次启动后，编辑 `~/.config/wavekit-mcp/settings.toml` 即可。也可以复制 [`wavekit_mcp.toml.example`](./wavekit_mcp.toml.example) 准备单独的配置文件。

常用配置区域：

- `[file_access]` 控制用户代码可以读写哪些路径。文件访问默认关闭。
- `[limits]` 控制会话数、执行时间、输出大小和历史记录。
- `[sandbox]` 允许额外的 Python 模块。
- `[server]` 设置传输方式和网络参数。

标量配置也可以通过 `WAVEKIT_MCP_*` 环境变量覆盖。

## 安全

用户代码在独立 worker 进程中运行，并受 RestrictedPython 限制。导入模块受 sandbox allowlist 控制，文件访问只有在显式开启后才会生效。

这样可以减少误操作，也能避免分析进程崩溃影响 MCP 服务器。但它不是针对恶意代码设计的完整沙箱。
