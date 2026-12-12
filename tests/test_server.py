"""End-to-end tests for the FastMCP 4.2+ server."""

from __future__ import annotations

from pathlib import Path

from fastmcp import Client
from fastmcp_tasks import call_tool_task

from wavekit_mcp.config import Config
from wavekit_mcp.server import create_server


async def test_server_exposes_four_tools_with_annotations():
    server = create_server(Config())
    run_tool = await server.get_tool("run_code")
    assert run_tool is not None
    assert run_tool.task_config.mode == "optional"

    async with Client(server) as client:
        tools = await client.list_tools()
        by_name = {t.name: t for t in tools}

        assert set(by_name.keys()) == {
            "run_code",
            "list_sessions",
            "close_session",
            "get_api_docs",
        }
        assert by_name["list_sessions"].annotations.read_only_hint is True
        assert by_name["get_api_docs"].annotations.read_only_hint is True
        assert by_name["close_session"].annotations.destructive_hint is True
        assert by_name["run_code"].annotations.destructive_hint is True
        assert by_name["run_code"].annotations.open_world_hint is True


async def test_server_run_list_close_workflow():
    server = create_server(Config())
    async with Client(server) as client:
        r1 = await client.call_tool("run_code", {"code": "val = 10\nprint('hi')\nval * 3"})
        assert r1.data.session_id == "default"
        assert "hi" in r1.data.output
        assert "30" in r1.data.output
        assert r1.data.error is None

        sessions = await client.call_tool("list_sessions", {})
        assert len(sessions.data) == 1
        assert sessions.data[0].session_id == "default"

        r2 = await client.call_tool("run_code", {"code": "val + 5"})
        assert r2.data.output == "15"

        closed = await client.call_tool("close_session", {"session_id": "default"})
        assert "closed" in closed.data

        sessions_after = await client.call_tool("list_sessions", {})
        assert sessions_after.data == []


async def test_server_run_code_as_background_task_and_cancel():
    server = create_server(Config())
    async with Client(server) as client:
        task = await call_tool_task(client, "run_code", {"code": "6 * 7"})
        assert task.task_id
        res = await task.result()
        assert res.data.output == "42"
        assert res.data.error is None

        # Cancel an infinite-loop background task and verify server stays healthy
        slow = await call_tool_task(client, "run_code", {"code": "while True:\n    pass"})
        await slow.cancel()

        follow_up = await client.call_tool("run_code", {"code": "10 + 5"})
        assert follow_up.data.output == "15"
        assert follow_up.data.error is None


async def test_server_get_api_docs_tool():
    server = create_server(Config())
    async with Client(server) as client:
        res = await client.call_tool("get_api_docs", {"topic": "Waveform"})
        assert "# Waveform" in res.data


async def test_server_publishes_wavekit_skill_resources(tmp_path: Path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "guide.md").write_text("# Quick Guide\n\nUse VcdReader.\n", encoding="utf-8")

    server = create_server(Config(), docs_root=docs_dir)
    async with Client(server) as client:
        resources = await client.list_resources()
        uris = [str(r.uri) for r in resources]
        assert any("wavekit-usage" in u for u in uris)


def test_cli_version_and_init_config(tmp_path: Path):
    import subprocess
    import sys

    ver = subprocess.run(
        [sys.executable, "-m", "wavekit_mcp.server", "--version"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "wavekit-mcp" in ver.stdout

    cfg_path = tmp_path / "settings.toml"
    init = subprocess.run(
        [sys.executable, "-m", "wavekit_mcp.server", "--init-config", "--config", str(cfg_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert cfg_path.exists()
    assert str(cfg_path) in init.stdout
