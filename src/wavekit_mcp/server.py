from __future__ import annotations

import argparse
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastmcp import Context, FastMCP
from fastmcp.skills.provider import SkillCatalogProvider
from fastmcp_tasks import TasksExtension
from mcp.types import ToolAnnotations
from pydantic import BaseModel

from . import __version__
from .config import Config, init_config
from .docs import build_wavekit_skill, get_api_docs as _introspect_api_docs
from .session import SessionManager

logger = logging.getLogger(__name__)

SERVER_INSTRUCTIONS = (
    "Persistent isolated Python execution environment for hardware waveform analysis "
    "with wavekit (VCD, FST, FSDB). Call run_code() directly — the 'default' session "
    "is created automatically and preserves state across calls, with `wavekit` pre-injected. "
    "Print compact summaries rather than raw arrays. Use get_api_docs() for exact runtime "
    "API signatures, and read the bundled wavekit-usage skill for guides."
)


# ── Structured outputs ────────────────────────────────────────────────────────


class RunOutput(BaseModel):
    session_id: str
    output: str = ""
    error: str | None = None
    duration_ms: int


class SessionInfo(BaseModel):
    session_id: str
    created_at: str


# ── Server factory ────────────────────────────────────────────────────────────


def create_server(
    config: Config | None = None,
    *,
    docs_root: Path | None = None,
) -> FastMCP:
    """Create and configure a FastMCP 4.2+ server instance."""
    cfg = config or Config()

    @asynccontextmanager
    async def server_lifespan(_server: FastMCP):
        manager = SessionManager(cfg)
        try:
            yield {"manager": manager}
        finally:
            manager.close_all()

    skill = build_wavekit_skill(docs_root=docs_root)
    server = FastMCP(
        "wavekit-mcp",
        version=__version__,
        instructions=SERVER_INSTRUCTIONS,
        lifespan=server_lifespan,
        providers=[SkillCatalogProvider([skill])],
    )
    server.add_extension(TasksExtension())

    def _get_manager(ctx: Context) -> SessionManager:
        return ctx.lifespan_context["manager"]

    @server.tool(
        task=True,
        annotations=ToolAnnotations(
            destructive_hint=True,
            open_world_hint=True,
        ),
    )
    async def run_code(
        code: str,
        session_id: str = "default",
        reset: bool = False,
        ctx: Context = ...,  # type: ignore[assignment]
    ) -> RunOutput:
        """Execute Python code in a persistent isolated session (wavekit pre-injected).

        The session is created automatically on first use and preserves variables
        across calls. Pass reset=True to start a fresh namespace.
        """
        manager = _get_manager(ctx)
        res = await manager.run(code=code, session_id=session_id, reset=reset)
        return RunOutput(
            session_id=session_id,
            output=res.output,
            error=res.error,
            duration_ms=res.duration_ms,
        )

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def list_sessions(
        ctx: Context = ...,  # type: ignore[assignment]
    ) -> list[SessionInfo]:
        """List all active Python analysis sessions."""
        manager = _get_manager(ctx)
        return [SessionInfo(**item) for item in manager.list_sessions()]

    @server.tool(
        annotations=ToolAnnotations(
            destructive_hint=True,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def close_session(
        session_id: str = "default",
        ctx: Context = ...,  # type: ignore[assignment]
    ) -> str:
        """Close a session and release its worker process and memory."""
        manager = _get_manager(ctx)
        closed = manager.close_session(session_id)
        if closed:
            return f"Session '{session_id}' closed."
        return f"Session '{session_id}' was not active."

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def get_api_docs(topic: str = "") -> str:
        """Inspect wavekit API documentation dynamically from the installed runtime.

        Call with no arguments to list available topics, or pass a topic name
        (e.g. 'Waveform', 'Pattern', 'VcdReader') for signatures and docstrings.
        """
        return _introspect_api_docs(topic)

    return server


# ── Logging & CLI entry point ─────────────────────────────────────────────────


def _setup_logging(config: Config) -> None:
    log_cfg = config.log
    level = getattr(logging, log_cfg.level.upper(), logging.INFO)

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_cfg.file:
        log_path = Path(log_cfg.file).expanduser()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        handlers=handlers,
        force=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="wavekit MCP server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Config file: ~/.config/wavekit-mcp/settings.toml (optional; use --init-config to generate)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"wavekit-mcp {__version__}",
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        default=None,
        help="Path to settings.toml (default: ~/.config/wavekit-mcp/settings.toml)",
    )
    parser.add_argument(
        "--init-config",
        action="store_true",
        help="Write a commented default settings.toml template and exit",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default=None,
        help="Transport protocol (overrides config file)",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Host for streamable-http mode (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port for streamable-http mode (default: 8080)",
    )
    args = parser.parse_args()

    if args.init_config:
        try:
            created = init_config(args.config)
            print(f"Created config template at: {created}")
        except FileExistsError as exc:
            parser.error(str(exc))
        return

    # Configure basic stderr logging first so Config.load warnings are formatted.
    _setup_logging(Config())
    config = Config.load(args.config)
    _setup_logging(config)

    srv = config.server
    if args.transport is not None:
        srv.transport = args.transport
    if args.host is not None:
        srv.host = args.host
    if args.port is not None:
        srv.port = args.port

    logger.info("server_start version=%s transport=%s", __version__, srv.transport)

    server = create_server(config)
    if srv.transport == "stdio":
        server.run(transport="stdio")
    elif srv.transport == "streamable-http":
        logger.info("listening on %s:%d", srv.host, srv.port)
        server.run(transport="streamable-http", host=srv.host, port=srv.port)
    else:
        raise ValueError(
            f"Unknown transport '{srv.transport}'. Supported: stdio, streamable-http"
        )


if __name__ == "__main__":
    main()
