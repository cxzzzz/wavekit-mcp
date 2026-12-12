from __future__ import annotations

import ast
import asyncio
import contextlib
import io
import logging
import multiprocessing
import signal
import tempfile
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import Config
from .worker import worker_main

logger = logging.getLogger(__name__)

# ── result types ──────────────────────────────────────────────────────────────


@dataclass
class RunResult:
    output: str
    error: str | None
    duration_ms: int


# ── Session (runs inside worker process) ──────────────────────────────────────


class Session:
    """In-process persistent Python namespace running inside a worker."""

    def __init__(self, config: Config):
        import wavekit

        self.config = config
        self.namespace: dict[str, Any] = {
            "__name__": "__main__",
            "wavekit": wavekit,
        }

    def close(self) -> None:
        self.namespace.clear()

    def execute(self, code: str) -> RunResult:
        start = time.monotonic()
        buf = io.StringIO()
        output = ""
        error: str | None = None

        try:
            raw_result = self._exec(code, buf)
            output = buf.getvalue()
            if raw_result is not None:
                result_repr = repr(raw_result)
                if output and not output.endswith("\n"):
                    output = f"{output}\n{result_repr}"
                else:
                    output = f"{output}{result_repr}"
        except (Exception, SystemExit, KeyboardInterrupt):
            output = buf.getvalue()
            error = traceback.format_exc()

        duration_ms = int((time.monotonic() - start) * 1000)
        truncated_output = _truncate_text(output, self.config.limits.output_max_chars)
        return RunResult(
            output=truncated_output,
            error=error,
            duration_ms=duration_ms,
        )

    def _exec(self, code: str, buf: io.StringIO) -> Any:
        tree = ast.parse(code, filename="<session>", mode="exec")
        result: Any = None

        last_expr: ast.Expression | None = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last_stmt = tree.body.pop()
            assert isinstance(last_stmt, ast.Expr)
            last_expr = ast.Expression(body=last_stmt.value)
            ast.fix_missing_locations(last_expr)

        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            if tree.body:
                body_code = compile(tree, "<session>", "exec")
                exec(body_code, self.namespace)  # noqa: S102

            if last_expr is not None:
                expr_code = compile(last_expr, "<session>", "eval")
                result = eval(expr_code, self.namespace)  # noqa: S307

        return result


# ── SessionProxy (process isolation + async cancellation) ─────────────────────

_POLL_INTERVAL_SEC = 0.02


def _signal_name(sig: int) -> str:
    try:
        return signal.Signals(sig).name
    except ValueError:
        return f"SIGNAL{sig}"


class SessionProxy:
    """Async proxy to a Session running in an isolated spawned worker process."""

    def __init__(self, session_id: str, config: Config):
        self.session_id = session_id
        self.config = config
        self.created_at = datetime.now().isoformat()
        self._last_code: str | None = None
        self._lock = asyncio.Lock()
        self._closed = False

        stderr_file = tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False)
        self._stderr_path = stderr_file.name
        stderr_file.close()

        ctx = multiprocessing.get_context("spawn")
        self._parent_conn, child_conn = ctx.Pipe()
        self._process = ctx.Process(
            target=worker_main,
            args=(child_conn, config, self._stderr_path),
            name=f"session-{session_id}",
            daemon=True,
        )
        try:
            self._process.start()
        except Exception:
            child_conn.close()
            self._parent_conn.close()
            Path(self._stderr_path).unlink(missing_ok=True)
            self._closed = True
            raise
        child_conn.close()

    @property
    def is_dead(self) -> bool:
        return self._closed

    @property
    def pid(self) -> int | None:
        return self._process.pid

    async def execute(self, code: str) -> RunResult:
        """Execute code in the worker process, serialized per session."""
        async with self._lock:
            if self._closed:
                return _closed_session_result()

            self._last_code = code[:100]
            start = time.monotonic()
            timeout = self.config.limits.run_timeout_sec

            try:
                self._parent_conn.send({"type": "exec", "code": code})
                return await self._wait_for_response(start, timeout)
            except asyncio.CancelledError:
                logger.warning("session_cancelled sid=%s; killing worker", self.session_id)
                self.close(force=True)
                raise
            except (BrokenPipeError, ConnectionError, EOFError, OSError):
                if self._closed:
                    return _closed_session_result()
                return self._detect_crash()

    async def _wait_for_response(
        self,
        start: float,
        timeout: int | None,
    ) -> RunResult:
        while True:
            if self._closed:
                return _closed_session_result()

            if self._parent_conn.poll(0):
                msg = self._parent_conn.recv()
                msg_type = msg.get("type")
                if msg_type == "result":
                    return msg["data"]
                if msg_type == "error":
                    return RunResult(
                        output="",
                        error=f"Worker error: {msg.get('message', '')}",
                        duration_ms=int((time.monotonic() - start) * 1000),
                    )
                return RunResult(
                    output="",
                    error=f"Unknown worker response type: {msg_type}",
                    duration_ms=int((time.monotonic() - start) * 1000),
                )

            if not self._process.is_alive():
                return self._detect_crash()

            elapsed = time.monotonic() - start
            if timeout is not None and elapsed >= timeout:
                logger.warning(
                    "session_timeout sid=%s timeout=%ss; killing worker",
                    self.session_id,
                    timeout,
                )
                self.close(force=True)
                return RunResult(
                    output="",
                    error=(
                        f"Execution timed out after {timeout}s. "
                        "The worker process has been terminated; next run_code() will start a fresh session."
                    ),
                    duration_ms=int(elapsed * 1000),
                )

            await asyncio.sleep(_POLL_INTERVAL_SEC)

    def close(self, *, force: bool = False) -> None:
        """Close the session and terminate/kill the worker process."""
        if self._closed:
            return
        self._closed = True

        # If a request is actively running, skip graceful close wait to avoid blocking.
        if self._lock.locked():
            force = True

        try:
            if not force and self._process.is_alive():
                try:
                    self._parent_conn.send({"type": "close"})
                    self._process.join(timeout=2)
                except (BrokenPipeError, ConnectionError, EOFError, OSError):
                    pass
        finally:
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=1)
                if self._process.is_alive():
                    self._process.kill()
                    self._process.join(timeout=1)

            try:
                self._parent_conn.close()
            except Exception:
                pass

            try:
                Path(self._stderr_path).unlink(missing_ok=True)
            except Exception:
                pass

    def _detect_crash(self) -> RunResult:
        # Reap briefly so exitcode and stderr log are populated before cleanup.
        self._process.join(timeout=0.5)
        exit_code = self._process.exitcode
        stderr_log = self._read_stderr_log()

        if exit_code is not None and exit_code < 0:
            sig_name = _signal_name(-exit_code)
            error = (
                f"Session worker crashed (signal: {sig_name}). "
                "Next run_code() call will start a fresh session."
            )
        elif exit_code is not None:
            error = (
                f"Session worker crashed (exit code: {exit_code}). "
                "Next run_code() call will start a fresh session."
            )
        else:
            error = "Session worker crashed. Next run_code() call will start a fresh session."

        logger.error(
            "session_crash sid=%s exit_code=%s last_code=%s\n%s",
            self.session_id,
            exit_code,
            self._last_code,
            stderr_log or "(no stderr output)",
        )
        self.close(force=True)
        return RunResult(output="", error=error, duration_ms=0)

    def _read_stderr_log(self) -> str | None:
        try:
            path = Path(self._stderr_path)
            if path.exists() and path.stat().st_size > 0:
                return path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            pass
        return None


# ── SessionManager ────────────────────────────────────────────────────────────


class SessionManager:
    """Manages active isolated Python sessions."""

    def __init__(self, config: Config):
        self.config = config
        self._sessions: dict[str, SessionProxy] = {}

    async def run(
        self,
        code: str,
        session_id: str = "default",
        reset: bool = False,
    ) -> RunResult:
        if reset and session_id in self._sessions:
            self.close_session(session_id)

        proxy = self._sessions.get(session_id)
        if proxy is None or proxy.is_dead:
            self._sessions.pop(session_id, None)
            max_s = self.config.limits.max_sessions
            if len(self._sessions) >= max_s:
                raise RuntimeError(
                    f"Maximum sessions ({max_s}) reached. "
                    "Call close_session() to free one first."
                )
            proxy = SessionProxy(session_id, self.config)
            self._sessions[session_id] = proxy
            logger.info("session_open sid=%s total=%d", session_id, len(self._sessions))

        try:
            result = await proxy.execute(code)
        except asyncio.CancelledError:
            if proxy.is_dead and self._sessions.get(session_id) is proxy:
                self._sessions.pop(session_id, None)
            raise

        if proxy.is_dead and self._sessions.get(session_id) is proxy:
            self._sessions.pop(session_id, None)

        logger.info(
            "run sid=%s duration_ms=%d status=%s",
            session_id,
            result.duration_ms,
            "error" if result.error else "ok",
        )
        return result

    def list_sessions(self) -> list[dict[str, str]]:
        return [
            {"session_id": sid, "created_at": proxy.created_at}
            for sid, proxy in self._sessions.items()
            if not proxy.is_dead
        ]

    def close_session(self, session_id: str = "default") -> bool:
        proxy = self._sessions.pop(session_id, None)
        if proxy is None:
            return False
        proxy.close()
        logger.info("session_close sid=%s total=%d", session_id, len(self._sessions))
        return True

    def close_all(self) -> None:
        for proxy in self._sessions.values():
            proxy.close(force=True)
        self._sessions.clear()
        logger.info("sessions_closed_all")


# ── helpers ───────────────────────────────────────────────────────────────────


def _closed_session_result() -> RunResult:
    return RunResult(
        output="",
        error="Session is closed or terminated. Call run_code() again to start a new session.",
        duration_ms=0,
    )


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"{text[:max_chars]}\n...[truncated: {omitted} chars omitted. Use smaller print() calls.]"
