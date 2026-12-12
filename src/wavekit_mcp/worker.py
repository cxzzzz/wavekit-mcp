"""Worker process for isolated session execution.

Runs user Python code in a dedicated spawned process so that C/Rust crashes
(e.g., segfaults or OOM in waveform readers) cannot bring down the MCP server.
"""

from __future__ import annotations

import faulthandler
import os
import sys
import traceback
from typing import Any


def worker_main(conn: Any, config: Any, stderr_log_path: str | None = None) -> None:
    """Worker process entry point."""
    # Redirect both OS file descriptors (0/1/2) and Python stdio so native
    # C/Rust libraries cannot corrupt the parent MCP stdio stream or bypass
    # crash diagnostics.
    devnull_r = open(os.devnull, "r")
    devnull_w = open(os.devnull, "w")
    os.dup2(devnull_r.fileno(), 0)
    os.dup2(devnull_w.fileno(), 1)
    sys.stdin = devnull_r
    sys.stdout = devnull_w

    stderr_file = None
    if stderr_log_path:
        stderr_file = open(stderr_log_path, "w", encoding="utf-8", buffering=1)
        os.dup2(stderr_file.fileno(), 2)
        sys.stderr = stderr_file
        faulthandler.enable(file=stderr_file)

    from .session import Session

    session = Session(config)

    try:
        while True:
            try:
                msg = conn.recv()
            except EOFError:
                break

            msg_type = msg.get("type")
            if msg_type == "exec":
                result = session.execute(msg["code"])
                conn.send({"type": "result", "data": result})
            elif msg_type == "close":
                break
            else:
                conn.send({"type": "error", "message": f"Unknown message type: {msg_type}"})
    except Exception as exc:
        try:
            conn.send(
                {
                    "type": "error",
                    "message": f"Worker internal error: {exc}\n{traceback.format_exc()}",
                }
            )
        except Exception:
            pass
    finally:
        session.close()
        if stderr_file is not None:
            try:
                faulthandler.disable()
            except Exception:
                pass
        for handle in (conn, devnull_r, devnull_w, stderr_file):
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass
