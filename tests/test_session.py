"""Tests for Session, SessionProxy, and SessionManager."""

from __future__ import annotations

import asyncio
import os
import signal

import pytest

from wavekit_mcp.config import Config, LimitsConfig
from wavekit_mcp.session import SessionManager


async def test_lazy_default_session_and_persistence():
    mgr = SessionManager(Config())
    try:
        assert mgr.list_sessions() == []

        r1 = await mgr.run("x = 40")
        assert r1.error is None
        assert len(mgr.list_sessions()) == 1
        assert mgr.list_sessions()[0]["session_id"] == "default"

        r2 = await mgr.run("x + 2")
        assert r2.error is None
        assert r2.output == "42"

        # Reset clears previous state
        r3 = await mgr.run("x", reset=True)
        assert r3.error is not None
        assert "NameError" in r3.error
    finally:
        mgr.close_all()


async def test_stdlib_imports_and_wavekit_preinjected(temp_vcd_file: str):
    mgr = SessionManager(Config())
    try:
        r = await mgr.run(
            f"""
import math, json, re
r = wavekit.VcdReader({temp_vcd_file!r})
wf = r.load_waveform("tb.data[7:0]", clock="tb.clk")
print(json.dumps({{"n": len(wf.value), "sqrt": int(math.sqrt(16))}}))
len(wf.value)
"""
        )
        assert r.error is None
        assert '"sqrt": 4' in r.output
        assert r.output.strip().endswith("3")
    finally:
        mgr.close_all()


async def test_named_sessions_and_max_limit():
    cfg = Config(limits=LimitsConfig(max_sessions=2))
    mgr = SessionManager(cfg)
    try:
        await mgr.run("a = 1", session_id="s1")
        await mgr.run("a = 2", session_id="s2")

        assert (await mgr.run("a", session_id="s1")).output == "1"
        assert (await mgr.run("a", session_id="s2")).output == "2"

        with pytest.raises(RuntimeError, match="Maximum sessions"):
            await mgr.run("a = 3", session_id="s3")

        assert mgr.close_session("s1") is True
        assert mgr.close_session("nonexistent") is False

        r3 = await mgr.run("a = 3; a", session_id="s3")
        assert r3.output == "3"
    finally:
        mgr.close_all()


async def test_output_truncation():
    cfg = Config(limits=LimitsConfig(output_max_chars=50))
    mgr = SessionManager(cfg)
    try:
        r = await mgr.run("print('A' * 200)\n'B' * 200")
        assert r.error is None
        assert "truncated" in r.output
    finally:
        mgr.close_all()


async def test_cancellation_kills_worker_process():
    mgr = SessionManager(Config())
    try:
        await mgr.run("x = 1")
        pid = mgr._sessions["default"].pid
        assert pid is not None

        task = asyncio.create_task(mgr.run("while True:\n    pass"))
        await asyncio.sleep(0.2)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        # Worker must be terminated and session removed
        assert mgr.list_sessions() == []
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)

        # Next call starts a fresh session cleanly
        r = await mgr.run("1 + 1")
        assert r.error is None
        assert r.output == "2"
    finally:
        mgr.close_all()


async def test_optional_timeout_kills_worker_process():
    cfg = Config(limits=LimitsConfig(run_timeout_sec=None))
    mgr = SessionManager(cfg)
    try:
        # Warm up spawned worker before enabling a tight 1s timeout
        r_init = await mgr.run("x = 1")
        assert r_init.error is None
        cfg.limits.run_timeout_sec = 1
        pid = mgr._sessions["default"].pid
        assert pid is not None

        r = await mgr.run("while True:\n    pass")
        assert r.error is not None
        assert "timed out" in r.error
        assert mgr.list_sessions() == []

        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        mgr.close_all()


async def test_worker_crash_recovery_and_stderr_cleanup():
    mgr = SessionManager(Config())
    try:
        await mgr.run("x = 1")
        stderr_path = mgr._sessions["default"]._stderr_path
        r = await mgr.run(f"import os; os.kill(os.getpid(), {signal.SIGKILL.value})")
        assert r.error is not None
        assert "SIGKILL" in r.error
        assert mgr.list_sessions() == []
        assert not os.path.exists(stderr_path), "Temp stderr log must be removed after crash"

        # Fresh session works immediately afterward
        r2 = await mgr.run("3 * 7")
        assert r2.error is None
        assert r2.output == "21"
    finally:
        mgr.close_all()


async def test_output_preserved_on_exception_and_repr_error_safe():
    mgr = SessionManager(Config())
    try:
        r = await mgr.run("print('before boom')\n1 / 0")
        assert r.error is not None
        assert "ZeroDivisionError" in r.error
        assert "before boom" in r.output

        # __repr__ raising must not kill the worker session
        r2 = await mgr.run(
            "class Bad:\n    def __repr__(self): raise RuntimeError('bad repr')\nBad()"
        )
        assert r2.error is not None
        assert "bad repr" in r2.error
        assert len(mgr.list_sessions()) == 1

        r3 = await mgr.run("2 + 2")
        assert r3.error is None
        assert r3.output == "4"

        # sys.exit() must not terminate the worker session
        r4 = await mgr.run("import sys; print('exiting'); sys.exit(1)")
        assert r4.error is not None
        assert "SystemExit" in r4.error
        assert "exiting" in r4.output
        assert len(mgr.list_sessions()) == 1
        assert (await mgr.run("5 + 5")).output == "10"
    finally:
        mgr.close_all()


async def test_cancel_while_waiting_for_lock_keeps_running_session():
    mgr = SessionManager(Config())
    try:
        await mgr.run("x = 0")
        t1 = asyncio.create_task(mgr.run("import time; time.sleep(0.3); x = 99; x"))
        await asyncio.sleep(0.05)
        t2 = asyncio.create_task(mgr.run("x"))
        await asyncio.sleep(0.05)
        t2.cancel()

        with pytest.raises(asyncio.CancelledError):
            await t2

        # t1 must still finish cleanly and session must remain tracked
        r1 = await t1
        assert r1.error is None
        assert r1.output == "99"
        assert len(mgr.list_sessions()) == 1
    finally:
        mgr.close_all()


async def test_concurrent_reset_does_not_evict_new_session():
    mgr = SessionManager(Config())
    try:
        await mgr.run("x = 1")
        t1 = asyncio.create_task(mgr.run("import time; time.sleep(2)"))
        await asyncio.sleep(0.1)

        # Reset while t1 is running
        r2 = await mgr.run("y = 42; y", reset=True)
        assert r2.error is None
        assert r2.output == "42"

        r1 = await t1
        assert r1.error is not None  # closed cleanly without unhandled OSError

        # Newly created session from reset must still be alive and intact
        r3 = await mgr.run("y")
        assert r3.error is None
        assert r3.output == "42"
    finally:
        mgr.close_all()


async def test_concurrent_runs_on_same_session_serialized():
    mgr = SessionManager(Config())
    try:
        await mgr.run("items = []")
        r1, r2 = await asyncio.gather(
            mgr.run("import time; time.sleep(0.1); items.append(1); len(items)"),
            mgr.run("items.append(2); len(items)"),
        )
        assert r1.error is None
        assert r2.error is None
        assert sorted([r1.output, r2.output]) == ["1", "2"]
    finally:
        mgr.close_all()
