"""Windows-specific runtime helpers (UTF-8 stdio, process priority, keep-awake)."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from typing import Any

# Windows SetThreadExecutionState flags
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


def configure_utf8_stdio() -> None:
    """Ensure stdout/stderr use UTF-8 on Windows to avoid cp1252 crashes."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def get_subprocess_creationflags(below_normal: bool = True) -> int:
    """Return Windows creationflags for child processes (0 on non-Windows)."""
    if sys.platform != "win32":
        return 0
    if below_normal:
        return getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
    return 0


def terminate_process(proc: subprocess.Popen[Any] | None, timeout_sec: float = 5.0) -> None:
    """Gracefully terminate a running subprocess, escalating to kill if needed."""
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=timeout_sec)
        except OSError:
            pass
    except OSError:
        pass


class KeepAwake:
    """Context manager that prevents Windows idle sleep during long CPU runs."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and sys.platform == "win32"
        self._active = False

    def __enter__(self) -> KeepAwake:
        if self.enabled:
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(
                    _ES_CONTINUOUS | _ES_SYSTEM_REQUIRED
                )
                self._active = True
            except Exception:
                self._active = False
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._active:
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(_ES_CONTINUOUS)
            except Exception:
                pass
            self._active = False
