"""
Keep a pipeline process off Windows' efficiency mode.

Windows may run programs without a window in the background (EcoQoS): slower clocks, and on this laptop only the
4 efficiency cores of its 10. On 2026-12-25 three reading workers shared those four at 100% while the six fast
cores idled, so three read hardly faster than one. A process can opt out, for itself or for one it started.
"""

from __future__ import annotations

import ctypes
import os
import sys

_POWER_THROTTLING = 4             # ProcessPowerThrottling
_SPEED = 1                        # PROCESS_POWER_THROTTLING_EXECUTION_SPEED
_SET, _QUERY = 0x0200, 0x0400     # PROCESS_SET_INFORMATION, PROCESS_QUERY_INFORMATION


class _State(ctypes.Structure):
    _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]


def _call(function: str, pid: int | None, state: _State) -> bool:
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    call = getattr(kernel, function)
    call.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    handle = kernel.OpenProcess(_SET | _QUERY, False, os.getpid() if pid is None else pid)
    if not handle:
        return False
    try:
        return bool(call(handle, _POWER_THROTTLING, ctypes.byref(state), ctypes.sizeof(state)))
    finally:
        kernel.CloseHandle(handle)


def use_fast_cores(pid: int | None = None) -> bool:
    """Opt this process (or the one with this id) out of efficiency mode. False if that isn't possible; never raises."""
    if sys.platform != "win32":
        return False
    try:
        return _call("SetProcessInformation", pid, _State(1, _SPEED, 0))
    except (OSError, AttributeError):       # a Windows without it
        return False


def throttling(pid: int | None = None) -> tuple[int, int]:
    """(control mask, state mask): (1, 0) = opted out, (0, 0) = Windows decides."""
    state = _State(1, 0, 0)
    _call("GetProcessInformation", pid, state)
    return state.control, state.state
