import ctypes
import sys


def full_speed():
    """Opt this process out of Windows power throttling, which can slow jobs started over SSH. No effect elsewhere."""
    if sys.platform != "win32":
        return False
    from ctypes import wintypes as w
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = w.HANDLE
    k.SetProcessInformation.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    state = (w.ULONG * 3)(1, 1, 0)  # version, control execution speed, off
    return bool(k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(state), 12))
