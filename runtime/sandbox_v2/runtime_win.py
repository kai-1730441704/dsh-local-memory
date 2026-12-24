"""Cross-platform process containment and optional NVML VRAM probe.

On Windows, uses Win64 Job Objects (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE) with
CREATE_SUSPENDED assignment so crashed parents leave zero orphan model servers.
On POSIX (Linux/macOS), falls back to process-group containment via subprocess.
"""
import ctypes as C
import os
import signal
import subprocess
import sys

if os.name == "nt":
    from ctypes import wintypes as W

    class Limits(C.Structure):
        _fields_ = [("cpu", C.c_longlong * 2), ("flags", W.DWORD),
                    ("working_set", C.c_size_t * 2), ("active", W.DWORD),
                    ("affinity", C.c_size_t), ("priority", W.DWORD), ("scheduling", W.DWORD),
                    ("io", C.c_ulonglong * 6), ("memory", C.c_size_t * 4)]

    def kernel(name, result, *args):
        fn = getattr(C.WinDLL("kernel32", use_last_error=True), name)
        fn.argtypes, fn.restype = args, result
        return fn

    class Job:
        def __init__(self):
            self.handle = kernel("CreateJobObjectW", W.HANDLE, W.LPVOID, W.LPCWSTR)(None, None)
            if not self.handle:
                raise C.WinError(C.get_last_error())
            limits = Limits(flags=0x2000)  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            configure = kernel("SetInformationJobObject", W.BOOL, W.HANDLE, C.c_int, W.LPVOID, W.DWORD)
            if not configure(self.handle, 9, C.byref(limits), C.sizeof(limits)):
                err = C.WinError(C.get_last_error())
                self.close()
                raise err

        def spawn(self, argv, env, cwd):
            import _winapi as win
            if not self.handle:
                raise RuntimeError("closed job")
            assign = kernel("AssignProcessToJobObject", W.BOOL, W.HANDLE, W.HANDLE)
            resume = kernel("ResumeThread", W.DWORD, W.HANDLE)
            ph, th, pid, _ = win.CreateProcess(str(argv[0]), subprocess.list2cmdline(argv),
                None, None, False, subprocess.CREATE_NO_WINDOW | 4, env, str(cwd), subprocess.STARTUPINFO())
            try:
                if not assign(self.handle, ph) or resume(th) == 0xffffffff:
                    raise C.WinError(C.get_last_error())
                return Child(ph, pid)
            except BaseException:
                win.TerminateProcess(ph, 1)
                win.WaitForSingleObject(ph, 5000)
                win.CloseHandle(ph)
                raise
            finally:
                win.CloseHandle(th)

        def members(self):
            entries = (C.c_size_t * 32)()
            query = kernel("QueryInformationJobObject", W.BOOL, W.HANDLE, C.c_int, W.LPVOID, W.DWORD, W.LPVOID)
            if not query(self.handle, 3, C.byref(entries), C.sizeof(entries), None):
                raise C.WinError(C.get_last_error())
            result = {}
            for pid in entries[1:]:
                if not pid:
                    break
                handle = kernel("OpenProcess", W.HANDLE, W.DWORD, W.BOOL, W.DWORD)(0x1000, False, pid)
                if handle:
                    try:
                        size = W.DWORD(1024)
                        path = C.create_unicode_buffer(1024)
                        read = kernel("QueryFullProcessImageNameW", W.BOOL, W.HANDLE, W.DWORD,
                                      W.LPWSTR, W.LPVOID)
                        if read(handle, 0, path, C.byref(size)):
                            result[pid] = os.path.basename(path.value)
                    finally:
                        kernel("CloseHandle", W.BOOL, W.HANDLE)(handle)
            return result

        def counts(self):
            counters = (W.DWORD * 12)()
            query = kernel("QueryInformationJobObject", W.BOOL, W.HANDLE, C.c_int, W.LPVOID, W.DWORD, W.LPVOID)
            if not query(self.handle, 1, C.byref(counters), C.sizeof(counters), None):
                raise C.WinError(C.get_last_error())
            return dict(total=counters[9], active=counters[10])

        def close(self):
            import _winapi as win
            if self.handle:
                win.CloseHandle(self.handle)
                self.handle = None

    class Child:
        def __init__(self, handle, pid):
            self.handle, self.pid = handle, pid

        def alive(self):
            import _winapi as win
            handle = self.handle
            if not handle:
                return False
            try:
                return win.WaitForSingleObject(handle, 0) == win.WAIT_TIMEOUT
            except OSError:
                if self.handle is None:
                    return False
                raise

        def stop(self):
            import _winapi as win
            if not self.handle:
                return
            if self.alive():
                try:
                    win.TerminateProcess(self.handle, 0)
                except PermissionError:
                    if win.WaitForSingleObject(self.handle, 5000):
                        raise
            if win.WaitForSingleObject(self.handle, 5000):
                raise TimeoutError("owned process did not exit")
            win.CloseHandle(self.handle)
            self.handle = None

    class Nvml:
        def __init__(self):
            self.dll = C.WinDLL(os.path.join(os.environ["SystemRoot"], "System32", "nvml.dll"))
            self.device = C.c_void_p()
            if self.dll.nvmlInit_v2():
                raise OSError("nvmlInit")
            if self.dll.nvmlDeviceGetHandleByIndex_v2(0, C.byref(self.device)):
                self.close()
                raise OSError("nvmlDevice")

        def __call__(self):
            memory = (C.c_ulonglong * 3)()
            if self.dll.nvmlDeviceGetMemoryInfo(self.device, C.byref(memory)):
                raise OSError("nvmlMemory")
            return memory[1] / 1048576

        def close(self):
            self.dll.nvmlShutdown()

else:
    class Child:
        def __init__(self, proc):
            self._proc = proc
            self.pid = proc.pid

        def alive(self):
            return self._proc is not None and self._proc.poll() is None

        def stop(self):
            if self._proc is None:
                return
            if self.alive():
                try:
                    os.killpg(self._proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(self._proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    self._proc.wait(timeout=5)
            self._proc = None

    class Job:
        def __init__(self):
            self._children = []
            self._total = 0
            self._closed = False

        def spawn(self, argv, env, cwd):
            if self._closed:
                raise RuntimeError("closed job")
            proc = subprocess.Popen(
                [str(a) for a in argv],
                env=env,
                cwd=str(cwd),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            child = Child(proc)
            self._children.append((child, os.path.basename(str(argv[0]))))
            self._total += 1
            return child

        def members(self):
            return {c.pid: name for c, name in self._children if c.alive()}

        def counts(self):
            active = sum(1 for c, _ in self._children if c.alive())
            return dict(total=self._total, active=active)

        def close(self):
            self._closed = True
            for c, _ in self._children:
                try:
                    c.stop()
                except OSError:
                    pass
            self._children.clear()

    class Nvml:
        def __init__(self):
            lib = "libnvidia-ml.so.1" if sys.platform.startswith("linux") else None
            if not lib:
                raise OSError("nvml unavailable on this platform")
            self.dll = C.CDLL(lib)
            self.device = C.c_void_p()
            if self.dll.nvmlInit_v2():
                raise OSError("nvmlInit")
            if self.dll.nvmlDeviceGetHandleByIndex_v2(0, C.byref(self.device)):
                self.close()
                raise OSError("nvmlDevice")

        def __call__(self):
            memory = (C.c_ulonglong * 3)()
            if self.dll.nvmlDeviceGetMemoryInfo(self.device, C.byref(memory)):
                raise OSError("nvmlMemory")
            return memory[1] / 1048576

        def close(self):
            self.dll.nvmlShutdown()
